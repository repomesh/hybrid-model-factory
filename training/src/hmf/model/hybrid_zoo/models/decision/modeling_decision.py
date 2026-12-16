"""A decision model, which is a pretrained backbone with its LM head removed and a decision head added.

The prompt lists a set of options and ends with an answer marker. The backbone reads it once, and
the pointer head, the default, scores each option from two hidden states:

    q = W_q · LN(h_answer)                hidden state at the answer marker
    k_j = W_k · LN(h_j)                   hidden state at the last token of option j's line
    logit_j = <q, k_j> / sqrt(dim)

There are no per-option parameters, so the head handles any number of options, and the meaning of
each option comes from the prompt rather than from the weights. The positions of the answer marker
and of each option are computed when the prompt is tokenized and passed in as answer_idx and
opt_idx.

Label heads (decision_head_type) read the options as a causal LM answers a multiple-choice
question instead. The prompt labels the options with letters (A, B, ...), and the head keeps the
source LM's LM-head rows of those letters' tokens, so that the logit of the option shown at position
k is that row applied to the hidden state at the answer marker, which before training is the
source LM's next-token logit of label k. The "label" head keeps the rows frozen, "label_trained" trains them,
and "label_pointer" adds a pointer head whose scores start at 0 (see LabelHead and LabelPointerHead).

Prompts are right-padded, so under causal attention, and in recurrent layers that read the sequence
left to right, no real position ever reads a pad, and the padding mask changes nothing the head reads.
HMF's hybrid backbones are therefore run without it (see uses_padding_mask), as their sequence
mixers do not all accept one (e.g. GKA refuses a padding mask in eval mode).

With decision_attention: prefix_bidir, Strands Decider v2's attention, the backbone is given each prompt's prefix_end,
the length of its state part, and runs under the mask of prefix_bidir_mask on all its attention layers, sliding-window
layers included, without their window. Its batches are padded to a multiple of PREFIX_BIDIR_LENGTH_MULTIPLE tokens,
which CUDA's SDPA kernels need to compute this attention right on Gemma 4 E2B.

Given each prompt's length (seq_lens), a stock backbone with flash attention runs without a mask at all.
Its attention layers get each prompt's boundaries instead (see varlen_kwargs), computed from the lengths
on the GPU, and its recurrent layers (Qwen3.5's Gated DeltaNet) read the right-padded prompts as they
are. Building a padding mask, and transformers' checks of the mask, read values back from the GPU and
make the CPU wait for it, which a CUDA graph cannot record. This path needs no such reads. A backbone
with indexed attention (Qwen4's) takes it with bidirectional attention only, for batches within its
indexers' budget, which its attention layers then run with flash attention 2 (see indexed_attention.py).
Its per-layer n-gram embedding reads the right-padded prompts as they are, as the recurrent layers do.

With sequence parallelism, every rank of a sequence parallel group is given the same batch. Each
rank runs the backbone on its zig-zag chunks of the prompts (see zigzag_local), and then gathers the
backbone's hidden states of the whole prompts. Every rank therefore computes the head and the loss
on the same hidden states, as without sequence parallelism. tests/decision/model/decision_sp_parity.py
checks this against the same models without sequence parallelism.

A mixture-of-experts backbone (e.g., Qwen3.5's) can run with fewer active experts per token than it was trained
with, by lowering num_experts_per_tok in its config. Transformers' routers then renormalize the weights of the
experts they keep to sum to 1, which scales them up. With moe_topk_renormalize: false in the backbone's config, the
routers instead divide by the sum of the top moe_topk_norm_k weights (8 by default, the number Qwen3.5's and
Qwen3.6's mixtures of experts are trained with), so that each kept expert has exactly the weight it has at
moe_topk_norm_k experts (see keep_topk_weights). This covers both kinds of router in transformers: softmax routers
(Qwen's) and sigmoid routers with a bias that only chooses the experts and a scale on their weights (DeepSeek-V3's,
which MiniCPM5's mixture of experts uses), for which moe_topk_norm_k must be given (16 for MiniCPM5).
"""

import contextlib
import types
from dataclasses import dataclass
from typing import Any, Generator, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, PreTrainedModel
from transformers.utils import ModelOutput

from hmf.model.model_utils.allgather_sp_helper import ZigZagGatherScatter, get_zigzag_indices

from .configuration_decision import DecisionConfig
from .cpu_tables import freeze_ngram_tables, ignore_ngram_tables_in_ddp, keep_ngram_tables_on_cpu, pin_ngram_rows
from .fused_layers import install_fused_layers
from .indexed_attention import (
    install_bidirectional_indexing,
    install_indexer_scores_by_prompt,
    install_selected_attention,
    install_short_prompt_attention,
    short_prompt_budget,
)
from .quantized import install_quantized_weights


# A large negative value rather than -inf for masked logits, which keeps the softmax finite even if a
# malformed row has every option masked.
MASK_VALUE = -1e4

# The arguments that give transformers' flash attention the prompts' boundaries (see varlen_kwargs)
VARLEN_KWARGS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")

# The multiple that the sequence length of every prefix_bidir batch is padded up to, with the padding masked. On
# Gemma 4 E2B (one key/value head, head dims 256 and 512), torch's CUDA SDPA kernels gave wrong attention under the
# prefix_bidir mask for some prompts whose length is not a multiple of 8 (measured with transformers 5.24 and torch
# 2.12 against Strands Decider v2's golden vectors), and padding to a multiple of 8 made every answer right
PREFIX_BIDIR_LENGTH_MULTIPLE = 8

# The package of HMF's hybrid models (hmf.model.hybrid_zoo)
HYBRID_ZOO_PACKAGE = __name__.split(".models.decision.")[0]


def uses_padding_mask(backbone: nn.Module) -> bool:
    """
    Whether a backbone is given the padding mask of right-padded prompts. Stock Hugging Face models
    are, as they expect it. HMF's hybrid models are not, because their sequence mixers do not all accept one
    (e.g. GKA refuses a padding mask in eval mode), and for right-padded prompts leaving it out is
    exact, since no real position reads a pad.

    Args:
        backbone: The backbone, or a causal LM.
    """
    return not type(backbone).__module__.startswith(HYBRID_ZOO_PACKAGE + ".")


def zigzag_local(tensor: torch.Tensor, sp_rank: int, sp_size: int) -> torch.Tensor:
    """
    The zig-zag chunks of tensor that a sequence parallel rank processes, in the layout that
    ZigZagGatherScatter gathers: the sequence is split into 2 * sp_size chunks, and rank r keeps
    chunks r and 2 * sp_size - 1 - r.

    Args:
        tensor: A tensor of shape [batch, seq_len, ...], with seq_len a multiple of 2 * sp_size.
        sp_rank: The rank within the sequence parallel group.
        sp_size: The size of the sequence parallel group.

    Returns:
        The rank's chunks, concatenated, of shape [batch, seq_len // sp_size, ...].
    """
    chunks = tensor.chunk(2 * sp_size, dim=1)
    return torch.cat([chunks[i] for i in get_zigzag_indices(sp_size, 2 * sp_size)[sp_rank]], dim=1)


def varlen_kwargs(seq_lens: torch.Tensor, seq_len: int) -> dict:
    """
    The arguments that tell flash attention where each right-padded prompt starts and ends, so that it
    needs no mask. Flash attention reads the batch as one sequence of batch * seq_len tokens split at
    these boundaries, and each row's padding is a sequence of its own (empty when a row has none), so
    no real token attends to padding and no padding token to a real one. Everything is computed on the
    GPU, without reading anything back.

    Args:
        seq_lens: Each prompt's length without padding, of shape [batch], on the model's device.
        seq_len: The padded length of the batch.

    Returns:
        cu_seq_lens_q, cu_seq_lens_k, max_length_q and max_length_k, as transformers' flash attention
        takes them.
    """
    batch = seq_lens.size(0)
    starts = torch.arange(batch, device=seq_lens.device, dtype=torch.int32) * seq_len
    bounds = torch.stack([starts, starts + seq_lens.to(torch.int32)], dim=1).flatten()
    end = torch.full((1,), batch * seq_len, device=seq_lens.device, dtype=torch.int32)
    cu_seq_lens = torch.cat([bounds, end])
    # The longest sequence's length is only an upper bound for flash attention. Given 1, and more query heads than
    # key-value heads, flash attention takes every sequence to be one token long, which the empty padding sequences
    # are not
    max_length = max(seq_len, 2)
    return dict(zip(VARLEN_KWARGS, (cu_seq_lens, cu_seq_lens, max_length, max_length)))


def _router_forward_keeping_topk_weights(self: nn.Module, hidden_states: torch.Tensor) -> tuple:
    """
    The forward pass of a transformers TopK router (e.g., Qwen3.5's) that weights its top_k experts by their
    probabilities divided by the sum of the top norm_k probabilities, rather than by the sum of the top_k ones (see
    keep_topk_weights). It returns what the router returns, which is every expert's logit (which transformers records
    for the router's auxiliary loss), the top_k weights, and their indices. The weights are computed in float32 and
    returned in the dtype of the router's input, as transformers' router returns them, since the experts multiply
    their outputs by them, and float32 weights would make that product, on every token's every expert, run in
    float32.
    """
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    logits = F.linear(hidden_states, self.weight)
    probs = F.softmax(logits, dtype=torch.float, dim=-1)
    top_probs, top_indices = torch.topk(probs, max(self.top_k, self.norm_k), dim=-1)
    weights = top_probs[:, : self.top_k] / top_probs[:, : self.norm_k].sum(dim=-1, keepdim=True)
    return logits, weights.to(logits.dtype), top_indices[:, : self.top_k]


def _sigmoid_router_forward_keeping_topk_weights(self: nn.Module, hidden_states: torch.Tensor) -> tuple:
    """
    The forward pass of a transformers sigmoid TopK router (DeepSeek-V3's, as MiniCPM5's mixture of experts has it)
    that weights its top_k experts by their scores divided by the sum of the top norm_k scores, rather than by the
    sum of the top_k ones (see keep_topk_weights). As in transformers' router, the experts are chosen by their sigmoid
    scores plus e_score_correction_bias, within the best topk_group of num_group groups, the weights are the scores
    without the bias, normalized if norm_topk_prob, and scaled by routed_scaling_factor, all in float32. At norm_k
    active experts it runs transformers' own steps, so that it returns exactly what transformers' router returns.
    """
    hidden_states = hidden_states.view(-1, self.hidden_dim)
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
        logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
    scores = logits.sigmoid()
    choice = scores + self.e_score_correction_bias
    group_scores = choice.view(-1, self.num_group, self.num_experts // self.num_group).topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    per_group = self.num_experts // self.num_group
    score_mask = group_mask.unsqueeze(-1).expand(-1, self.num_group, per_group).reshape(-1, self.num_experts)
    choice = choice.masked_fill(~score_mask.bool(), float("-inf"))
    if self.top_k == self.norm_k:
        top_indices = torch.topk(choice, k=self.top_k, dim=-1, sorted=False)[1]
        weights = scores.gather(1, top_indices)
        if self.norm_topk_prob:
            weights /= weights.sum(dim=-1, keepdim=True) + 1e-20
    else:
        ranked = torch.topk(choice, k=max(self.top_k, self.norm_k), dim=-1)[1]  # best first
        top_indices = ranked[:, : self.top_k]
        weights = scores.gather(1, top_indices)
        if self.norm_topk_prob:
            weights /= scores.gather(1, ranked[:, : self.norm_k]).sum(dim=-1, keepdim=True) + 1e-20
    return logits, weights * self.routed_scaling_factor, top_indices


SIGMOID_ROUTER_ATTRIBUTES = ("top_k", "hidden_dim", "weight", "e_score_correction_bias", "num_experts", "num_group",
                             "topk_group", "norm_topk_prob", "routed_scaling_factor")


def keep_topk_weights(backbone: nn.Module, norm_k: Optional[int]) -> int:
    """
    Makes every TopK router of a mixture-of-experts backbone give its active experts the weights they would have
    among the top norm_k experts, instead of renormalizing them to sum to 1. With fewer active experts than norm_k,
    the experts kept then contribute exactly as they do at norm_k, and the ones left out contribute nothing. With
    norm_k active experts, the routers behave exactly as transformers' do. Softmax routers (Qwen's) and sigmoid routers
    with a bias (DeepSeek-V3's, as in MiniCPM5) are both supported.

    Args:
        backbone: The backbone, whose routers are modules named *TopKRouter or *TopkRouter, with top_k, hidden_dim,
            and weight (and, for sigmoid routers, the attributes in SIGMOID_ROUTER_ATTRIBUTES).
        norm_k: The number of top experts whose weights sum to 1, which is the number the model was trained with, or
            None for 8, Qwen3.5's and Qwen3.6's, which only softmax routers may default to.

    Returns:
        The number of routers changed.
    """
    routers = [m for m in backbone.modules() if type(m).__name__.lower().endswith("topkrouter")]
    if not routers:
        raise ValueError(f"moe_topk_renormalize is false, but {type(backbone).__name__} has no TopK routers.")
    for router in routers:
        sigmoid = hasattr(router, "e_score_correction_bias")
        required = SIGMOID_ROUTER_ATTRIBUTES if sigmoid else ("top_k", "hidden_dim", "weight")
        missing = [name for name in required if not hasattr(router, name)]
        if missing:
            raise ValueError(
                f"{type(router).__name__} has no {', '.join(missing)}, so it cannot keep its top-k weights."
            )
        if norm_k is None and sigmoid:
            raise ValueError(
                f"{type(router).__name__} is a sigmoid router, so moe_topk_renormalize: false needs moe_topk_norm_k, "
                "the number of experts the model was trained with (16 for MiniCPM5)."
            )
        router.norm_k = 8 if norm_k is None else norm_k
        forward = _sigmoid_router_forward_keeping_topk_weights if sigmoid else _router_forward_keeping_topk_weights
        router.forward = types.MethodType(forward, router)
    return len(routers)


def _drop_varlen_kwargs(module: nn.Module, args: tuple, kwargs: dict) -> tuple:
    """
    A forward pre-hook for a recurrent layer (Qwen3.5's Gated DeltaNet) that removes the prompts' boundaries
    (see varlen_kwargs). Given boundaries, its kernels lay out their chunks on the CPU, which makes the CPU
    wait for the GPU. Without them, the layer reads each right-padded prompt left to right, so no real token
    reads a pad.
    """
    return args, {k: v for k, v in kwargs.items() if k not in VARLEN_KWARGS}


@dataclass
class DecisionModelOutput(ModelOutput):
    """
    Output of DecisionModel.

    Args:
        logits: Option logits of shape [batch, num_options]. Padded options hold MASK_VALUE.
        log_probs: Log-probabilities over each row's options, of shape [batch, num_options].
            Padded options hold -inf.
    """

    logits: Optional[torch.FloatTensor] = None
    log_probs: Optional[torch.FloatTensor] = None


def prefix_bidir_mask(attention_mask: torch.Tensor, prefix_end: torch.Tensor) -> torch.Tensor:
    """
    Returns the prefix_bidir attention mask of right-padded prompts, which Strands Decider v2 builds in
    prefix_bidir_masks (src/strands_decider/modeling.py) and, for one prompt without padding, in attention_mask
    (src/strands_decider/core/runtime.py). Each prompt splits at its prefix_end, the length of its state part. A
    state token attends to every token of the state, in both directions, and never to the question, and a question
    token attends to the state and to every token of the question. No token attends to padding, and a padding
    position attends to every real token, so that no row of the mask is empty.

    Args:
        attention_mask: The padding mask of shape [batch, seq_len], 1 for real tokens.
        prefix_end: The length of each prompt's state part, of shape [batch].

    Returns:
        A boolean mask of shape [batch, 1, seq_len, seq_len], True where a query (row) may attend to a key (column).
    """
    positions = torch.arange(attention_mask.size(1), device=attention_mask.device)
    in_state = positions[None, :] < prefix_end.to(positions.device)[:, None]  # [batch, seq_len]
    # A query in the state sees the state's keys, and any other query sees every key
    sees = torch.where(in_state[:, :, None], in_state[:, None, :], True)
    return (sees & attention_mask.bool()[:, None, :])[:, None]


def prefix_bidir_layer_masks(
    config: Any, attention_mask: torch.Tensor, prefix_end: torch.Tensor, dtype: torch.dtype
) -> dict:
    """
    Returns the mask of each layer type of a backbone under prefix_bidir attention, as Strands Decider v2's
    prefix_bidir_masks gives them. Full and sliding-window attention layers all get the mask of prefix_bidir_mask,
    so that sliding-window layers attend without their window. Only SDPA and eager attention read the window from
    the mask alone, so other attention implementations are refused, and eager attention gets the mask as an
    additive one, 0 where a query may attend and dtype's lowest value elsewhere. Recurrent layers (layer type
    linear_attention, e.g., Qwen3.5's Gated DeltaNet) get the padding mask and stay causal.

    Args:
        config: The backbone's config, for its attention implementation and layer types.
        attention_mask: The padding mask of shape [batch, seq_len], 1 for real tokens.
        prefix_end: The length of each prompt's state part, of shape [batch].
        dtype: The dtype of an additive mask.

    Returns:
        A dict from each of the backbone's layer types to its mask.
    """
    attn_implementation = getattr(config, "_attn_implementation", None) or "sdpa"
    if attn_implementation not in ("sdpa", "eager"):
        raise ValueError(
            "decision_attention='prefix_bidir' needs SDPA or eager attention, which read the sliding window from the "
            f"mask alone, and the backbone uses {attn_implementation}."
        )
    layer_types = set(getattr(config, "layer_types", None) or ["full_attention"])
    unknown = layer_types - {"full_attention", "sliding_attention", "linear_attention"}
    if unknown:
        raise ValueError(f"decision_attention='prefix_bidir' does not support layer types {sorted(unknown)}.")
    allowed = prefix_bidir_mask(attention_mask, prefix_end)
    mask = allowed
    if attn_implementation == "eager":
        mask = torch.zeros(allowed.shape, dtype=dtype, device=allowed.device)
        mask = mask.masked_fill(~allowed, torch.finfo(dtype).min)
    return {layer_type: attention_mask if layer_type == "linear_attention" else mask for layer_type in layer_types}


def masked_log_softmax(logits: torch.Tensor, option_mask: torch.Tensor) -> torch.Tensor:
    """
    Log-softmax over each row's real options. Padded options are set to -inf after the softmax,
    so they carry no probability mass.

    Args:
        logits: Option logits of shape [batch, num_options].
        option_mask: Boolean mask of shape [batch, num_options], True for real options.

    Returns:
        log_probs: Log-probabilities of shape [batch, num_options], in float32.
    """
    log_probs = F.log_softmax(logits.masked_fill(~option_mask, MASK_VALUE).float(), dim=-1)
    return log_probs.masked_fill(~option_mask, float("-inf"))


class FP32Linear(nn.Linear):
    """A Linear layer that computes in float32, whatever the dtype of its weights and inputs."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias.float() if self.bias is not None else None
        return F.linear(x.float(), self.weight.float(), bias)


class FP32LayerNorm(nn.LayerNorm):
    """A LayerNorm that computes in float32, whatever the dtype of its weights and inputs."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.float() if self.weight is not None else None
        bias = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps)


class PointerHead(nn.Module):
    """
    Scores each option from its own hidden state, as a single attention score between a query from
    the answer position and a key from each option's position.

    The head always computes in float32, whatever the dtype of its weights or inputs and whether or
    not autocast is active, because it is small and a low-precision readout is a needless source of
    calibration error. Its layers do the casting in their own forward (FP32Linear, FP32LayerNorm),
    so that frameworks that act on a layer's forward, such as DeepSpeed ZeRO-3 (which gathers a
    layer's weights when its forward runs), see every use of the weights.

    Args:
        hidden_size: The hidden size of the backbone.
        dim: Width of the query and key projections. Defaults to 256.
        use_norm: Whether to apply a LayerNorm, shared by the query and key inputs, before the
            projections. Defaults to True.
        dropout: Dropout on the query and key inputs, after the LayerNorm. Defaults to 0.05.
    """

    def __init__(
        self,
        hidden_size: int,
        dim: int = 256,
        use_norm: bool = True,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.norm = FP32LayerNorm(hidden_size) if use_norm else None
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.q = FP32Linear(hidden_size, dim)
        self.k = FP32Linear(hidden_size, dim)
        self.scale = dim**-0.5

        # The head is initialized by hmf decision-init and restored from the checkpoint
        # afterwards; prevent transformers' post_init from re-initializing it.
        for module in self.modules():
            module._is_hf_initialized = True

    def reset_parameters(self) -> None:
        """Re-initialize the head with PyTorch's default initialization."""
        if self.norm is not None:
            self.norm.reset_parameters()
        self.q.reset_parameters()
        self.k.reset_parameters()

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x) if self.norm is not None else x

    def forward(
        self,
        answer_states: torch.Tensor,
        option_states: torch.Tensor,
        option_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            answer_states: Hidden states at the answer position, of shape [batch, hidden_size].
            option_states: Hidden states at each option's position, of shape
                [batch, num_options, hidden_size].
            option_mask: Boolean mask of shape [batch, num_options], True for real options.

        Returns:
            logits: Option logits of shape [batch, num_options], in float32. Padded options hold
                MASK_VALUE.
        """
        with torch.autocast(device_type=answer_states.device.type, enabled=False):
            q = self.q(self.dropout(self._norm(answer_states.float())))
            k = self.k(self.dropout(self._norm(option_states.float())))
            logits = torch.einsum("bkd,bd->bk", k, q) * self.scale
        return logits.masked_fill(~option_mask, MASK_VALUE)


class LabelHead(nn.Module):
    """
    Scores the option shown at position k with row k, the LM head's row of label k's token (A, B, ..., see
    data/decision_prompt.py), applied to the hidden state at the answer marker:

        logit_k = <w_k, h_answer>             capped as cap * tanh(logit_k / cap) for a source LM that caps its logits

    hmf decision-init copies the rows from the source causal LM, so the untrained head gives the source LM's own
    next-token distribution over the labels, renormalized over the question's options. Frozen rows are a buffer,
    saved with the model, so that only the backbone trains, and trainable rows are a parameter. Like the pointer
    head, the label head computes in float32, and with logits_dtype "bfloat16", it rounds <w_k, h_answer> as a
    bfloat16 matrix product does, before the cap (see decision_label_logits).

    Args:
        hidden_size: The hidden size of the backbone.
        num_labels: The number of rows, which is the most options a question can have.
        trainable: Whether the rows are trained. Defaults to False.
        softcap: The cap of the logits, or None. Defaults to None.
        logits_dtype: The precision of the logits before the cap, "float32" or "bfloat16". Defaults to "float32".
    """

    def __init__(
        self,
        hidden_size: int,
        num_labels: int,
        trainable: bool = False,
        softcap: Optional[float] = None,
        logits_dtype: str = "float32",
    ):
        super().__init__()
        rows = torch.zeros(num_labels, hidden_size)
        if trainable:
            self.rows = nn.Parameter(rows)
        else:
            self.register_buffer("rows", rows)
        self.softcap = softcap
        self.bf16_logits = logits_dtype == "bfloat16"
        # No dropout: the rows are pretrained, and an untrained head must equal the source LM
        self.dropout = nn.Identity()
        for module in self.modules():
            module._is_hf_initialized = True

    def reset_parameters(self) -> None:
        """The rows come from the source LM (hmf decision-init), so there is nothing to re-initialize here."""

    def copy_rows(self, rows: torch.Tensor) -> None:
        """Sets the rows, e.g., to the source LM's rows of the label tokens, of shape [num_labels, hidden_size]."""
        if rows.shape != self.rows.shape:
            raise ValueError(f"Expected label rows of shape {tuple(self.rows.shape)}, got {tuple(rows.shape)}.")
        with torch.no_grad():
            self.rows.copy_(rows.float())

    def forward(
        self,
        answer_states: torch.Tensor,
        option_states: torch.Tensor,
        option_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            answer_states: Hidden states at the answer position, of shape [batch, hidden_size].
            option_states: Unused, for the pointer head's signature.
            option_mask: Boolean mask of shape [batch, num_options], True for real options.

        Returns:
            logits: Option logits of shape [batch, num_options], in float32. Padded options hold MASK_VALUE.
        """
        num_options = option_mask.size(1)
        if num_options > self.rows.size(0):
            raise ValueError(f"The label head reads at most {self.rows.size(0)} options, got {num_options}.")
        with torch.autocast(device_type=answer_states.device.type, enabled=False):
            states, rows = answer_states.float(), self.rows[:num_options].float()
            if self.bf16_logits:
                # As in a bfloat16 matrix product, the inputs are rounded to bfloat16, their products (exact in
                # float32) are summed in float32, and the sum is rounded to bfloat16 once
                states, rows = states.bfloat16().float(), rows.bfloat16().float()
                logits = (states @ rows.T).bfloat16().float()
            else:
                logits = states @ rows.T
            if self.softcap:
                logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits.masked_fill(~option_mask, MASK_VALUE)


class LabelPointerHead(nn.Module):
    """
    A frozen label head plus a pointer head whose scores start at 0 (its query projection is zero), so the
    untrained head is the label head, and the pointer learns from the options' own hidden states what the labels'
    rows get wrong:

        logit_k = <w_k, h_answer> + <q(h_answer), k(h_k)> / sqrt(dim)

    Args:
        hidden_size: The hidden size of the backbone.
        num_labels: The number of label rows.
        softcap: The cap of the label logits, or None. The pointer's scores are not capped.
        logits_dtype: The precision of the label logits before the cap (see LabelHead).
        dim, use_norm, dropout: The pointer head's (see PointerHead).
    """

    def __init__(
        self,
        hidden_size: int,
        num_labels: int,
        softcap: Optional[float] = None,
        logits_dtype: str = "float32",
        dim: int = 256,
        use_norm: bool = True,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.label = LabelHead(hidden_size, num_labels, trainable=False, softcap=softcap, logits_dtype=logits_dtype)
        self.pointer = PointerHead(hidden_size, dim=dim, use_norm=use_norm, dropout=dropout)
        self.dropout = self.pointer.dropout

    def reset_parameters(self) -> None:
        """Initializes the pointer as PyTorch does, then zeroes its query projection, so that it scores 0."""
        self.pointer.reset_parameters()
        nn.init.zeros_(self.pointer.q.weight)
        nn.init.zeros_(self.pointer.q.bias)

    def copy_rows(self, rows: torch.Tensor) -> None:
        self.label.copy_rows(rows)

    def forward(
        self,
        answer_states: torch.Tensor,
        option_states: torch.Tensor,
        option_mask: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.label(answer_states, option_states, option_mask) + self.pointer(
            answer_states, option_states, option_mask
        )
        return logits.masked_fill(~option_mask, MASK_VALUE)


def build_head(config: DecisionConfig) -> nn.Module:
    """The decision head of a config (decision_head_type)."""
    hidden_size = config.text_config.hidden_size
    if config.decision_head_type in ("label", "label_trained"):
        return LabelHead(
            hidden_size,
            config.decision_num_labels,
            trainable=config.decision_head_type == "label_trained",
            softcap=config.decision_label_softcap,
            logits_dtype=config.decision_label_logits,
        )
    pointer_kwargs = {
        "dim": config.decision_head_dim,
        "use_norm": config.decision_head_norm,
        "dropout": config.decision_head_dropout,
    }
    if config.decision_head_type == "label_pointer":
        return LabelPointerHead(
            hidden_size,
            config.decision_num_labels,
            softcap=config.decision_label_softcap,
            logits_dtype=config.decision_label_logits,
            **pointer_kwargs,
        )
    return PointerHead(hidden_size=hidden_size, **pointer_kwargs)


class DecisionModel(PreTrainedModel):
    """
    A backbone loaded with AutoModel (no LM head) followed by a decision head (a PointerHead, LabelHead or
    LabelPointerHead, see decision_head_type). The backbone is any model supported by AutoModel, including our
    Hybrid models.

    Args:
        config: The DecisionConfig, holding the backbone's configuration as text_config.
    """

    config_class = DecisionConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    # Unlike _keep_in_fp32_modules, which only applies when loading in fp16, this also keeps the
    # head in fp32 when loading in bf16
    _keep_in_fp32_modules_strict = ["decision_head"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    def __init__(self, config: DecisionConfig):
        super().__init__(config)
        if config.text_config is None:
            raise ValueError("DecisionConfig.text_config must be set to build a DecisionModel.")

        self.model = AutoModel.from_config(config.text_config)
        self.decision_head = build_head(config)

        # Device placement (e.g. device_map="auto") should not split the backbone's layers
        self._no_split_modules = getattr(self.model, "_no_split_modules", None)
        self.pass_attention_mask = uses_padding_mask(self.model)
        if config.decision_attention in ("bidirectional", "prefix_bidir") and not self.pass_attention_mask:
            raise ValueError(
                f"decision_attention={config.decision_attention!r} needs a stock Hugging Face backbone, whose "
                f"attention takes a 4D mask, and {type(self.model).__name__} is one of HMF's hybrid backbones."
            )
        # Indexed attention (Qwen4's) is made bidirectional in its indexers' selection (see indexed_attention.py)
        if "indexed_attention" in (getattr(config.text_config, "layer_types", None) or []):
            if config.decision_attention == "prefix_bidir":
                raise ValueError("decision_attention='prefix_bidir' does not support indexed attention layers.")
            if config.decision_attention == "bidirectional":
                install_bidirectional_indexing(self.model, config.decision_indexed_attention)
                # Batches within the indexers' budget attend to the whole prompt, so they skip the indexers
                install_short_prompt_attention(self.model)
                # Longer batches can attend over the selected keys only, with the opt-in kernel
                install_selected_attention(self.model, getattr(config.text_config, "selected_attention_kernel", None))
                # Longer batches score each prompt alone, with the opt-in faster steps of the selection
                install_indexer_scores_by_prompt(
                    self.model, getattr(config.text_config, "indexer_scores_by_prompt", None),
                    config.decision_indexed_attention,
                )
        # N-gram embedding tables (Qwen4's) kept in CPU memory (see cpu_tables.py)
        if getattr(config, "decision_ngram_device", None) == "cpu":
            from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled

            if is_deepspeed_zero3_enabled():
                raise ValueError("decision_ngram_device: cpu does not support DeepSpeed ZeRO-3 yet.")
            if not keep_ngram_tables_on_cpu(self.model):
                raise ValueError(
                    "decision_ngram_device: cpu needs n-gram embedding tables, and "
                    f"{type(self.model).__name__} has none."
                )
            freeze_ngram_tables(self.model)
            ignore_ngram_tables_in_ddp(self)
            # Their rows gathered into page-locked memory, with the opt-in setting
            pin_ngram_rows(self.model, getattr(config.text_config, "ngram_rows_pinned", False))
        # Set by the training workflow when sequence parallelism is enabled
        self.sequence_parallel_group = None
        if getattr(config.text_config, "moe_topk_renormalize", True) is False:
            keep_topk_weights(self.model, getattr(config.text_config, "moe_topk_norm_k", None))
        # Weights stored in 4 or 8 bits, which their modules expand as they run (see quantized.py)
        install_quantized_weights(self.model, config.text_config)
        # Steps of Qwen4's layers fused into single passes, with the same bits, with their opt-in settings (see
        # fused_layers.py). They wrap the forwards that install_quantized_weights may have changed.
        install_fused_layers(self.model, config.text_config)

        self.post_init()

    def _bidirectional_backbone(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.LongTensor],
        **kwargs,
    ) -> Any:
        """
        Runs the backbone with bidirectional attention over the prompt (decision_attention). Its
        attention layers get a 4D mask in which every real token attends to every real token and no
        token attends to padding. On a hybrid backbone with recurrent layers (layer type
        linear_attention, as Qwen3.5's Gated DeltaNet layers), only the full attention layers get
        it, and the recurrent layers, which are causal by construction, get the padding mask of the
        causal path. Indexed attention layers (Qwen4's) get the counts of valid tokens that their
        indexers expect, and attend in both directions through their indexers' selection (see
        indexed_attention.py), with SDPA or eager attention. A backbone with a per-layer n-gram
        embedding (Qwen4's ple_layer_ids) is also given the token ids, which it would otherwise have
        to recover from the embeddings.

        Args:
            input_ids: Token ids of shape [batch, seq_len], right-padded.
            attention_mask: Attention mask of shape [batch, seq_len], or None if nothing is padded.
            position_ids: Optional position ids of shape [batch, seq_len].
            kwargs: Passed to the backbone.

        Returns:
            The backbone's output.
        """
        from transformers.masking_utils import create_bidirectional_mask

        inputs_embeds = self.model.get_input_embeddings()(input_ids)
        if attention_mask is None:
            attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=input_ids.device)
        mask = create_bidirectional_mask(
            config=self.model.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            # A skipped (None) mask would let SDPA fall back to its causal mask, so the mask is always built
            allow_is_bidirectional_skip=False,
        )
        layer_types = getattr(self.model.config, "layer_types", None) or []
        if "linear_attention" in layer_types:
            from transformers.masking_utils import create_recurrent_attention_mask

            unknown = set(layer_types) - {"full_attention", "linear_attention", "indexed_attention"}
            if unknown:
                raise ValueError(f"decision_attention='bidirectional' does not support layer types {sorted(unknown)}.")
            mask = {
                "full_attention": mask,
                "linear_attention": create_recurrent_attention_mask(
                    config=self.model.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache=None,
                    position_ids=position_ids,
                ),
            }
            if "indexed_attention" in layer_types:
                from transformers.masking_utils import create_compression_mask

                if (getattr(self.model.config, "_attn_implementation", None) or "").startswith("flash"):
                    raise ValueError(
                        "Bidirectional indexed attention needs SDPA or eager attention: flash attention ignores the "
                        "indexers' selection."
                    )
                mask["indexed_attention"] = create_compression_mask(
                    config=self.model.config, inputs_embeds=inputs_embeds, attention_mask=attention_mask
                )
        if getattr(self.model.config, "ple_layer_ids", None):
            kwargs["ple_input_ids"] = input_ids
        if getattr(self.model.config, "_attn_implementation", None) == "flash_attention_2":
            # Flash attention ignores the mask's shape and needs to be told not to be causal
            kwargs["is_causal"] = False
        return self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
            **kwargs,
        )

    def _prefix_bidir_backbone(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        prefix_end: torch.LongTensor,
        position_ids: Optional[torch.LongTensor],
        **kwargs,
    ) -> Any:
        """
        Runs the backbone with Strands Decider v2's prefix_bidir attention (decision_attention), with the masks of
        prefix_bidir_layer_masks. The backbone is given the token ids rather than their embeddings, since Gemma 4
        E2B's and E4B's per-layer inputs would otherwise be found by comparing every embedding with the whole
        embedding table, which runs out of memory on long prompts. The batch is right-padded to a multiple of
        PREFIX_BIDIR_LENGTH_MULTIPLE tokens, with the padding masked, and the hidden states of the padding are
        dropped afterwards, so that the positions the head reads, and their values, are those of the batch as given.

        Args:
            input_ids: Token ids of shape [batch, seq_len], right-padded.
            attention_mask: Attention mask of shape [batch, seq_len], or None if nothing is padded.
            prefix_end: The length of each prompt's state part, of shape [batch].
            position_ids: Optional position ids of shape [batch, seq_len].
            kwargs: Passed to the backbone.

        Returns:
            The backbone's output.
        """
        if attention_mask is None:
            attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=input_ids.device)
        seq_len = input_ids.size(1)
        extra = -seq_len % PREFIX_BIDIR_LENGTH_MULTIPLE
        if extra:
            pad_token_id = getattr(self.config.text_config, "pad_token_id", None) or 0
            input_ids = F.pad(input_ids, (0, extra), value=pad_token_id)
            attention_mask = F.pad(attention_mask, (0, extra), value=0)
            if position_ids is not None:
                # Continues each row's positions into the padding, which no real token attends to
                tail = position_ids[:, -1:] + torch.arange(1, extra + 1, device=position_ids.device)
                position_ids = torch.cat([position_ids, tail], dim=1)
        dtype = self.model.get_input_embeddings().weight.dtype
        masks = prefix_bidir_layer_masks(self.model.config, attention_mask, prefix_end, dtype)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=masks,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
            **kwargs,
        )
        if extra:
            outputs.last_hidden_state = outputs.last_hidden_state[:, :seq_len]
        return outputs

    def get_input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.set_input_embeddings(value)

    @contextlib.contextmanager
    def _same_head_dropout_in_group(self, device: torch.device) -> Generator[None, None, None]:
        """
        Makes every rank of a sequence parallel group use the same dropout masks in the head, by
        seeding them with a number drawn on the group's first rank. Every rank must compute exactly
        the same loss, because the backward of ZigZagGatherScatter keeps only each rank's own part of
        the gradient and relies on the other ranks to supply theirs.

        Args:
            device: The device of the hidden states.
        """
        group = self.sequence_parallel_group
        if group is None or not self.training or not isinstance(self.decision_head.dropout, nn.Dropout):
            yield
            return
        seed = torch.randint(2**62, (1,), device=device)
        dist.broadcast(seed, src=dist.get_global_rank(group, 0), group=group)
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(int(seed.item()))
            yield

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        opt_idx: torch.LongTensor,
        answer_idx: torch.LongTensor,
        position_ids: Optional[torch.LongTensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        prefix_end: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> DecisionModelOutput:
        """
        Args:
            input_ids: Token ids of shape [batch, seq_len], right-padded. With sequence
                parallelism, every rank of the group is given the same whole prompts, and seq_len
                must be a multiple of 2 * sequence_parallel_size.
            attention_mask: Attention mask of shape [batch, seq_len]. Not passed to HMF's hybrid
                backbones (see uses_padding_mask), nor to any backbone with sequence parallelism,
                nor read when seq_lens is given.
            opt_idx: Position of the last token of each option's line, of shape
                [batch, num_options]. Rows with fewer options are padded with -1.
            answer_idx: Position of the answer marker, of shape [batch].
            position_ids: Optional position ids of shape [batch, seq_len].
            seq_lens: Optional length of each prompt without padding, of shape [batch], on the model's
                device. Given, the backbone runs without a mask and makes the CPU wait for nothing (see
                the module's docstring). It needs a stock backbone with flash attention, and no
                sequence parallelism.
            prefix_end: The length of each prompt's state part, of shape [batch], which
                decision_attention: prefix_bidir needs and the other modes ignore.
            kwargs: Passed to the backbone.

        Returns:
            A DecisionModelOutput with the option logits and log-probabilities.
        """
        prefix_bidir = self.config.decision_attention == "prefix_bidir"
        if prefix_bidir and prefix_end is None:
            raise ValueError(
                "decision_attention='prefix_bidir' needs prefix_end, the length of each prompt's state part (see the "
                "strands_chat prompt format)."
            )
        if seq_lens is not None:
            self._check_varlen(input_ids.size(1))
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=None,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
                **varlen_kwargs(seq_lens, input_ids.size(1)),
                **({"is_causal": False} if self.config.decision_attention == "bidirectional" else {}),
                **kwargs,
            )
            return self._head_outputs(outputs.last_hidden_state, opt_idx, answer_idx)

        if not self.pass_attention_mask:
            attention_mask = None

        group = self.sequence_parallel_group
        if self.config.decision_attention in ("bidirectional", "prefix_bidir") and group is not None:
            raise ValueError(
                f"decision_attention={self.config.decision_attention!r} does not support sequence parallelism."
            )
        if group is not None:
            sp_size, sp_rank = dist.get_world_size(group), dist.get_rank(group)
            seq_len = input_ids.size(1)
            if seq_len % (2 * sp_size) != 0:
                raise ValueError(
                    f"With sequence parallelism, the padded prompt length ({seq_len}) must be a multiple "
                    f"of 2 * sequence_parallel_size ({2 * sp_size}); see decision_pad_to_multiple_of."
                )
            if position_ids is None:
                position_ids = torch.arange(seq_len, device=input_ids.device).expand(input_ids.size(0), -1)
            # Each rank runs the backbone on its zig-zag chunks, at their positions in the whole prompts. The
            # padding mask is left out, which is exact for right-padded prompts (see uses_padding_mask).
            input_ids = zigzag_local(input_ids, sp_rank, sp_size)
            position_ids = zigzag_local(position_ids, sp_rank, sp_size)
            attention_mask = None

        if self.config.decision_attention == "bidirectional":
            outputs = self._bidirectional_backbone(input_ids, attention_mask, position_ids, **kwargs)
        elif prefix_bidir:
            outputs = self._prefix_bidir_backbone(input_ids, attention_mask, prefix_end, position_ids, **kwargs)
        else:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
                **kwargs,
            )
        hidden_states = outputs.last_hidden_state  # [batch, seq_len, hidden_size]
        if group is not None:
            # Every rank gathers the hidden states of the whole prompts, which answer_idx and opt_idx index
            hidden_states = ZigZagGatherScatter.apply(hidden_states, group, sp_rank, sp_size, 2 * sp_size)
        return self._head_outputs(hidden_states, opt_idx, answer_idx)

    def varlen_max_length(self) -> Optional[int]:
        """
        The longest padded batch that can run from prompt lengths (seq_lens), or None if batches of any length can.
        A backbone with indexed attention (Qwen4's) takes seq_lens only for batches within its indexers' budget.
        Raises if the model cannot run from prompt lengths at all (see _check_varlen).
        """
        self._check_varlen()
        if "indexed_attention" in (getattr(self.model.config, "layer_types", None) or []):
            return short_prompt_budget(self.model)
        return None

    def _check_varlen(self, length: Optional[int] = None) -> None:
        """
        Raises if the model cannot run from prompt lengths (seq_lens) instead of a mask, for a batch of the given
        padded length if one is given, and the first time it can, keeps the prompts' boundaries away from its
        recurrent layers and its per-layer n-gram embedding (see _drop_varlen_kwargs).
        """
        if self.config.decision_attention == "prefix_bidir":
            raise ValueError(
                "decision_attention='prefix_bidir' cannot run from prompt lengths (seq_lens), nor through CUDA graphs, "
                "since it needs a mask and SDPA or eager attention."
            )
        layer_types = set(getattr(self.model.config, "layer_types", None) or [])
        if "indexed_attention" in layer_types:
            # Indexed attention layers run batches within their budget with flash attention 2 (indexed_attention.py)
            from transformers.utils import is_flash_attn_2_available

            budget = short_prompt_budget(self.model)
            if budget is None:
                raise ValueError(
                    "With indexed attention (Qwen4's), seq_lens and CUDA graphs need decision_attention: "
                    "bidirectional, which runs batches within the indexers' budget with flash attention 2. Causal "
                    "attention needs the indexers' selection and a mask."
                )
            other = layer_types - {"indexed_attention", "linear_attention"}
            if other:
                raise ValueError(
                    f"With indexed attention, seq_lens supports backbones whose other layers are linear attention "
                    f"only, and this one also has layer types {sorted(other)}."
                )
            if not is_flash_attn_2_available():
                raise ValueError(
                    "With indexed attention, seq_lens runs the attention layers with flash attention 2, which needs "
                    "the flash_attn package and a GPU."
                )
            if self.model.dtype not in (torch.bfloat16, torch.float16):
                raise ValueError(
                    f"With indexed attention, seq_lens runs the attention layers with flash attention 2, which needs "
                    f"a model in bfloat16 or float16, and this one is in {self.model.dtype}."
                )
            if length is not None and length > budget:
                raise ValueError(
                    f"With indexed attention, seq_lens takes batches of at most the indexers' budget ({budget} "
                    f"tokens), and this batch has {length}. Longer batches need a mask."
                )
        else:
            attn_implementation = getattr(self.model.config, "_attn_implementation", None) or ""
            if not self.pass_attention_mask or not attn_implementation.startswith("flash_attention"):
                raise ValueError(
                    f"seq_lens needs a stock Hugging Face backbone with flash attention, and "
                    f"{type(self.model).__name__} uses {attn_implementation or 'no attention implementation'}."
                )
        if self.sequence_parallel_group is not None:
            raise ValueError("seq_lens does not support sequence parallelism.")
        if not getattr(self, "_varlen_hooks_added", False):
            for layer in getattr(self.model, "layers", []):
                for name in ("linear_attn", "ple"):
                    if getattr(layer, name, None) is not None:
                        getattr(layer, name).register_forward_pre_hook(_drop_varlen_kwargs, with_kwargs=True)
            self._varlen_hooks_added = True

    def _head_outputs(
        self, hidden_states: torch.Tensor, opt_idx: torch.LongTensor, answer_idx: torch.LongTensor
    ) -> DecisionModelOutput:
        """
        The pointer head's outputs from the backbone's hidden states.

        Args:
            hidden_states: The backbone's last hidden states, of shape [batch, seq_len, hidden_size].
            opt_idx: Position of the last token of each option's line, of shape [batch, num_options],
                padded with -1.
            answer_idx: Position of the answer marker, of shape [batch].

        Returns:
            A DecisionModelOutput with the option logits and log-probabilities.
        """
        batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        answer_states = hidden_states[batch_idx, answer_idx]  # [batch, hidden_size]

        # Padded options (-1) are clamped to position 0; their logits are masked in the head
        option_mask = opt_idx >= 0
        option_pos = opt_idx.clamp_min(0)
        option_states = hidden_states[batch_idx.unsqueeze(-1), option_pos]  # [batch, num_options, hidden_size]

        with self._same_head_dropout_in_group(hidden_states.device):
            logits = self.decision_head(answer_states, option_states, option_mask)
        log_probs = masked_log_softmax(logits, option_mask)

        return DecisionModelOutput(logits=logits, log_probs=log_probs)
