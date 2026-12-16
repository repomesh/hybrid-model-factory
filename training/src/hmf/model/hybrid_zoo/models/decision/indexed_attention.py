"""
Bidirectional attention for backbones with indexed attention, such as Qwen4's (layer type indexed_attention).

In indexed attention, a small indexer averages the keys over groups of consecutive tokens, scores each group against
each query, and lets the query attend only to the tokens of its best groups, up to a budget of tokens, plus the
tokens of the unfinished group at its end. Attention then runs on that selection only, with a mask (SDPA and eager)
built from the selected indices. Causality comes entirely from the selection, which only considers the groups that
end before the query (select_compression_indices in the backbone's modeling file).

For a decision model with bidirectional attention (decision_attention), every query instead chooses among all the
complete groups of its own prompt, and the prompt's unfinished last group is always included:

    - "sparse" (decision_indexed_attention) keeps the indexer's choice within the budget, so a prompt no longer than
      the budget is attended as a whole, and longer prompts are attended sparsely in both directions;
    - "dense" leaves the indexer's scores unused and attends to every token of the prompt.

Both are the same for prompts no longer than the budget. Padding queries are given their prompt's selection, so
that no row of the attention is empty. Packed sequences are not supported.

The non-causal selection replaces the backbone's select_compression_indices during each indexer's own forward
(install_bidirectional_indexing), not around the whole model's forward, so that gradient checkpointing, which runs
a layer's forward again during the backward pass, recomputes the same selection.

Within the budget, both modes select every token of the prompt, so the indexer's scores change nothing. For a batch
whose padded length is at most the budget, which the batch's shape tells without reading anything from the GPU,
bidirectional attention therefore skips the indexer (install_short_prompt_attention): the attention runs on the mask
in which every query sees its prompt's tokens, the mask the selection would have given, with the same attention
computation. Longer batches, and calls with a cache, run the indexer as above. Only bidirectional attention takes this
path; causal attention is left as the backbone has it.

A batch within the budget may instead come with each prompt's boundaries (cu_seq_lens_q and the rest, which the
decision model passes when it is given the prompts' lengths, seq_lens), and no mask. The layer then attends with flash
attention 2, which reads the boundaries, so that the pass makes the CPU wait for nothing and can be recorded in a CUDA
graph. The backbone itself keeps the attention it was loaded with, since Qwen4 declares flash attention unsupported
for its indexed attention, and only the layer's call sees a copy of its config that asks for flash attention 2. A
batch with boundaries that is longer than the budget is refused, since the indexer's selection needs a mask.

Beyond the budget, the opt-in indexer_scores_by_prompt setting (install_indexer_scores_by_prompt) makes the selection
faster, with the same bits unless it scores the queries in blocks. It scores each prompt of a batch alone, which keeps
the indexer's product from copying its keys once per query, and can run the product as one GEMM, the relu-sum over the
heads in one pass, both of them in one pass, the top-k over filtered candidates, and the steps after the top-k in one
pass. The opt-in selected_attention_kernel setting (install_selected_attention) then attends over each query's
selected keys only, rather than over every key with a dense mask of the selection, which changes the answers by
rounding only. The Triton kernels of these steps are in indexed_attention_kernels.py.
"""

import contextlib
import copy
import functools
import inspect
import math
import sys
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import indexed_attention_kernels as kernels


INDEXED_ATTENTION = ("sparse", "dense")


def is_indexer(module: nn.Module) -> bool:
    """Whether a module is an indexed attention layer's indexer (Qwen4's QSAIndexer)."""
    return hasattr(module, "token_budget") and hasattr(module, "compress_ratio") and hasattr(module, "index_qk_proj")


def bidirectional_compression_indices(
    scores: torch.Tensor,
    attention_mask: torch.Tensor,
    budget: int,
    group_size: int,
    include_tail: bool = True,
    dense: bool = False,
    fused_positions: bool = False,
    filtered_topk: bool = False,
) -> torch.Tensor:
    """
    Returns the positions each query attends to, with every query choosing among all the complete groups of its
    prompt, in the form of the backbone's select_compression_indices: shape [batch, queries, selected], with -1 for
    unused selections.

    Args:
        scores: The indexer's scores of each group for each query, of shape [batch, queries, groups].
        attention_mask: The cumulative counts of valid tokens that the backbone builds (create_compression_mask),
            of shape [batch, tokens + 1] or [tokens + 1].
        budget: The most tokens a query's groups may hold.
        group_size: The number of tokens of a group.
        include_tail: Whether the tokens of the prompt's unfinished last group are added beyond the budget.
        dense: Whether every token of the prompt is selected, whatever the scores.
        fused_positions: Whether the steps after the top-k run in one Triton pass where it can (see
            indexed_attention_kernels.selection_positions), with the same result.
        filtered_topk: Whether the top-k runs over filtered candidates where it can (see
            indexed_attention_kernels.filtered_topk), with the same result.

    Returns:
        The selected positions.
    """
    attention_mask = torch.atleast_2d(attention_mask)
    counts = attention_mask[:, -(scores.shape[-2] + 1) :]
    _refuse_packed_sequences(counts)
    # The number of valid tokens of each prompt; ranks below it are its tokens, whatever the padding
    total = counts[:, -1:].unsqueeze(-1)

    if dense:
        ranks = torch.arange(int(total.max()), device=scores.device)
        indices = ranks.expand(*scores.shape[:2], -1).masked_fill(ranks >= total, -1)
    else:
        complete_groups = total // group_size
        k = min(budget // group_size, scores.shape[-1])
        if filtered_topk:
            top_scores, groups = kernels.filtered_topk(scores, complete_groups, k)
        else:
            candidates = torch.arange(scores.shape[-1], device=scores.device)
            scores = scores.masked_fill(candidates >= complete_groups, float("-inf"))
            top_scores, groups = scores.topk(k, dim=-1)
        if fused_positions and kernels.selection_positions_takes(groups, top_scores, attention_mask):
            return kernels.selection_positions(groups, top_scores, attention_mask, group_size, budget, include_tail)
        groups = groups.masked_fill(top_scores == float("-inf"), -1)

        offsets = torch.arange(group_size, device=scores.device)
        indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
        if indices.shape[-1] < budget:
            indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)
        if include_tail:
            tail = complete_groups * group_size + offsets[:-1]
            tail = tail.masked_fill(tail >= total, -1).expand(*scores.shape[:2], -1)
            indices = torch.cat((indices, tail), dim=-1)

    # Convert valid-token ranks into positions, as the backbone's selection does
    positions = torch.searchsorted(attention_mask, indices.flatten(1), right=True, out_int32=True).reshape_as(indices)
    return torch.where(indices >= 0, positions - 1 + attention_mask[0, 0], -1)


def _refuse_packed_sequences(counts: torch.Tensor) -> None:
    """
    Raises if the cumulative counts of valid tokens show packed sequences. The check reads the GPU, so it is skipped
    while a CUDA graph is being recorded, which it would otherwise break.
    """
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    if (counts.diff(dim=1) > 1).any():
        raise ValueError("Bidirectional indexed attention does not support packed sequences.")


def prompt_key_mask(attention_mask: torch.Tensor, batch: int, length: int) -> torch.Tensor:
    """
    The attention mask in which every query, padding included, sees every token of its prompt and no padding, which
    is what both bidirectional modes select for a prompt within the indexer's budget.

    Args:
        attention_mask: The cumulative counts of valid tokens that the backbone builds (create_compression_mask),
            of shape [batch, tokens + 1] or [tokens + 1].
        batch: The batch size.
        length: The number of tokens of the batch, padding included.

    Returns:
        A boolean mask of shape [batch, 1, length, length], True where a query may attend to a key.
    """
    counts = torch.atleast_2d(attention_mask)[:, -(length + 1) :]
    _refuse_packed_sequences(counts)
    keys = counts.diff(dim=1) == 1  # a valid token adds one to the count, a padding token nothing
    return keys[:, None, None, :].expand(batch, 1, length, length).clone()


class _PromptSelection:
    """What a skipped indexer returns in place of its selection: the mask the selection would have given."""

    def __init__(self, mask: torch.Tensor):
        self.mask = mask


def _mask_from_selection(config, topk_indices, query_states, kv_length):
    """build_attention_mask_from_topk for a skipped indexer, whose selection is already a mask."""
    return topk_indices.mask


@contextlib.contextmanager
def _replaced(target, **values):
    """Sets attributes of target (an object or a Python module) within the block, and restores them after it."""
    missing = object()
    originals = {name: vars(target).get(name, missing) for name in values}
    try:
        for name, value in values.items():
            setattr(target, name, value)
        yield
    finally:
        for name, original in originals.items():
            if original is missing:
                vars(target).pop(name, None)
            else:
                setattr(target, name, original)


def _flash_attention_config(config):
    """
    A copy of an attention layer's config that asks for flash attention 2. It sets _attn_implementation_internal on
    the copy directly, since the _attn_implementation setter would also set it on the sub-configs, which the copy
    shares with config.
    """
    flash = copy.copy(config)
    flash._attn_implementation_internal = "flash_attention_2"
    return flash


def _no_mask(config, topk_indices, query_states, kv_length):
    """build_attention_mask_from_topk for the selected-attention kernel, which reads the selection itself."""
    return None


def _selected_attention_config(config):
    """A copy of an attention layer's config that asks for the selected-attention kernel, as _flash_attention_config."""
    selected = copy.copy(config)
    selected._attn_implementation_internal = kernels.register_selected_attention()
    return selected


def _short_prompt_forward(attention: nn.Module, module_name: str, method: Callable) -> Callable:
    """
    Wraps an indexed attention layer's forward so that a batch within its indexer's budget skips the indexer, with
    flash attention 2 when it comes with the prompts' boundaries (see the module's docstring). A longer batch runs
    the selected-attention kernel if install_selected_attention set the layer's shortest length for it, and any other
    batch runs as before.
    """
    budget = attention.indexer.token_budget
    signature = inspect.signature(method)

    @functools.wraps(method)
    def forward(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        batch, length = bound.arguments["hidden_states"].shape[:2]
        counts = bound.arguments.get("attention_mask")
        extra = bound.arguments.get("kwargs", {})
        cache = bound.arguments.get("cache", extra.get("past_key_values"))
        indexer = attention.indexer
        if extra.get("cu_seq_lens_q") is not None:
            if length > budget or cache is not None:
                raise ValueError(
                    f"Indexed attention takes the prompts' boundaries (seq_lens) only for batches of at most its "
                    f"indexer's budget ({budget} tokens) and no cache, and this batch has {length} tokens"
                    f"{' and a cache' if cache is not None else ''}. Longer batches need a mask."
                )
            # Flash attention 2 reads the boundaries, and a flash attention config makes the layer build no mask
            with _replaced(indexer, forward=lambda *_, **__: None), \
                    _replaced(attention, config=_flash_attention_config(attention.config)):
                return method(*args, **kwargs)
        if length > budget or cache is not None or counts is None:
            min_length = getattr(attention, "selected_attention_min_length", None)
            if min_length is not None and cache is None and counts is not None and length >= min_length:
                # The kernel reads the indexer's selection itself, so the layer builds no mask
                with _replaced(sys.modules[module_name], build_attention_mask_from_topk=_no_mask), \
                        _replaced(attention, config=_selected_attention_config(attention.config)):
                    return method(*args, **kwargs)
            return method(*args, **kwargs)
        mask = prompt_key_mask(counts, batch, length)
        with _replaced(indexer, forward=lambda *_, **__: _PromptSelection(mask)), \
                _replaced(sys.modules[module_name], build_attention_mask_from_topk=_mask_from_selection):
            return method(*args, **kwargs)

    forward.short_prompt_budget = budget
    return forward


def short_prompt_budget(backbone: nn.Module) -> Optional[int]:
    """
    The largest padded length for which every indexed attention layer of backbone skips its indexer (the smallest of
    their budgets), or None if any of its indexed attention layers lacks the short-prompt path, or it has none.
    """
    budgets = [
        getattr(vars(module).get("forward"), "short_prompt_budget", None)
        for module in backbone.modules()
        if isinstance(getattr(module, "indexer", None), nn.Module) and is_indexer(module.indexer)
    ]
    if not budgets or None in budgets:
        return None
    return min(budgets)


def install_short_prompt_attention(backbone: nn.Module) -> int:
    """
    Makes every indexed attention layer of backbone skip its indexer for batches within the indexer's budget, as
    bidirectional attention allows (see the module's docstring), and returns the number of layers changed. It is for
    bidirectional attention only: a causal model's selection within the budget is not the whole prompt.

    Args:
        backbone: The decision model's backbone, whose indexers install_bidirectional_indexing has made bidirectional.

    Returns:
        The number of attention layers changed.
    """
    count = 0
    for module in backbone.modules():
        indexer = getattr(module, "indexer", None)
        if isinstance(indexer, nn.Module) and is_indexer(indexer):
            module_name = type(module).__module__
            if not hasattr(sys.modules[module_name], "build_attention_mask_from_topk"):
                raise ValueError(f"{module_name} has no build_attention_mask_from_topk to skip the indexer with.")
            module.forward = _short_prompt_forward(module, module_name, module.forward)
            count += 1
    return count


def _swapped(module_name: str, name: str, replacement: Callable, method: Callable) -> Callable:
    """Wraps method so that module_name's global `name` is replacement while it runs."""

    @functools.wraps(method)
    def forward(*args, **kwargs):
        module = sys.modules[module_name]
        original = getattr(module, name)
        setattr(module, name, replacement)
        try:
            return method(*args, **kwargs)
        finally:
            setattr(module, name, original)

    return forward


def install_bidirectional_indexing(backbone: nn.Module, mode: str) -> int:
    """
    Makes every indexer of backbone select non-causally (bidirectional_compression_indices), in the given
    decision_indexed_attention mode, and returns the number of indexers changed.

    Args:
        backbone: The decision model's backbone.
        mode: "sparse" or "dense" (see the module's docstring).

    Returns:
        The number of indexers changed.
    """
    if mode not in INDEXED_ATTENTION:
        raise ValueError(f"`decision_indexed_attention` must be one of {INDEXED_ATTENTION}, got {mode!r}.")
    selection = functools.partial(bidirectional_compression_indices, dense=mode == "dense")
    count = 0
    for module in backbone.modules():
        if is_indexer(module):
            module_name = type(module).__module__
            if not hasattr(sys.modules[module_name], "select_compression_indices"):
                raise ValueError(f"{module_name} has no select_compression_indices to make bidirectional.")
            module.forward = _swapped(module_name, "select_compression_indices", selection, module.forward)
            count += 1
    return count



SELECTED_ATTENTION_SETTINGS = ("min_length",)


def install_selected_attention(backbone: nn.Module, spec) -> int:
    """
    Makes the indexed attention layers of backbone attend beyond their indexers' budget with
    indexed_attention_kernels.selected_attention (the selected_attention_kernel setting), which reads only each
    query's selected keys, rather than run SDPA over every key with a dense mask of the selection, and returns the
    number of layers changed. Within the budget, nothing changes. Its answers differ from the masked path's by
    rounding only, since it sums the attention in another order.

    Args:
        backbone: The decision model's backbone, after install_short_prompt_attention.
        spec: True for every batch longer than the budget, a dict with min_length, the shortest padded length that
            runs the kernel, below which batches keep the masked path, or None or False for no change.
    """
    if not spec:
        return 0
    settings = dict(spec) if isinstance(spec, dict) else {}
    unknown = set(settings) - set(SELECTED_ATTENTION_SETTINGS)
    if unknown:
        raise ValueError(f"selected_attention_kernel: unknown settings {sorted(unknown)}.")
    min_length = int(settings.get("min_length", 0))
    count = 0
    for module in backbone.modules():
        budget = getattr(vars(module).get("forward"), "short_prompt_budget", None)
        if budget is not None:
            module.selected_attention_min_length = max(min_length, budget + 1)
            count += 1
    if not count:
        raise ValueError("selected_attention_kernel needs bidirectional indexed attention layers (Qwen4's).")
    return count

INDEXER_SCORES_SETTINGS = ("query_chunk", "one_gemm", "fused_sum", "fused_gemm", "fused_positions", "filtered_topk")
# For each shape, and float32 matmul setting, whether one GEMM gives the backbone's product with the same bits
_ONE_GEMM_SAME = {}
# For each shape, and float32 matmul setting, whether fused_scores gives the products' relu-sum with the same bits
_FUSED_SCORES_SAME = {}


def _shape_key(block: torch.Tensor, keys: torch.Tensor) -> tuple:
    """What decides cuBLAS's choice of kernel for a product, namely its shapes, its device, and the TF32 settings."""
    return (tuple(block.shape), tuple(keys.shape), block.device, torch.get_float32_matmul_precision(),
            torch.backends.cuda.matmul.allow_tf32)


def _relu_sum(products: torch.Tensor, head_dim: int) -> torch.Tensor:
    """The indexer's relu, sum over its heads, and scale, in one Triton pass where it can, with the same bits."""
    if kernels.relu_sum_takes(products):
        return kernels.relu_sum(products, head_dim)
    return products.relu().sum(dim=-2) / math.sqrt(head_dim)


def _one_gemm(block: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """torch.matmul(block, keys) as one GEMM, [1, Q * H, D] x [1, D, G], viewed as [1, Q, H, G]."""
    return torch.matmul(block.reshape(1, -1, block.shape[-1]), keys[:, 0]).view(*block.shape[:3], -1)


def _product(block: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """
    The backbone's product torch.matmul(block [1, Q, H, D], keys [1, 1, D, G]), as one GEMM [Q * H, D] x [D, G] for
    the shapes where that gives the same bits. cuBLAS chooses its kernel by shape. Where it runs both products on the
    same tensor-core kernel, their bits are equal, but for some lengths (2,052 or 6,150 tokens, for example), it runs
    the backbone's product on another kernel. So the first call of each shape computes both, returns the backbone's,
    and records whether they matched, and later calls of that shape use one GEMM only if they did. A shape not yet
    checked runs the backbone's product while a CUDA graph records.
    """
    key = _shape_key(block, keys)
    same = _ONE_GEMM_SAME.get(key)
    if same is None:
        reference = torch.matmul(block, keys)
        if not torch.cuda.is_current_stream_capturing():
            _ONE_GEMM_SAME[key] = torch.equal(_one_gemm(block, keys), reference)
        return reference
    return _one_gemm(block, keys) if same else torch.matmul(block, keys)


def _fused_scores(block: torch.Tensor, keys: torch.Tensor, head_dim: int) -> torch.Tensor:
    """
    _relu_sum(_product(block, keys)) from kernels.fused_scores, which writes only the scores, for the shapes where
    the two give the same bits. Each shape is checked on its first call, as _product checks its shapes.
    """
    queries, groups = block[0], keys[0, 0].transpose(0, 1)
    if not kernels.fused_scores_takes(queries, groups):
        return _relu_sum(_product(block, keys), head_dim)
    key = _shape_key(block, keys)
    same = _FUSED_SCORES_SAME.get(key)
    if same is None:
        reference = _relu_sum(_product(block, keys), head_dim)
        if not torch.cuda.is_current_stream_capturing():
            fused = kernels.fused_scores(queries, groups, head_dim).view_as(reference)
            _FUSED_SCORES_SAME[key] = torch.equal(fused, reference)
        return reference
    if same:
        return kernels.fused_scores(queries, groups, head_dim).view(1, queries.shape[0], -1)
    return _relu_sum(_product(block, keys), head_dim)


def scores_by_prompt(
    q: torch.Tensor,
    k: torch.Tensor,
    head_dim: int,
    query_chunk: Optional[int] = None,
    one_gemm: bool = False,
    fused_sum: bool = False,
    fused_gemm: bool = False,
) -> torch.Tensor:
    """
    Returns the indexer's scores, relu(q . k) summed over its heads and divided by sqrt(head_dim), computed for each
    prompt of the batch alone (see install_indexer_scores_by_prompt).

    Args:
        q: The indexer's queries, of shape [batch, queries, heads, head_dim].
        k: The groups' keys, of shape [batch, groups, head_dim].
        head_dim: The indexer's head size.
        query_chunk: The most queries scored at once, or None for all of a prompt's, which is the only choice with
            the backbone's bits, since cuBLAS chooses its kernel by the number of queries in a call.
        one_gemm: Whether a prompt's product runs as one GEMM, for the shapes where that gives the same bits (see
            _product).
        fused_sum: Whether the relu, the sum over the heads, and the scale run in one pass (see _relu_sum).
        fused_gemm: Whether, with one_gemm and fused_sum, the product and its relu-sum run in one pass, for the
            shapes where that gives the same bits (see _fused_scores).

    Returns:
        The scores, float32 of shape [batch, queries, groups].
    """
    rows = []
    for b in range(q.shape[0]):
        keys = k[b:b + 1].transpose(-1, -2).float().unsqueeze(1)
        parts, step = [], query_chunk or q.shape[1]
        for start in range(0, q.shape[1], step):
            block = q[b:b + 1, start:start + step].float()
            if fused_gemm and one_gemm and fused_sum:
                parts.append(_fused_scores(block, keys, head_dim))
                continue
            products = _product(block, keys) if one_gemm else torch.matmul(block, keys)
            if fused_sum:
                parts.append(_relu_sum(products, head_dim))
            else:
                parts.append(products.relu_().sum(dim=-2) / math.sqrt(head_dim))
        rows.append(parts[0] if len(parts) == 1 else torch.cat(parts, dim=1))
    return rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)


def _indexer_forward_by_prompt(indexer: nn.Module, previous: Callable, select: Callable, scores: Callable) -> Callable:
    """
    An indexer's forward as the backbone's (transformers 5.26's Qwen4 indexer), with scores for its scores and select
    for its selection. A call with a cache, which decodes, runs the previous forward.
    """
    module = sys.modules[type(indexer).__module__]

    @functools.wraps(previous)
    def forward(hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        if cache is not None or kwargs.get("past_key_values") is not None:
            return previous(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        batch_size, seq_length, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_length, -1, indexer.index_head_dim)
        group_size = indexer.compress_ratio
        cos, sin = position_embeddings
        qk = indexer.index_qk_proj(hidden_states)
        q, k = torch.split(
            qk, [indexer.index_n_heads * indexer.index_head_dim, indexer.index_kv_heads * indexer.index_head_dim],
            dim=-1,
        )
        q = indexer.q_layernorm(q.reshape(*hidden_shape))
        q = module.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = k.reshape(*hidden_shape).squeeze(2)
        rope_dim = cos.shape[-1]
        states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
        groups, _ = module.prepare_compression_groups(states, attention_mask, group_size=group_size, tail=None)
        keys, cos_groups, sin_groups = groups.split([indexer.index_head_dim, rope_dim, rope_dim], dim=-1)
        k = indexer.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
        k = module.apply_rotary_pos_emb(
            k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)
        return select(scores(q, k, indexer.index_head_dim), attention_mask, indexer.token_budget, group_size=group_size)

    return forward


def install_indexer_scores_by_prompt(backbone: nn.Module, spec, mode: str) -> int:
    """
    Makes backbone's bidirectional indexers compute their scores for each prompt of a batch alone
    (scores_by_prompt), with the opt-in steps of the indexer_scores_by_prompt setting, and returns the number of
    indexers changed.

    Qwen4's indexer scores every group of 4 tokens for every query with one product of float32 queries
    [batch, queries, 4, 128] and keys [batch, 1, 128, groups]. For a batch of one prompt, PyTorch runs it as one
    small product per query against the same keys, but for a batch of several, it first copies the keys once per
    query, which takes 256 GiB for two prompts of 32,768 tokens. Scored one prompt at a time, the keys are never
    copied. A batch of one prompt gets the backbone's bits, and each prompt of a larger batch gets the scores it gets
    alone, which can differ from the backbone's batched product in the last bits, since cuBLAS chooses its kernel by
    shape.

    Args:
        backbone: The decision model's backbone, after install_bidirectional_indexing.
        spec: True for each prompt's queries at once, or a dict of the settings in INDEXER_SCORES_SETTINGS, namely
            query_chunk, one_gemm, fused_sum, and fused_gemm (see scores_by_prompt), and fused_positions and
            filtered_topk (see bidirectional_compression_indices), or None or False for no change. Every setting
            but query_chunk gives the same bits.
        mode: The model's decision_indexed_attention, "sparse" or "dense", which the selection follows.
    """
    if not spec:
        return 0
    settings = dict(spec) if isinstance(spec, dict) else {}
    unknown = set(settings) - set(INDEXER_SCORES_SETTINGS)
    if unknown:
        raise ValueError(f"indexer_scores_by_prompt: unknown settings {sorted(unknown)}.")
    query_chunk = settings.get("query_chunk")
    if query_chunk is not None and int(query_chunk) < 1:
        raise ValueError(f"indexer_scores_by_prompt: query_chunk must be positive, got {query_chunk}.")
    select = functools.partial(
        bidirectional_compression_indices, dense=mode == "dense",
        fused_positions=bool(settings.get("fused_positions", False)),
        filtered_topk=bool(settings.get("filtered_topk", False)),
    )
    scores = functools.partial(
        scores_by_prompt, query_chunk=query_chunk, one_gemm=bool(settings.get("one_gemm", False)),
        fused_sum=bool(settings.get("fused_sum", False)), fused_gemm=bool(settings.get("fused_gemm", False)),
    )
    count = 0
    for module in backbone.modules():
        if is_indexer(module):
            module.forward = _indexer_forward_by_prompt(module, module.forward, select, scores)
            count += 1
    if not count:
        raise ValueError("indexer_scores_by_prompt needs Qwen4's indexers, and the backbone has none.")
    return count
