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
"""

import contextlib
import copy
import functools
import inspect
import sys
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        candidates = torch.arange(scores.shape[-1], device=scores.device)
        scores = scores.masked_fill(candidates >= complete_groups, float("-inf"))
        k = min(budget // group_size, scores.shape[-1])
        top_scores, groups = scores.topk(k, dim=-1)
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


def _short_prompt_forward(attention: nn.Module, module_name: str, method: Callable) -> Callable:
    """
    Wraps an indexed attention layer's forward so that a batch within its indexer's budget skips the indexer, with
    flash attention 2 when it comes with the prompts' boundaries (see the module's docstring), and any other batch
    runs as before.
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
