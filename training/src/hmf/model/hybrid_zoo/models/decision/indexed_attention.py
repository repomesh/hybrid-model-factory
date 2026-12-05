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
"""

import functools
import sys
from typing import Callable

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
    if (counts.diff(dim=1) > 1).any():
        raise ValueError("Bidirectional indexed attention does not support packed sequences.")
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
