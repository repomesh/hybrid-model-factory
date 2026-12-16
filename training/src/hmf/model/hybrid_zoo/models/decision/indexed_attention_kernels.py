"""
Triton kernels for the selection step of Qwen4's indexed attention, which the indexer_scores_by_prompt setting turns
on (see indexed_attention.py). Each gives the same bits as the PyTorch operations it replaces, and each has a check of
what it takes, so that other inputs run those operations instead:

    - relu_sum: the indexer's relu, the sum over its heads, and the scale, in one pass over the products;
    - fused_scores: the products and that relu-sum in one pass, which writes only the scores;
    - selection_positions: the steps after the top-k, from each query's best groups to the key positions it attends
      to;
    - filtered_topk: the masked top-k over each query's scores, run over a filtered set of candidates.

Matching PyTorch's bits takes care in three places. Triton folds a round trip such as x.to(bfloat16).to(float32) into
x, so roundings that matter are written with integer operations. A sum gives PyTorch's bits only if it adds in the
same order, so the heads are summed in order from the first. A product gives cuBLAS's bits only if cuBLAS runs the
same tensor-core computation, which it chooses by shape, so indexed_attention.py checks each shape on its first call
before it uses fused_scores.

The module imports without Triton, so that indexed_attention.py can ask what the kernels take on any machine.
"""

import math

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None


# filtered_topk runs from this many groups (32,768 tokens) on, since below it torch.topk alone is as fast
FILTER_MIN_GROUPS = 8192
# The candidates filtered_topk keeps per query, several times the 512 groups a query selects
FILTER_CAPACITY = 1024


if triton is not None:

    @triton.jit
    def _relu_sum_kernel(products, out, groups, n, inverse, H: tl.constexpr, BLOCK: tl.constexpr):
        """Sums relu(product) over the H heads, in order from the first, for BLOCK scores, then scales the sums."""
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        keep = i < n
        query, group = i // groups, i % groups
        total = tl.zeros((BLOCK,), tl.float32)
        for head in tl.static_range(H):
            total += tl.maximum(tl.load(products + (query * H + head) * groups + group, mask=keep, other=0.0), 0.0)
        tl.store(out + i, total * inverse, mask=keep)

    @triton.jit
    def _tf32(x):
        """Rounds x to TF32 (10 bits of mantissa) to nearest even, as cuBLAS rounds the inputs of a TF32 product."""
        bits = x.to(tl.uint32, bitcast=True)
        bits = (bits + 0xFFF + ((bits >> 13) & 1)) & 0xFFFFE000
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _head_products(q, keys, queries, head, Q, H: tl.constexpr, D: tl.constexpr):
        """relu of one head's TF32 products of the queries with a tile of keys."""
        dims = tl.arange(0, D)
        rows = tl.load(q + (queries[:, None] * H + head) * D + dims[None, :], mask=queries[:, None] < Q, other=0.0)
        return tl.maximum(tl.dot(_tf32(rows), keys, input_precision="tf32"), 0.0)

    @triton.jit
    def _fused_scores_kernel(q, k, out, Q, G, inverse, H: tl.constexpr, D: tl.constexpr, BQ: tl.constexpr,
                             BN: tl.constexpr):
        """Writes the scores of BQ queries against BN groups, from the products of the 4 heads summed in order."""
        queries = tl.program_id(0).to(tl.int64) * BQ + tl.arange(0, BQ)
        columns = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
        dims = tl.arange(0, D)
        keys = _tf32(tl.load(k + columns[None, :] * D + dims[:, None], mask=columns[None, :] < G, other=0.0))
        total = tl.zeros([BQ, BN], tl.float32)
        total += _head_products(q, keys, queries, 0, Q, H, D)
        total += _head_products(q, keys, queries, 1, Q, H, D)
        total += _head_products(q, keys, queries, 2, Q, H, D)
        total += _head_products(q, keys, queries, 3, Q, H, D)
        inside = (queries[:, None] < Q) & (columns[None, :] < G)
        tl.store(out + queries[:, None] * G + columns[None, :], total * inverse, mask=inside)

    @triton.jit
    def _positions_kernel(groups, top, mask, starts, out, L, K, BUDGET, W, S, stride_mask, GS: tl.constexpr,
                          BLOCK: tl.constexpr, STEPS: tl.constexpr):
        """
        Writes one query's key positions, from its K best groups, its prompt's tail, and the cumulative counts of
        valid tokens (see selection_positions).
        """
        r = tl.program_id(0).to(tl.int64)
        b = r // L
        j = tl.arange(0, BLOCK)
        slot = j // GS
        inside = slot < K
        group = tl.load(groups + r * K + slot, mask=inside, other=-1)
        score = tl.load(top + r * K + slot, mask=inside, other=0.0)
        group = tl.where(score == float("-inf"), -1, group)
        rank = tl.where(inside, tl.maximum(group * GS + j % GS, -1), -1)
        row = mask + b * stride_mask
        total = tl.load(row + S - 1).to(tl.int64)
        tail = (total // GS) * GS + (j - BUDGET)
        tail = tl.where(tail >= total, -1, tail)
        rank = tl.where(j >= BUDGET, tail, rank)
        # The counts of a prompt's tokens rise by one per token after the last index whose count is the row's first
        # count c0, so the first index with a count above rank v is that index + 1 + v - c0 (0 for v below c0).
        # Each guess is checked, and since the counts never decrease, a guess that passes is searchsorted's answer.
        # A binary search runs only if some guess fails, as it does for a mask with gaps.
        c0 = tl.load(row).to(tl.int64)
        start = tl.load(starts + b).to(tl.int64)
        guess = tl.where(rank < c0, 0, start + rank - c0)
        guess = tl.minimum(tl.maximum(guess, 0), S)
        at = tl.load(row + guess, mask=guess < S, other=0).to(tl.int64)
        before = tl.load(row + guess - 1, mask=guess > 0, other=0).to(tl.int64)
        right = ((guess >= S) | (at > rank)) & ((guess == 0) | (before <= rank))
        low = guess
        if tl.sum(((rank >= 0) & (~right)).to(tl.int32), 0) > 0:
            low = tl.zeros([BLOCK], tl.int64)
            high = tl.full([BLOCK], 0, tl.int64) + S
            for _ in tl.static_range(STEPS):
                active = low < high
                middle = (low + high) // 2
                below = tl.load(row + middle, mask=active, other=0).to(tl.int64) <= rank
                low = tl.where(active & below, middle + 1, low)
                high = tl.where(active & (~below), middle, high)
        first = tl.load(mask).to(tl.int64)
        position = tl.where(rank >= 0, low - 1 + first, -1)
        tl.store(out + r * W + j, position.to(out.dtype.element_ty), mask=j < W)

    @triton.jit
    def _filter_kernel(scores, limits, values, indices, counts, L, G, K: tl.constexpr, CAP: tl.constexpr,
                       BLOCK: tl.constexpr, CHUNKS: tl.constexpr, BITS: tl.constexpr):
        """Keeps, in index order, the scores of one query that reach a key that at least K of its scores reach."""
        row = tl.program_id(0).to(tl.int64)
        offsets = tl.arange(0, BLOCK)
        valid = offsets < G
        x = tl.load(scores + row * G + offsets, mask=valid, other=0.0)
        # The scores beyond the prompt's complete groups, which the selection masks with -inf
        x = tl.where(offsets >= tl.load(limits + row // L), float("-inf"), x)
        # Each score's radix key, as torch.topk ranks them, with NaN highest
        bits = x.to(tl.uint32, bitcast=True)
        key = bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
        key = tl.where(x != x, tl.full([BLOCK], 0xFFFFFFFF, tl.uint32), key)
        key = tl.where(valid, key, tl.zeros_like(key))
        # The maxima of strided chunks (scores j, j + BLOCK / CHUNKS, and so on), which give a tighter key than
        # contiguous chunks, since neighboring groups score alike. A chunk whose maximum reaches the key holds a
        # score that reaches it, so at least K scores reach the largest key that K of the maxima reach.
        maxima = tl.max(tl.reshape(key, [CHUNKS, BLOCK // CHUNKS]), 0)
        threshold = tl.zeros((), tl.uint32)
        for i in tl.static_range(BITS):
            trial = threshold | tl.full((), 1 << (31 - i), tl.uint32)
            threshold = tl.where(tl.sum((maxima >= trial).to(tl.int32), 0) >= K, trial, threshold)
        take = valid & (key >= threshold)
        # Each candidate's place in index order, from the candidates of the blocks of 32 before it and of its block
        chunked = tl.reshape(take.to(tl.int32), [BLOCK // 32, 32])
        per_block = tl.sum(chunked, 1)
        slot = tl.reshape((tl.cumsum(per_block, 0) - per_block)[:, None] + tl.cumsum(chunked, 1) - chunked, [BLOCK])
        count = tl.sum(per_block, 0)
        keep = take & (slot < CAP)
        tl.store(values + row * CAP + slot, x, mask=keep)
        tl.store(indices + row * CAP + slot, offsets.to(tl.int64), mask=keep)
        pad = tl.arange(0, CAP)
        tl.store(values + row * CAP + pad, tl.full([CAP], float("-inf"), tl.float32), mask=pad >= count)
        tl.store(indices + row * CAP + pad, tl.full([CAP], 0, tl.int64) + G, mask=pad >= count)
        tl.store(counts + row, count)


def _inverse_square_root(head_dim: int) -> float:
    """1 / sqrt(head_dim) in float32, the factor by which PyTorch divides a float32 tensor by that scalar."""
    return float(np.float32(1.0) / np.float32(math.sqrt(head_dim)))


def relu_sum_takes(products: torch.Tensor) -> bool:
    """Whether relu_sum takes these products, which must be contiguous float32 on a GPU with Triton."""
    return triton is not None and products.is_cuda and products.dtype == torch.float32 and products.is_contiguous()


def relu_sum(products: torch.Tensor, head_dim: int) -> torch.Tensor:
    """
    Returns products.relu().sum(dim=-2) / sqrt(head_dim) with the same bits, in one pass that reads the products
    once. The heads are summed in order from the first, and the division is a multiply by the float32 reciprocal, as
    PyTorch divides a tensor by a scalar.

    Args:
        products: The indexer's products, float32 of shape [batch, queries, heads, groups].
        head_dim: The indexer's head size.

    Returns:
        The scores, float32 of shape [batch, queries, groups].
    """
    batch, queries, heads, groups = products.shape
    out = torch.empty(batch, queries, groups, dtype=torch.float32, device=products.device)
    n = out.numel()
    if n:
        _relu_sum_kernel[(triton.cdiv(n, 1024),)](
            products, out, groups, n, _inverse_square_root(head_dim), H=heads, BLOCK=1024
        )
    return out


def fused_scores_takes(q: torch.Tensor, k: torch.Tensor) -> bool:
    """
    Whether fused_scores takes these queries and keys, which must be contiguous float32 on a GPU, of Qwen4's indexer
    shapes (4 heads of 128), without gradients.
    """
    return (
        triton is not None and q.is_cuda and k.is_cuda and q.dtype == k.dtype == torch.float32 and q.dim() == 3
        and k.dim() == 2 and q.shape[1] == 4 and q.shape[2] == k.shape[1] == 128 and q.is_contiguous()
        and k.is_contiguous() and q.numel() > 0 and k.numel() > 0
        and not (torch.is_grad_enabled() and (q.requires_grad or k.requires_grad))
    )


def fused_scores(q: torch.Tensor, k: torch.Tensor, head_dim: int) -> torch.Tensor:
    """
    Returns relu_sum of the TF32 products of the queries with the keys, from one pass that writes only the scores.
    Its bits are those of torch.matmul followed by relu_sum where cuBLAS runs the same tensor-core product, which
    indexed_attention.py checks for each shape.

    Args:
        q: The queries of one prompt, float32 of shape [queries, 4, 128].
        k: The groups' keys, float32 of shape [groups, 128].
        head_dim: The indexer's head size.

    Returns:
        The scores, float32 of shape [queries, groups].
    """
    queries, heads, dim = q.shape
    groups = k.shape[0]
    out = torch.empty((queries, groups), dtype=torch.float32, device=q.device)
    with torch.cuda.device(q.device):
        _fused_scores_kernel[(triton.cdiv(queries, 64), triton.cdiv(groups, 256))](
            q, k, out, queries, groups, _inverse_square_root(head_dim), H=heads, D=dim, BQ=64, BN=256, num_warps=8,
            num_stages=3,
        )
    return out


def selection_positions_takes(groups: torch.Tensor, top_scores: torch.Tensor, attention_mask: torch.Tensor) -> bool:
    """Whether selection_positions takes these tensors (see its docstring for their shapes and dtypes)."""
    return (
        triton is not None and groups.is_cuda and groups.dim() == 3 and groups.dtype == torch.int64
        and groups.is_contiguous() and groups.numel() > 0 and top_scores.shape == groups.shape
        and top_scores.dtype == torch.float32 and top_scores.is_contiguous()
        and attention_mask.device == groups.device and attention_mask.dim() == 2
        and attention_mask.dtype in (torch.int32, torch.int64) and attention_mask.stride(-1) == 1
    )


def selection_positions(groups: torch.Tensor, top_scores: torch.Tensor, attention_mask: torch.Tensor,
                        group_size: int, budget: int, include_tail: bool) -> torch.Tensor:
    """
    Returns what indexed_attention.bidirectional_compression_indices returns after its top-k, with the same values in
    the same dtype, in one pass per query. Those steps turn each query's best groups into token ranks (-1 for a group
    scored -inf), pad them to the budget, add the ranks of the prompt's unfinished last group (its tail), and convert
    the ranks into positions with torch.searchsorted over the cumulative counts of valid tokens, which takes about
    eight passes over tensors of [batch, queries, budget].

    Args:
        groups: Each query's best groups, int64 of shape [batch, queries, k].
        top_scores: Their scores, float32 of the same shape.
        attention_mask: The cumulative counts of valid tokens, int32 or int64 of shape [batch, tokens + 1].
        group_size: The number of tokens of a group.
        budget: The most tokens a query's groups may hold.
        include_tail: Whether the tokens of the prompt's tail are added beyond the budget.

    Returns:
        The key positions of each query, with -1 for unused places.
    """
    batch, length, k = groups.shape
    width = budget + (group_size - 1 if include_tail else 0)
    # The dtype of the positions (int32) minus 1 plus attention_mask[0, 0], as bidirectional_compression_indices has
    dtype = torch.result_type(torch.empty(1, dtype=torch.int32, device="meta"), attention_mask[0, 0])
    out = torch.empty((batch, length, width), dtype=dtype, device=groups.device)
    size = attention_mask.shape[-1]
    # Where each prompt's counts start to rise, from which the kernel guesses each position
    starts = torch.searchsorted(attention_mask, attention_mask[:, :1].contiguous(), right=True).reshape(-1)
    with torch.cuda.device(groups.device):
        _positions_kernel[(batch * length,)](
            groups, top_scores, attention_mask, starts, out, length, k, budget, width, size, attention_mask.stride(0),
            GS=group_size, BLOCK=triton.next_power_of_2(width), STEPS=size.bit_length() + 1, num_warps=4,
        )
    return out


def filtered_topk_takes(scores: torch.Tensor, k: int) -> bool:
    """
    Whether filtered_topk filters these scores, which must be contiguous float32 on a GPU, of FILTER_MIN_GROUPS to
    32,768 groups in multiples of 8, without gradients, and not while a CUDA graph records, since filtered_topk reads
    a count back from the GPU.
    """
    size = scores.shape[-1] if scores.dim() == 3 else 0
    return (
        triton is not None and scores.is_cuda and scores.dtype == torch.float32 and scores.dim() == 3
        and scores.is_contiguous() and FILTER_MIN_GROUPS <= size <= 32768 and size % 8 == 0
        and 0 < k <= FILTER_CAPACITY and size // 8 >= k and not (torch.is_grad_enabled() and scores.requires_grad)
        and not torch.cuda.is_current_stream_capturing()
    )


def filtered_topk(scores: torch.Tensor, complete_groups: torch.Tensor, k: int):
    """
    Returns scores.masked_fill(arange(G) >= complete_groups, -inf).topk(k, dim=-1), with the same values and indices
    in the same order.

    For each query, a kernel finds a key that at least k of its scores reach, from the maxima of chunks of 8 scores,
    and keeps the scores that reach it, in index order. torch.topk then runs over those candidates only. Every score
    that the full top-k takes reaches the key, so it is among the candidates, and since the candidates keep their
    index order, the equal scores come out in the order torch.topk gives them over all the scores. If a query has
    more candidates than FILTER_CAPACITY, the call runs the full top-k instead.

    Args:
        scores: The indexer's scores, float32 of shape [batch, queries, groups].
        complete_groups: The number of complete groups of each prompt, with one value per batch row.
        k: The number of groups each query selects.

    Returns:
        The k best scores of each query and their groups.
    """
    batch, length, size = scores.shape
    limits = complete_groups.reshape(batch).to(device=scores.device, dtype=torch.int64).contiguous()
    if filtered_topk_takes(scores, k):
        rows = batch * length
        values = torch.empty((batch, length, FILTER_CAPACITY), dtype=scores.dtype, device=scores.device)
        indices = torch.empty((batch, length, FILTER_CAPACITY), dtype=torch.int64, device=scores.device)
        counts = torch.empty((rows,), dtype=torch.int32, device=scores.device)
        with torch.cuda.device(scores.device):
            _filter_kernel[(rows,)](
                scores, limits, values, indices, counts, length, size, K=k, CAP=FILTER_CAPACITY,
                BLOCK=triton.next_power_of_2(size), CHUNKS=8, BITS=16, num_warps=16,
            )
        if int(counts.max()) <= FILTER_CAPACITY:
            top, slots = values.topk(k, dim=-1)
            return top, indices.gather(-1, slots)
    candidates = torch.arange(size, device=scores.device)
    return scores.masked_fill(candidates >= limits.view(batch, 1, 1), float("-inf")).topk(k, dim=-1)
