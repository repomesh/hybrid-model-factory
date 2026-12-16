"""
Triton kernels for Qwen4's indexed attention beyond its indexers' budget (see indexed_attention.py).

selected_attention, for the selected_attention_kernel setting, attends over each query's selected keys only. The
backbone instead turns the indexer's selection into a dense mask of queries by keys and runs SDPA over every key, so
its memory and its work grow with the square of the length. selected_attention gives the same softmax attention, up
to rounding, without any tensor of queries by keys. One program per query, group of query heads that share a key head,
and prompt loads those query heads, reads the query's selection in blocks of positions, gathers the keys and values
there, and keeps an online softmax in float32. Its backward recomputes the probabilities from the forward's
log-sum-exp, writes the queries' gradient per query, and adds the keys' and values' gradients into float32 buffers
with atomic additions, so these two are not bitwise reproducible from run to run, though the forward is. Inputs in
float32 or float64 take a path without tensor-core products, which serves the tests' gradient checks.

The other kernels serve the selection step of the indexer_scores_by_prompt setting. Each gives the same bits as the
PyTorch operations it replaces, and each has a check of what it takes, so that other inputs run those operations
instead:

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
from typing import Optional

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
# The name under which selected_attention is registered with transformers' attention functions
SELECTED_ATTENTION_NAME = "hmf_selected_attention"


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


    @triton.jit
    def _attention_forward_kernel(
        Q, K, V, IDX, O, LSE,
        sqb, sqh, sqm, sqd, skb, skh, skn, skd, svb, svh, svn, svd,
        sib, sim, sik, sob, soh, som, sod, slb, slh, slm,
        S, scale,
        GROUP: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
        DOT: tl.constexpr, ACC: tl.constexpr,
    ):
        """Attends one query's GROUP heads over its S selected keys, with an online softmax."""
        m = tl.program_id(0).to(tl.int64)
        kv_head = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        hs = tl.arange(0, BLOCK_H)
        dims = tl.arange(0, D)
        inside = hs < GROUP
        heads = kv_head * GROUP + hs
        q = tl.load(Q + b * sqb + heads[:, None] * sqh + m * sqm + dims[None, :] * sqd, mask=inside[:, None], other=0.0)
        if not DOT:
            q = q.to(ACC)
        largest = tl.full([BLOCK_H], float("-inf"), ACC)
        total = tl.zeros([BLOCK_H], ACC)
        acc = tl.zeros([BLOCK_H, D], ACC)
        for start in range(0, S, BLOCK_N):
            places = start + tl.arange(0, BLOCK_N)
            idx = tl.load(IDX + b * sib + m * sim + places * sik, mask=places < S, other=-1).to(tl.int64)
            valid = idx >= 0
            rows = tl.where(valid, idx, 0)
            k = tl.load(K + b * skb + kv_head * skh + rows[:, None] * skn + dims[None, :] * skd, mask=valid[:, None],
                        other=0.0)
            v = tl.load(V + b * svb + kv_head * svh + rows[:, None] * svn + dims[None, :] * svd, mask=valid[:, None],
                        other=0.0)
            if DOT:
                s = tl.dot(q, tl.trans(k))
            else:
                s = tl.sum(q[:, None, :] * k.to(ACC)[None, :, :], axis=2)
            s = tl.where(valid[None, :], s * scale, float("-inf"))
            new_largest = tl.maximum(largest, tl.max(s, 1))
            shift = tl.where(new_largest == float("-inf"), 0.0, new_largest)
            alpha = tl.exp(largest - shift)
            p = tl.exp(s - shift[:, None])
            total = total * alpha + tl.sum(p, 1)
            if DOT:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            else:
                acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v.to(ACC)[None, :, :], axis=1)
            largest = new_largest
        empty = total == 0.0
        divisor = tl.where(empty, 1.0, total)
        out = acc / divisor[:, None]
        tl.store(O + b * sob + heads[:, None] * soh + m * som + dims[None, :] * sod, out.to(O.dtype.element_ty),
                 mask=inside[:, None])
        # A query with nothing selected gets zeros, and an infinite log-sum-exp, so that its backward adds nothing
        lse = tl.where(empty, float("inf"), largest + tl.log(divisor))
        tl.store(LSE + b * slb + heads * slh + m * slm, lse, mask=inside)

    @triton.jit
    def _attention_backward_kernel(
        Q, K, V, IDX, DO, LSE, DELTA, DQ, DK, DV,
        sqb, sqh, sqm, sqd, skb, skh, skn, skd, svb, svh, svn, svd, sib, sim, sik,
        sdb, sdh, sdm, sdd, slb, slh, slm, sgb, sgh, sgm, sgd, sab, sah, san, sad,
        S, scale,
        GROUP: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
        DOT: tl.constexpr, ACC: tl.constexpr,
    ):
        """
        Writes one query's gradient for its GROUP heads, and adds the gradients of its selected keys and values. The
        strides named sd* are the output gradient's, sl* the log-sum-exp's and delta's, sg* the queries' gradient's,
        and sa* those of the keys' and values' gradients.
        """
        m = tl.program_id(0).to(tl.int64)
        kv_head = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        hs = tl.arange(0, BLOCK_H)
        dims = tl.arange(0, D)
        inside = hs < GROUP
        heads = kv_head * GROUP + hs
        q = tl.load(Q + b * sqb + heads[:, None] * sqh + m * sqm + dims[None, :] * sqd, mask=inside[:, None], other=0.0)
        do = tl.load(DO + b * sdb + heads[:, None] * sdh + m * sdm + dims[None, :] * sdd, mask=inside[:, None],
                     other=0.0)
        lse = tl.load(LSE + b * slb + heads * slh + m * slm, mask=inside, other=float("inf"))
        delta = tl.load(DELTA + b * slb + heads * slh + m * slm, mask=inside, other=0.0)
        if not DOT:
            q = q.to(ACC)
            do = do.to(ACC)
        dq = tl.zeros([BLOCK_H, D], ACC)
        for start in range(0, S, BLOCK_N):
            places = start + tl.arange(0, BLOCK_N)
            idx = tl.load(IDX + b * sib + m * sim + places * sik, mask=places < S, other=-1).to(tl.int64)
            valid = idx >= 0
            rows = tl.where(valid, idx, 0)
            k = tl.load(K + b * skb + kv_head * skh + rows[:, None] * skn + dims[None, :] * skd, mask=valid[:, None],
                        other=0.0)
            v = tl.load(V + b * svb + kv_head * svh + rows[:, None] * svn + dims[None, :] * svd, mask=valid[:, None],
                        other=0.0)
            if DOT:
                s = tl.dot(q, tl.trans(k))
            else:
                k = k.to(ACC)
                v = v.to(ACC)
                s = tl.sum(q[:, None, :] * k[None, :, :], axis=2)
            s = tl.where(valid[None, :], s * scale, float("-inf"))
            p = tl.exp(s - lse[:, None])
            if DOT:
                dv = tl.dot(tl.trans(p.to(do.dtype)), do)
                dp = tl.dot(do, tl.trans(v))
            else:
                dv = tl.sum(p[:, :, None] * do[:, None, :], axis=0)
                dp = tl.sum(do[:, None, :] * v[None, :, :], axis=2)
            ds = p * (dp - delta[:, None])
            if DOT:
                dq += tl.dot(ds.to(k.dtype), k)
                dk = tl.dot(tl.trans(ds.to(q.dtype)), q)
            else:
                dq += tl.sum(ds[:, :, None] * k[None, :, :], axis=1)
                dk = tl.sum(ds[:, :, None] * q[:, None, :], axis=0)
            at = b * sab + kv_head * sah + rows[:, None] * san + dims[None, :] * sad
            tl.atomic_add(DK + at, dk * scale, mask=valid[:, None])
            tl.atomic_add(DV + at, dv, mask=valid[:, None])
        tl.store(DQ + b * sgb + heads[:, None] * sgh + m * sgm + dims[None, :] * sgd, dq * scale, mask=inside[:, None])


def _attention_settings(dtype: torch.dtype, group: int):
    """
    Whether selected_attention's products use tensor cores, which they do for 16-bit inputs, its block of query
    heads, and the dtype of its accumulators.
    """
    dot = dtype in (torch.bfloat16, torch.float16)
    block_h = max(16, triton.next_power_of_2(group)) if dot else triton.next_power_of_2(group)
    return dot, block_h, (tl.float64 if dtype == torch.float64 else tl.float32)


def _accumulator_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _checked_selection(query, key, value, indices):
    """The selection as [batch, queries, selected], after a check of every input's shape, dtype, and device."""
    if triton is None or not query.is_cuda:
        raise RuntimeError("selected_attention needs Triton and a CUDA GPU.")
    if query.dim() != 4 or key.dim() != 4 or key.shape != value.shape:
        raise ValueError("selected_attention takes a query of [B, Hq, L, D] and a key and value of [B, Hkv, Lk, D].")
    batch, heads, length, dim = query.shape
    if key.shape[0] != batch or key.shape[-1] != dim or heads % key.shape[1]:
        raise ValueError(f"selected_attention: the shapes {tuple(query.shape)} and {tuple(key.shape)} do not match.")
    if dim & (dim - 1) or dim > 256:
        raise ValueError(f"selected_attention takes a head size that is a power of 2, at most 256, not {dim}.")
    if not (query.dtype == key.dtype == value.dtype):
        raise ValueError("selected_attention takes a query, key, and value of one dtype.")
    if query.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        raise ValueError(f"selected_attention does not take {query.dtype}.")
    if indices.dim() == 4 and indices.shape[1] == 1:
        indices = indices[:, 0]
    if indices.dim() != 3 or tuple(indices.shape[:2]) != (batch, length):
        raise ValueError(f"selected_attention takes indices of [B, L, selected], not {tuple(indices.shape)}.")
    if indices.dtype not in (torch.int32, torch.int64) or indices.device != query.device:
        raise ValueError("selected_attention takes int32 or int64 indices on the query's device.")
    return indices


def _attention_forward(query, key, value, indices, scale):
    """selected_attention's output [B, Hq, L, D] and log-sum-exp [B, Hq, L]."""
    batch, heads, length, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    dot, block_h, acc = _attention_settings(query.dtype, group)
    out = torch.empty((batch, heads, length, dim), dtype=query.dtype, device=query.device)
    lse = torch.empty((batch, heads, length), dtype=_accumulator_dtype(query.dtype), device=query.device)
    if length == 0:
        return out, lse
    _attention_forward_kernel[(length, kv_heads, batch)](
        query, key, value, indices, out, lse, *query.stride(), *key.stride(), *value.stride(), *indices.stride(),
        *out.stride(), *lse.stride(), indices.shape[-1], float(scale),
        GROUP=group, BLOCK_H=block_h, BLOCK_N=64 if dot else 16, D=dim, DOT=dot, ACC=acc, num_warps=4,
        num_stages=2 if dot else 3,
    )
    return out, lse


def _attention_backward(query, key, value, indices, out, lse, grad_out, scale):
    """The gradients of selected_attention's query, key, and value, in their dtype."""
    batch, heads, length, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    dot, block_h, acc = _attention_settings(query.dtype, group)
    acc_dtype = _accumulator_dtype(query.dtype)
    grad_out = grad_out.to(query.dtype)
    delta = (grad_out.to(acc_dtype) * out.to(acc_dtype)).sum(-1).contiguous()
    dq = torch.empty(query.shape, dtype=acc_dtype, device=query.device)
    dk = torch.zeros(key.shape, dtype=acc_dtype, device=query.device)
    dv = torch.zeros(value.shape, dtype=acc_dtype, device=query.device)
    if length:
        _attention_backward_kernel[(length, kv_heads, batch)](
            query, key, value, indices, grad_out, lse, delta, dq, dk, dv,
            *query.stride(), *key.stride(), *value.stride(), *indices.stride(), *grad_out.stride(), *lse.stride(),
            *dq.stride(), *dk.stride(), indices.shape[-1], float(scale),
            GROUP=group, BLOCK_H=block_h, BLOCK_N=64 if dot else 16, D=dim, DOT=dot, ACC=acc, num_warps=4,
        )
    return dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype)


class _SelectedAttention(torch.autograd.Function):
    """selected_attention with its gradients."""

    @staticmethod
    def forward(ctx, query, key, value, indices, scale):
        out, lse = _attention_forward(query, key, value, indices, scale)
        ctx.save_for_backward(query, key, value, indices, out, lse)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        query, key, value, indices, out, lse = ctx.saved_tensors
        dq, dk, dv = _attention_backward(query, key, value, indices, out, lse, grad_out, ctx.scale)
        return dq, dk, dv, None, None


def selected_attention(query, key, value, indices, scale: Optional[float] = None) -> torch.Tensor:
    """
    Returns the softmax attention of each query over its selected keys only (see the module's docstring), with its
    gradients.

    Args:
        query: The queries, of shape [batch, heads, queries, head_dim], with any strides.
        key: The keys, of shape [batch, kv_heads, keys, head_dim], where heads is a multiple of kv_heads, as in
            grouped-query attention.
        value: The values, of the keys' shape.
        indices: The positions of the keys each query attends to, of shape [batch, queries, selected] or
            [batch, 1, queries, selected], the same for every head. A query's positions must be distinct, and may
            come in any order, with -1 for unused places.
        scale: The scale of the scores. Defaults to 1 / sqrt(head_dim).

    Returns:
        The attention, of shape [batch, heads, queries, head_dim] in the query's dtype, and zeros for a query with
        nothing selected.
    """
    indices = _checked_selection(query, key, value, indices)
    scale = query.shape[-1] ** -0.5 if scale is None else float(scale)
    if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad):
        return _SelectedAttention.apply(query, key, value, indices, scale)
    return _attention_forward(query, key, value, indices, scale)[0]


def selected_attention_function(module, query, key, value, attention_mask, dropout: float = 0.0, scaling=None,
                                indices=None, **kwargs):
    """
    selected_attention as a transformers attention function, which reads the indexer's selection (indices) instead
    of a mask, and returns the attention as [batch, queries, heads, head_dim], with no attention weights.
    """
    if indices is None:
        raise ValueError("Selected attention needs the indexer's selection (indices).")
    if dropout and getattr(module, "training", False):
        raise ValueError("Selected attention has no dropout.")
    out = selected_attention(query, key, value, indices, scaling)
    return out.transpose(1, 2).contiguous(), None


def register_selected_attention() -> str:
    """Registers selected_attention_function with transformers' attention functions, and returns its name."""
    from transformers import AttentionInterface

    AttentionInterface.register(SELECTED_ATTENTION_NAME, selected_attention_function)
    return SELECTED_ATTENTION_NAME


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
