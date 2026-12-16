"""
A fused mixture-of-experts forward that reads NF4 experts directly, for small calls such as one decision at a time
(the experts_nf4_fused setting, see quantized.py).

The plain path of NF4 experts expands every expert of a layer to 16 bits on each call, although a call of a few
hundred tokens uses only a few of them. These Triton kernels instead read the packed 4-bit weights of the experts the
call uses, and expand them in registers as they multiply:

    1. Routing: one kernel counts the token-expert pairs of each expert and their prefix sums, and a second one gives
       each pair its row (an atomic counter per expert, since the order of the rows within an expert changes no
       result). Nothing is read back from the GPU, so the call records in a CUDA graph.
    2. gate_up: one program per (tile of rows, block of columns), which finds its tile's expert by a binary search.
       For each group of input channels, it expands the group's NF4 codes, multiplies them with the rows in float32,
       and applies the group's scale to the partial product. It ends with bf16(bf16(silu(bf16 g)) * bf16 u), as
       PyTorch's bfloat16 operations do.
    3. down: the same, then bf16(bf16(h W_d^T) * the pair's routing weight), written to the pair's own row.
    4. A last kernel sums each token's k rows in float32.

The results are not bitwise those of the plain path, since the sums run in another order and the expanded weights are
not rounded to 16 bits before the multiply. They agree within bfloat16 rounding. The group scales may be stored in 8
bits (experts_int4_s8), and the kernels then decode each as bf16(offset + code * step), the plain path's formula.

The kernels expect what Qwen3.5's, Qwen3.6's and Qwen4's experts compute: gate before up in gate_up_proj, a SiLU
activation, and bfloat16 inputs. Their tiles need the hidden size to be a multiple of 512 and of block_n_down, the
experts' intermediate size a multiple of block_n, and at most 8,192 token-expert pairs per call (see check_shapes).
"""

from typing import Optional

import torch
import triton
import triton.language as tl


NF4_LEVELS = [-1.0, -0.6961928, -0.5250730, -0.3949175, -0.2844414, -0.1847734, -0.0910500, 0.0,
              0.0795803, 0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.5626170, 0.7229568, 1.0]
MAX_PAIRS = 8192
SUM_BLOCK = 512
_LEVELS = {}


def _levels(device) -> torch.Tensor:
    """NF4's levels in bfloat16 on device, made once (before any CUDA graph records, on a warm-up call)."""
    if device not in _LEVELS:
        _LEVELS[device] = torch.tensor(NF4_LEVELS, dtype=torch.bfloat16, device=device)
    return _LEVELS[device]


@triton.jit
def _group_codes(weights, rows, group, row_stride: tl.constexpr, levels, G: tl.constexpr):
    """The NF4 values of one group of input channels of these rows, as the even and the odd channels."""
    pair = tl.arange(0, G // 2)
    packed = tl.load(weights + rows[:, None] * row_stride + (group * (G // 2) + pair)[None, :])
    low = tl.load(levels + (packed & 15).to(tl.int32))
    high = tl.load(levels + (packed >> 4).to(tl.int32))
    return low, high


@triton.jit
def _count_pairs(experts, counts, starts, cursor, tile_ends, pairs, num_experts, BLOCK: tl.constexpr,
                 BINS: tl.constexpr, BM: tl.constexpr):
    """Each expert's number of pairs, its first row, and the running total of row tiles up to it."""
    i = tl.arange(0, BLOCK)
    expert = tl.load(experts + i, mask=i < pairs, other=BINS - 1).to(tl.int32)
    b = tl.arange(0, BINS)
    histogram = tl.where(b < num_experts, tl.histogram(expert, BINS), 0)
    first = tl.cumsum(histogram, 0) - histogram
    tl.store(counts + b, histogram, mask=b < num_experts)
    tl.store(starts + b, first, mask=b < num_experts)
    tl.store(cursor + b, first, mask=b < num_experts)
    tl.store(tile_ends + b, tl.cumsum((histogram + BM - 1) // BM, 0), mask=b < num_experts)


@triton.jit
def _place_pairs(experts, slot, token, cursor, pairs, K: tl.constexpr, BLOCK: tl.constexpr):
    """Each pair's row: its expert's next free row, which keeps the pair's index and its token."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < pairs
    expert = tl.load(experts + i, mask=valid, other=0)
    row = tl.atomic_add(cursor + expert, 1, mask=valid)
    tl.store(slot + row, i, mask=valid)
    tl.store(token + row, i // K, mask=valid)


@triton.jit
def _tile_expert(tile_ends, counts, tile, num_experts, BM: tl.constexpr, LOG: tl.constexpr):
    """The expert of a row tile (the smallest e with tile_ends[e] > tile), or -1, and the tile's first row in it."""
    low = tile * 0
    high = low + num_experts
    for _ in tl.static_range(LOG):
        active = low < high
        middle = (low + high) // 2
        below = tl.load(tile_ends + middle, mask=active & (middle < num_experts), other=0) <= tile
        new_low = tl.where(active & below, middle + 1, low)
        high = tl.where(active & (below == 0), middle, high)
        low = new_low
    found = low < num_experts
    expert = tl.where(found, low, 0)
    first_tile = tl.load(tile_ends + expert) - (tl.load(counts + expert) + BM - 1) // BM
    return tl.where(found, expert, -1), (tile - first_tile) * BM


@triton.jit
def _scale(pointer, offset, step, A8: tl.constexpr):
    """A group's scale, as stored in bfloat16, or decoded from its 8-bit code as bf16(offset + code * step)."""
    if A8:
        return (offset + tl.load(pointer).to(tl.float32) * step).to(tl.bfloat16).to(tl.float32)
    else:
        return tl.load(pointer).to(tl.float32)


@triton.jit
def _gate_up(x, token, starts, counts, tile_ends, num_experts, weights, scales, scales2, levels, out,
             HID: tl.constexpr, I: tl.constexpr, G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
             LOG: tl.constexpr, A8: tl.constexpr):
    """silu(gate) * up of one tile of rows and one block of columns (see the module's docstring)."""
    tile = tl.program_id(0)
    block = tl.program_id(1)
    expert, first_row = _tile_expert(tile_ends, counts, tile, num_experts, BM, LOG)
    if expert < 0:
        return
    count = tl.load(counts + expert)
    start = tl.load(starts + expert)
    n = block * BN + tl.arange(0, BN)
    NG: tl.constexpr = HID // G
    expert_weights = weights + expert.to(tl.int64) * (2 * I) * (HID // 2)
    expert_scales = scales + expert.to(tl.int64) * (2 * I) * NG
    if A8:
        rows2 = scales2 + expert.to(tl.int64) * (2 * I) * 2
        gate_offset = tl.load(rows2 + n * 2)
        gate_step = tl.load(rows2 + n * 2 + 1)
        up_offset = tl.load(rows2 + (n + I) * 2)
        up_step = tl.load(rows2 + (n + I) * 2 + 1)
    else:
        gate_offset = 0.0
        gate_step = 0.0
        up_offset = 0.0
        up_step = 0.0
    pair = tl.arange(0, G // 2)
    r = first_row + tl.arange(0, BM)
    in_tile = r < count
    t = tl.load(token + start + r, mask=in_tile, other=0).to(tl.int64)
    gate = tl.zeros((BM, BN), dtype=tl.float32)
    up = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, NG):
        x_even = tl.load(x + t[:, None] * HID + (g * G + 2 * pair)[None, :], mask=in_tile[:, None], other=0.0)
        x_odd = tl.load(x + t[:, None] * HID + (g * G + 2 * pair + 1)[None, :], mask=in_tile[:, None], other=0.0)
        low, high = _group_codes(expert_weights, n, g, HID // 2, levels, G)
        gate += tl.dot(x_odd, tl.trans(high), tl.dot(x_even, tl.trans(low))) * _scale(
            expert_scales + n * NG + g, gate_offset, gate_step, A8)[None, :]
        low, high = _group_codes(expert_weights, n + I, g, HID // 2, levels, G)
        up += tl.dot(x_odd, tl.trans(high), tl.dot(x_even, tl.trans(low))) * _scale(
            expert_scales + (n + I) * NG + g, up_offset, up_step, A8)[None, :]
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    activation = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    tl.store(out + (start + r).to(tl.int64)[:, None] * I + n[None, :], (activation * up).to(tl.bfloat16),
             mask=in_tile[:, None])


@triton.jit
def _down(h, slot, routing_weights, starts, counts, tile_ends, num_experts, weights, scales, scales2, levels, out,
          HID: tl.constexpr, I: tl.constexpr, G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
          LOG: tl.constexpr, A8: tl.constexpr):
    """The down projection of one tile of rows and one block of columns, times each pair's routing weight."""
    tile = tl.program_id(0)
    block = tl.program_id(1)
    expert, first_row = _tile_expert(tile_ends, counts, tile, num_experts, BM, LOG)
    if expert < 0:
        return
    count = tl.load(counts + expert)
    start = tl.load(starts + expert)
    n = block * BN + tl.arange(0, BN)
    NG: tl.constexpr = I // G
    expert_weights = weights + expert.to(tl.int64) * HID * (I // 2)
    expert_scales = scales + expert.to(tl.int64) * HID * NG
    if A8:
        rows2 = scales2 + expert.to(tl.int64) * HID * 2
        offset = tl.load(rows2 + n * 2)
        step = tl.load(rows2 + n * 2 + 1)
    else:
        offset = 0.0
        step = 0.0
    pair = tl.arange(0, G // 2)
    r = first_row + tl.arange(0, BM)
    in_tile = r < count
    row = (start + r).to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, NG):
        h_even = tl.load(h + row[:, None] * I + (g * G + 2 * pair)[None, :], mask=in_tile[:, None], other=0.0)
        h_odd = tl.load(h + row[:, None] * I + (g * G + 2 * pair + 1)[None, :], mask=in_tile[:, None], other=0.0)
        low, high = _group_codes(expert_weights, n, g, I // 2, levels, G)
        acc += tl.dot(h_odd, tl.trans(high), tl.dot(h_even, tl.trans(low))) * _scale(
            expert_scales + n * NG + g, offset, step, A8)[None, :]
    pair_index = tl.load(slot + start + r, mask=in_tile, other=0).to(tl.int64)
    weight = tl.load(routing_weights + pair_index, mask=in_tile, other=0.0).to(tl.float32)
    tl.store(out + pair_index[:, None] * HID + n[None, :],
             (acc.to(tl.bfloat16).to(tl.float32) * weight[:, None]).to(tl.bfloat16), mask=in_tile[:, None])


@triton.jit
def _sum_pairs(y, out, HID: tl.constexpr, K: tl.constexpr, BH: tl.constexpr):
    """Each token's output: the sum of its k pairs' rows, in float32."""
    t = tl.program_id(0)
    c = tl.program_id(1) * BH + tl.arange(0, BH)
    acc = tl.zeros((BH,), dtype=tl.float32)
    for j in tl.static_range(K):
        acc += tl.load(y + (t * K + j).to(tl.int64) * HID + c).to(tl.float32)
    tl.store(out + t.to(tl.int64) * HID + c, acc.to(tl.bfloat16))


def route(top_k_index: torch.Tensor, num_experts: int, block_m: int):
    """
    The rows of a call's token-expert pairs, grouped by expert (see the module's docstring).

    Returns:
        Each row's pair index and token, each expert's first row and count, the running total of row tiles, and the
        number of row tiles to launch, an upper bound that needs no reading back.
    """
    tokens, k = top_k_index.shape
    pairs = tokens * k
    block = max(16, triton.next_power_of_2(pairs))
    bins = max(256, triton.next_power_of_2(num_experts + 1))  # one more bin than experts, for the masked lanes
    int32 = dict(dtype=torch.int32, device=top_k_index.device)
    slot, token = torch.empty(pairs, **int32), torch.empty(pairs, **int32)
    counts, starts, cursor, tile_ends = (torch.empty(num_experts, **int32) for _ in range(4))
    experts = top_k_index.reshape(-1)
    _count_pairs[(1,)](experts, counts, starts, cursor, tile_ends, pairs, num_experts, block, bins, block_m,
                       num_warps=8)
    _place_pairs[(triton.cdiv(pairs, 512),)](experts, slot, token, cursor, pairs, k, 512, num_warps=4)
    return slot, token, starts, counts, tile_ends, num_experts + pairs // block_m + 1


def check_shapes(hidden: int, intermediate: int, group: int, block_n: int = 64, block_n_down: int = 128) -> None:
    """Raises if the kernels' tiles do not fit experts of these sizes."""
    problems = []
    if hidden % SUM_BLOCK or hidden % block_n_down:
        problems.append(f"the hidden size ({hidden}) must be a multiple of {SUM_BLOCK} and of {block_n_down}")
    if intermediate % block_n:
        problems.append(f"the experts' intermediate size ({intermediate}) must be a multiple of {block_n}")
    if hidden % group or intermediate % group or group % 2:
        problems.append(f"the group size ({group}) must be even and divide both sizes")
    if problems:
        raise ValueError("experts_nf4_fused: " + "; ".join(problems) + ".")


def nf4_moe_fused(
    x: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down: torch.Tensor,
    down_scales: torch.Tensor,
    gate_up_scales2: Optional[torch.Tensor] = None,
    down_scales2: Optional[torch.Tensor] = None,
    block_m: int = 32,
    block_n: int = 64,
    block_n_down: int = 128,
    num_warps: int = 8,
    num_stages: int = 3,
    num_warps_down: int = 8,
    num_stages_down: int = 3,
) -> torch.Tensor:
    """
    The experts' output for a call, from their packed NF4 weights (see the module's docstring).

    Args:
        x: The tokens' hidden states, of shape [T, H], in bfloat16.
        top_k_index: Each token's experts, of shape [T, k].
        top_k_weights: Their routing weights, of shape [T, k].
        gate_up: The packed codes of the experts' gate and up weights, uint8 of shape [E, 2 I, H / 2].
        gate_up_scales: Their group scales, of shape [E, 2 I, H / G], in bfloat16, or their 8-bit codes.
        down: The packed codes of the down weights, uint8 of shape [E, H, I / 2].
        down_scales: Their group scales, of shape [E, H, I / G], in bfloat16, or their 8-bit codes.
        gate_up_scales2: With 8-bit codes, each row's offset and step, of shape [E, 2 I, 2]. Defaults to None.
        down_scales2: With 8-bit codes, each row's offset and step, of shape [E, H, 2]. Defaults to None.
        block_m, block_n, block_n_down, num_warps, num_stages, num_warps_down, num_stages_down: The kernels'
            tiles and launch settings.

    Returns:
        The output, of shape [T, H], in x's dtype.
    """
    a8 = gate_up_scales2 is not None
    tokens, hidden = x.shape
    num_experts, intermediate2, _ = gate_up.shape
    intermediate = intermediate2 // 2
    group = hidden // gate_up_scales.shape[2]
    k = top_k_index.shape[1]
    slot, token, starts, counts, tile_ends, num_tiles = route(top_k_index, num_experts, block_m)
    log = max(1, (num_experts - 1).bit_length() + 1)
    h = torch.empty(tokens * k, intermediate, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(tokens * k, hidden, dtype=torch.bfloat16, device=x.device)
    levels = _levels(x.device)
    _gate_up[(num_tiles, intermediate // block_n)](
        x.contiguous(), token, starts, counts, tile_ends, num_experts, gate_up, gate_up_scales,
        gate_up_scales2 if a8 else gate_up_scales, levels, h, hidden, intermediate, group, block_m, block_n, log, a8,
        num_warps=num_warps, num_stages=num_stages,
    )
    _down[(num_tiles, hidden // block_n_down)](
        h, slot, top_k_weights.reshape(-1).contiguous(), starts, counts, tile_ends, num_experts, down, down_scales,
        down_scales2 if a8 else down_scales, levels, y, hidden, intermediate, group, block_m, block_n_down, log, a8,
        num_warps=num_warps_down, num_stages=num_stages_down,
    )
    out = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=x.device)
    _sum_pairs[(tokens, hidden // SUM_BLOCK)](y, out, hidden, k, SUM_BLOCK, num_warps=4)
    return out.to(x.dtype)
