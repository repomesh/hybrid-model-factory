"""
Triton kernels that expand quantized weights in one pass, for the settings of quantized.py:

    - expand_int8, for the int8 weights of linear layers (linear_q35), on every GPU call;
    - expand_nf4, for the NF4 weights of experts (experts_int4), when a call expands every expert, with
      experts_nf4_expand_kernel;
    - nf4_to_fp8, for the NF4 weights of dense projections (linear_int4) multiplied in FP8 (linear_int4_fp8), which
      it expands to float8 e4m3 codes, on every call.

In PyTorch, an expansion takes several kernels, each of which reads and writes the whole weight. Each kernel here
reads the codes and scales once and writes the expanded weight once.

One more kernel, rotate_to_fp8, converts the rotated inputs of FP8 projections (linear_rot with linear_rot_kernel) to
FP8 per token in one pass. Its block products (tl.dot) add in another order than PyTorch's matrix product, so it
agrees with the PyTorch rotation within rounding, not bit for bit.

All give the same bits as PyTorch's expansion, so the layers' outputs do too:

    - int8: the codes convert exactly to float32, and the kernel multiplies them by the scales in float32 and rounds
      each product once to bfloat16. PyTorch rounds each product once too, since it multiplies two bfloat16 tensors
      in float32, and with float32 scales, it rounds their float32 product to bfloat16. With scales in another dtype,
      such as float16, PyTorch would round twice, so the kernel refuses them.
    - NF4: each weight is bf16(level * scale), the product of two bfloat16 numbers, which is exact in float32 and
      rounded once, as PyTorch's bfloat16 multiply rounds it. The 8-bit scales of experts_int4_s8 are decoded by
      PyTorch first, as without the kernel.
    - NF4 to FP8: each weight is e4m3(clamp(bf16(level * scale) * inverse row scale, -448, 448)), with float32
      levels, rounded to the nearest code with ties to even. Triton folds a round trip such as
      x.to(bfloat16).to(float32) into x, so the bfloat16 rounding is written with integer operations (round_bf16).
      With 8-bit scales (linear_int4_s8), each group's scale is the fused multiply-add code * step + offset in
      float32, decoded in the kernel.

The module imports without Triton, so that quantized.py can ask what the kernels take (nf4_takes) on any machine.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None


INT8_BLOCK = 2048
INT8_SCALE_DTYPES = (torch.bfloat16, torch.float32)
NF4_ELEMENTS_PER_PROGRAM = 4096  # weights per program, so a program expands 4096 / I rows of I weights
FP8_BYTES_PER_PROGRAM = 4096  # bytes of codes per program of nf4_to_fp8's kernel along rows
FP8_TILE_ROWS, FP8_TILE_BYTES = 32, 128  # the tiles of nf4_to_fp8's kernel over rows and columns
ROTATION_TILE_MAX_ROWS = 2048  # inputs of at most this many rows rotate in tiles, and larger ones by blocks of rows
ROTATION_ROWS = 64  # rows per program of rotate_to_fp8's kernels


if triton is not None:

    @triton.jit
    def round_bf16(x):
        """Rounds float32 x to the nearest bfloat16, ties to even, and returns it as float32."""
        bits = x.to(tl.uint32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _expand_int8(codes, scales, out, columns, BLOCK: tl.constexpr):
        """Expands one block of columns of one row to bf16(code * the row's scale), from a float32 product."""
        row = tl.program_id(0)
        column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        inside = column < columns
        scale = tl.load(scales + row).to(tl.float32)
        offsets = row.to(tl.int64) * columns + column
        code = tl.load(codes + offsets, mask=inside, other=0).to(tl.float32)
        tl.store(out + offsets, (code * scale).to(tl.bfloat16), mask=inside)

    @triton.jit
    def _expand_nf4(packed, scales, levels, out, rows_total, I: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr):
        """Expands BLOCK rows of I weights each to bf16(level * scale), two weights from each byte of codes."""
        rows = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        keep = rows < rows_total
        half = tl.arange(0, I // 2)
        codes = tl.load(packed + rows[:, None] * (I // 2) + half[None, :], mask=keep[:, None], other=0)
        low = tl.load(levels + (codes & 15).to(tl.int32)).to(tl.float32)
        high = tl.load(levels + (codes >> 4).to(tl.int32)).to(tl.float32)
        scale = tl.load(scales + rows[:, None] * (I // G) + ((2 * half) // G)[None, :], mask=keep[:, None], other=0.0)
        scale = scale.to(tl.float32)
        weights = tl.interleave((low * scale).to(tl.bfloat16), (high * scale).to(tl.bfloat16))
        tl.store(out + rows[:, None] * I + tl.arange(0, I)[None, :], weights, mask=keep[:, None])

    @triton.jit
    def _fp8_codes(levels, codes, scale, inverse):
        """The e4m3 values of the low and high codes of each byte, as float32 clamped to e4m3's range."""
        low = round_bf16(tl.load(levels + (codes & 15).to(tl.int32)) * scale)
        high = round_bf16(tl.load(levels + (codes >> 4).to(tl.int32)) * scale)
        low = tl.minimum(tl.maximum(low * inverse, -448.0), 448.0)
        high = tl.minimum(tl.maximum(high * inverse, -448.0), 448.0)
        return low, high

    @triton.jit
    def _nf4_to_fp8_rows(packed, scales, offset_and_step, levels, inverse_row_scales, out, n_bytes,
                         ROW_BYTES: tl.constexpr, GROUP_BYTES: tl.constexpr, EIGHT_BIT: tl.constexpr,
                         BLOCK: tl.constexpr):
        """Expands BLOCK consecutive bytes of codes, of any rows, to two e4m3 codes each."""
        at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        keep = at < n_bytes
        codes = tl.load(packed + at, mask=keep, other=0)
        row = at // ROW_BYTES
        scale = tl.load(scales + at // GROUP_BYTES, mask=keep, other=0).to(tl.float32)
        if EIGHT_BIT:
            offset = tl.load(offset_and_step + 2 * row, mask=keep, other=0.0)
            step = tl.load(offset_and_step + 2 * row + 1, mask=keep, other=0.0)
            scale = tl.fma(scale, step, offset)
        inverse = tl.load(inverse_row_scales + row, mask=keep, other=1.0)
        low, high = _fp8_codes(levels, codes, scale, inverse)
        values = tl.reshape(tl.join(low, high), (2 * BLOCK,)).to(tl.float8e4nv, fp_downcast_rounding="rtne")
        written = 2 * tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, 2 * BLOCK)
        tl.store(out + written, values, mask=written < 2 * n_bytes)

    @triton.jit
    def _nf4_to_fp8_tiles(packed, scales, offset_and_step, levels, inverse_row_scales, out, rows_total,
                          ROW_BYTES: tl.constexpr, GROUP_BYTES: tl.constexpr, EIGHT_BIT: tl.constexpr,
                          R: tl.constexpr, CB: tl.constexpr):
        """
        Expands a tile of R rows by CB bytes of codes, loading each row's scales once for the tile rather than once
        per byte, with the same values as _nf4_to_fp8_rows.
        """
        rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
        keep = rows < rows_total
        groups: tl.constexpr = ROW_BYTES // GROUP_BYTES
        columns = tl.program_id(1) * CB + tl.arange(0, CB)
        codes = tl.load(packed + rows[:, None] * ROW_BYTES + columns[None, :], mask=keep[:, None], other=0)
        group = tl.program_id(1) * (CB // GROUP_BYTES) + tl.arange(0, CB // GROUP_BYTES)
        scale = tl.load(scales + rows[:, None] * groups + group[None, :], mask=keep[:, None], other=0).to(tl.float32)
        if EIGHT_BIT:
            offset = tl.load(offset_and_step + 2 * rows, mask=keep, other=0.0)
            step = tl.load(offset_and_step + 2 * rows + 1, mask=keep, other=0.0)
            scale = tl.fma(scale, step[:, None], offset[:, None])
        scale = tl.reshape(tl.broadcast_to(scale[:, :, None], (R, CB // GROUP_BYTES, GROUP_BYTES)), (R, CB))
        inverse = tl.load(inverse_row_scales + rows, mask=keep, other=1.0)[:, None]
        low, high = _fp8_codes(levels, codes, scale, inverse)
        values = tl.reshape(tl.join(low, high), (R, 2 * CB)).to(tl.float8e4nv, fp_downcast_rounding="rtne")
        written = tl.program_id(1) * 2 * CB + tl.arange(0, 2 * CB)
        tl.store(out + rows[:, None] * (2 * ROW_BYTES) + written[None, :], values, mask=keep[:, None])

    @triton.jit
    def _rotate_rows(X, D, H, Q, S, M, I, sx, sq, B: tl.constexpr, BM: tl.constexpr):
        """
        Rotates and converts BM whole rows in two passes over them: each row's largest magnitude, then its codes.
        """
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        keep = rows < M
        block = tl.arange(0, B)
        h = tl.load(H + block[:, None] * B + block[None, :])
        largest = tl.zeros([BM], dtype=tl.float32)
        for j in range(0, I, B):
            x = tl.load(X + rows[:, None] * sx + j + block[None, :], mask=keep[:, None], other=0.0)
            d = tl.load(D + j + block)
            y = tl.dot(x * d[None, :], h).to(tl.bfloat16).to(tl.float32)
            largest = tl.maximum(largest, tl.max(tl.abs(y), 1))
        scale = tl.maximum(largest / 448.0, 1e-12)
        tl.store(S + rows, scale, mask=keep)
        for j in range(0, I, B):
            x = tl.load(X + rows[:, None] * sx + j + block[None, :], mask=keep[:, None], other=0.0)
            d = tl.load(D + j + block)
            y = tl.dot(x * d[None, :], h).to(tl.bfloat16).to(tl.float32)
            tl.store(Q + rows[:, None] * sq + j + block[None, :], (y / scale[:, None]).to(tl.float8e4nv),
                     mask=keep[:, None])

    @triton.jit
    def _rotate_tiles(X, D, H, Y, P, M, I, nb, sx, B: tl.constexpr, BM: tl.constexpr):
        """Rotates a tile of BM rows by one block of B inputs into Y, and writes the tile's largest magnitudes to P."""
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        keep = rows < M
        block = tl.arange(0, B)
        j = tl.program_id(1) * B
        h = tl.load(H + block[:, None] * B + block[None, :])
        x = tl.load(X + rows[:, None] * sx + j + block[None, :], mask=keep[:, None], other=0.0)
        d = tl.load(D + j + block)
        y = tl.dot(x * d[None, :], h).to(tl.bfloat16)
        tl.store(Y + rows[:, None] * I + j + block[None, :], y, mask=keep[:, None])
        tl.store(P + rows * nb + tl.program_id(1), tl.max(tl.abs(y.to(tl.float32)), 1), mask=keep)

    @triton.jit
    def _convert_tiles(Y, P, Q, S, M, I, nb, sq, B: tl.constexpr, BM: tl.constexpr, NBP: tl.constexpr):
        """Converts a tile of rotated inputs to FP8 with its rows' scales, from all the rows' tiles' magnitudes."""
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        keep = rows < M
        block = tl.arange(0, B)
        j = tl.program_id(1) * B
        tiles = tl.arange(0, NBP)
        largest = tl.load(P + rows[:, None] * nb + tiles[None, :], mask=keep[:, None] & (tiles[None, :] < nb),
                          other=0.0)
        scale = tl.maximum(tl.max(largest, 1) / 448.0, 1e-12)
        if tl.program_id(1) == 0:
            tl.store(S + rows, scale, mask=keep)
        y = tl.load(Y + rows[:, None] * I + j + block[None, :], mask=keep[:, None], other=0.0).to(tl.float32)
        tl.store(Q + rows[:, None] * sq + j + block[None, :], (y / scale[:, None]).to(tl.float8e4nv),
                 mask=keep[:, None])


def expand_int8(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """
    An int8 weight expanded to bfloat16, bitwise as bf16(codes.to(scales.dtype) * scales[:, None]) (see the module's
    docstring).

    Args:
        codes: The weight's codes, int8 of shape [O, I], on a GPU.
        scales: Each row's scale, of shape [O], in bfloat16 or float32.

    Returns:
        The weight, of shape [O, I], in bfloat16.
    """
    if codes.dtype != torch.int8 or codes.dim() != 2 or scales.shape != codes.shape[:1]:
        raise ValueError(f"expand_int8 needs int8 codes [O, I] and scales [O], got {codes.dtype} {tuple(codes.shape)} "
                         f"and {tuple(scales.shape)}.")
    if scales.dtype not in INT8_SCALE_DTYPES:
        raise ValueError(f"expand_int8 needs scales in bfloat16 or float32, got {scales.dtype}.")
    rows, columns = codes.shape
    out = torch.empty(rows, columns, dtype=torch.bfloat16, device=codes.device)
    if out.numel():
        _expand_int8[(rows, triton.cdiv(columns, INT8_BLOCK))](
            codes.contiguous(), scales.contiguous(), out, columns, INT8_BLOCK, num_warps=4)
    return out


def nf4_takes(packed: torch.Tensor, scales: torch.Tensor) -> bool:
    """
    Whether expand_nf4 takes these codes and scales, which must be on a GPU with Triton, with bfloat16 scales, a
    power-of-2 input width, and an even group size.
    """
    inputs = packed.shape[-1] * 2
    return (triton is not None and packed.is_cuda and packed.dtype == torch.uint8 and scales.dtype == torch.bfloat16
            and inputs & (inputs - 1) == 0 and inputs % scales.shape[-1] == 0 and (inputs // scales.shape[-1]) % 2 == 0)


def expand_nf4(packed: torch.Tensor, scales: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """
    NF4 weights expanded to bfloat16, bitwise as quantized.dequantize_nf4 (see the module's docstring).

    Args:
        packed: The codes, uint8 of shape [E, O, I / 2], two per byte, on a GPU.
        scales: The scale of each group of input channels, of shape [E, O, I / G], in bfloat16.
        levels: NF4's 16 levels.

    Returns:
        The weights, of shape [E, O, I], in bfloat16.
    """
    if not nf4_takes(packed, scales):
        raise ValueError(
            "expand_nf4 takes uint8 codes and bf16 scales on a GPU, with a power-of-2 input width and an even group."
        )
    experts, outputs, half = packed.shape
    inputs = half * 2
    out = torch.empty((experts, outputs, inputs), dtype=torch.bfloat16, device=packed.device)
    rows = experts * outputs
    block = max(1, NF4_ELEMENTS_PER_PROGRAM // inputs)
    _expand_nf4[(triton.cdiv(rows, block),)](
        packed.contiguous(), scales.contiguous(), levels.to(torch.bfloat16).contiguous(), out, rows,
        I=inputs, G=inputs // scales.shape[-1], BLOCK=block,
    )
    return out


def nf4_to_fp8(packed: torch.Tensor, scales: torch.Tensor, levels: torch.Tensor, inverse_row_scales: torch.Tensor,
               offset_and_step: torch.Tensor = None) -> torch.Tensor:
    """
    An NF4 projection's weight expanded to float8 e4m3 codes, for torch._scaled_mm with its row scales (see the
    module's docstring). Rows whose bytes split into whole tiles of FP8_TILE_BYTES, each holding whole groups, run in
    tiles, and others row by row, with the same bits.

    Args:
        packed: The codes, uint8 of shape [O, I / 2], two per byte, on a GPU.
        scales: The scale of each group of input channels, of shape [O, I / G], or with offset_and_step, their 8-bit
            codes, uint8 of the same shape.
        levels: NF4's 16 levels, in float32.
        inverse_row_scales: One over each row's scale, float32 of shape [O].
        offset_and_step: Each row's offset and step, float32 of shape [O, 2], with 8-bit scales, or None.

    Returns:
        The weight's codes, float8 e4m3 of shape [O, I].
    """
    if triton is None or not packed.is_cuda or packed.dtype != torch.uint8 or packed.dim() != 2:
        raise ValueError("nf4_to_fp8 needs uint8 codes [O, I / 2] on a GPU with Triton.")
    rows, row_bytes = packed.shape
    if scales.dim() != 2 or scales.shape[0] != rows or row_bytes % scales.shape[1]:
        raise ValueError(f"nf4_to_fp8: scales of shape {tuple(scales.shape)} do not fit codes of shape "
                         f"{tuple(packed.shape)}.")
    eight_bit = offset_and_step is not None
    if eight_bit and (scales.dtype != torch.uint8 or offset_and_step.dtype != torch.float32):
        raise ValueError("nf4_to_fp8: 8-bit scales need uint8 codes and a float32 offset and step.")
    group_bytes = row_bytes // scales.shape[1]
    out = torch.empty(rows, row_bytes * 2, dtype=torch.float8_e4m3fn, device=packed.device)
    if not out.numel():
        return out
    arguments = (packed.contiguous(), scales.contiguous(),
                 (offset_and_step if eight_bit else scales).contiguous(), levels.float().contiguous(),
                 inverse_row_scales.float().contiguous(), out)
    if row_bytes % FP8_TILE_BYTES == 0 and FP8_TILE_BYTES % group_bytes == 0:
        grid = (triton.cdiv(rows, FP8_TILE_ROWS), row_bytes // FP8_TILE_BYTES)
        _nf4_to_fp8_tiles[grid](*arguments, rows, ROW_BYTES=row_bytes, GROUP_BYTES=group_bytes, EIGHT_BIT=eight_bit,
                                R=FP8_TILE_ROWS, CB=FP8_TILE_BYTES, num_warps=4)
    else:
        n_bytes = packed.numel()
        _nf4_to_fp8_rows[(triton.cdiv(n_bytes, FP8_BYTES_PER_PROGRAM),)](
            *arguments, n_bytes, ROW_BYTES=row_bytes, GROUP_BYTES=group_bytes, EIGHT_BIT=eight_bit,
            BLOCK=FP8_BYTES_PER_PROGRAM)
    return out


def rotate_to_fp8(x: torch.Tensor, signs: torch.Tensor, hadamard: torch.Tensor):
    """
    An input rotated as quantized.rotate does, (x * signs) in blocks of B times hadamard, and converted to FP8 per row
    as quantized.fp8_quantize_rows does, in one pass, within rounding (see the module's docstring). Inputs of at most
    ROTATION_TILE_MAX_ROWS rows rotate in tiles of one block, which write the rotated input once, and larger ones in
    whole rows, which rotate each twice.

    Args:
        x: The input rows, bfloat16 of shape [M, I], on a GPU.
        signs: The rotation's signs, of shape [I].
        hadamard: The normalized Hadamard matrix of size B, bfloat16 of shape [B, B], where B divides I and is a power
            of 2 of at least 16.

    Returns:
        The rows' float8 e4m3 codes, of shape [M, I], and their scales, float32 of shape [M, 1].
    """
    block = hadamard.shape[0]
    if triton is None or not x.is_cuda or x.dtype != torch.bfloat16 or x.dim() != 2:
        raise ValueError("rotate_to_fp8 needs bfloat16 rows [M, I] on a GPU with Triton.")
    rows, inputs = x.shape
    if block < 16 or block & (block - 1) or inputs % block or signs.shape != (inputs,):
        raise ValueError(f"rotate_to_fp8: blocks of {block} and signs of shape {tuple(signs.shape)} do not fit "
                         f"inputs of width {inputs}.")
    if x.stride(1) != 1:
        x = x.contiguous()
    signs = signs.to(torch.bfloat16).contiguous()
    hadamard = hadamard.to(torch.bfloat16).contiguous()
    codes = torch.empty(rows, inputs, device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(rows, 1, device=x.device, dtype=torch.float32)
    if not rows:
        return codes, scales
    if rows > ROTATION_TILE_MAX_ROWS:
        _rotate_rows[(triton.cdiv(rows, ROTATION_ROWS),)](
            x, signs, hadamard, codes, scales, rows, inputs, x.stride(0), codes.stride(0), B=block, BM=ROTATION_ROWS,
            num_warps=8)
        return codes, scales
    blocks = inputs // block
    padded = 1 << (blocks - 1).bit_length()
    rotated = torch.empty(rows, inputs, device=x.device, dtype=torch.bfloat16)
    largest = torch.empty(rows, blocks, device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(rows, ROTATION_ROWS), blocks)
    _rotate_tiles[grid](x, signs, hadamard, rotated, largest, rows, inputs, blocks, x.stride(0), B=block,
                        BM=ROTATION_ROWS, num_warps=4)
    _convert_tiles[grid](rotated, largest, codes, scales, rows, inputs, blocks, codes.stride(0), B=block,
                         BM=ROTATION_ROWS, NBP=padded, num_warps=4)
    return codes, scales
