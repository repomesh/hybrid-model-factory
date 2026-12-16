"""
Triton kernels that expand quantized weights to bfloat16 in one pass, for the settings of quantized.py:

    - expand_int8, for the int8 weights of linear layers (linear_q35), on every GPU call;
    - expand_nf4, for the NF4 weights of experts (experts_int4), when a call expands every expert, with
      experts_nf4_expand_kernel.

In PyTorch, an expansion takes several kernels, each of which reads and writes the whole weight. Each kernel here
reads the codes and scales once and writes the expanded weight once.

Both give the same bits as PyTorch's expansion, so the layers' outputs do too:

    - int8: the codes convert exactly to float32, and the kernel multiplies them by the scales in float32 and rounds
      each product once to bfloat16. PyTorch rounds each product once too, since it multiplies two bfloat16 tensors
      in float32, and with float32 scales, it rounds their float32 product to bfloat16. With scales in another dtype,
      such as float16, PyTorch would round twice, so the kernel refuses them.
    - NF4: each weight is bf16(level * scale), the product of two bfloat16 numbers, which is exact in float32 and
      rounded once, as PyTorch's bfloat16 multiply rounds it. The 8-bit scales of experts_int4_s8 are decoded by
      PyTorch first, as without the kernel.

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


if triton is not None:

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
