"""
A Triton kernel that expands the int8 weights of linear layers (linear_q35, see quantized.py) to bfloat16 in one pass.

A linear layer whose weight is stored in int8 expands it to bfloat16 on every call, as bf16(code * row scale). In
PyTorch, that takes two kernels (the codes to the scales' dtype, then the multiply by the scales), or three with
float32 scales (the product to bfloat16), and each reads and writes the whole weight. This kernel reads the codes and
scales once and writes the expanded weight once.

Its expanded weight has the same bits as PyTorch's, so the layer's output does too. The codes convert exactly to
float32, and the kernel multiplies them by the scales in float32 and rounds each product once to bfloat16. PyTorch
rounds each product once too, since it multiplies two bfloat16 tensors in float32, and with float32 scales, it
rounds their float32 product to bfloat16. With scales in another dtype, such as float16, PyTorch would round twice,
so the kernel refuses them.
"""

import torch
import triton
import triton.language as tl


BLOCK = 2048
SCALE_DTYPES = (torch.bfloat16, torch.float32)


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
    if scales.dtype not in SCALE_DTYPES:
        raise ValueError(f"expand_int8 needs scales in bfloat16 or float32, got {scales.dtype}.")
    rows, columns = codes.shape
    out = torch.empty(rows, columns, dtype=torch.bfloat16, device=codes.device)
    if out.numel():
        _expand_int8[(rows, triton.cdiv(columns, BLOCK))](
            codes.contiguous(), scales.contiguous(), out, columns, BLOCK, num_warps=4)
    return out
