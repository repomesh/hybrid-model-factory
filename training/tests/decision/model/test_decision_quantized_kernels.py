"""
Tests for the one-kernel expansions of quantized weights (models/decision/quantized_kernels.py), compared bitwise with
PyTorch's expansions. They need a GPU and Triton.

    - int8 weights, and their use by int8 linear layers (linear_q35, models/decision/quantized.py), at edge sizes and
      at the sizes of Qwen4's int8 layers.
    - NF4 weights (experts_nf4_expand_kernel), with scales in bfloat16 and decoded from 8 bits, and the shapes the
      kernel refuses.
    - NF4 weights expanded to FP8 (linear_int4_fp8), with scales in bfloat16 and in 8 bits, in tiles and row by row,
      at edge sizes and at the sizes of the Gemma 4 31B's projections.
    - Rotated inputs converted to FP8 (linear_rot_kernel), compared with PyTorch's rotation and conversion within
      rounding, in tiles and by rows, and the inputs the kernel refuses.
"""

import pytest
import torch
import torch.nn as nn

import hmf.model.hybrid_zoo.models.decision.quantized as quantized
from hmf.model.hybrid_zoo.models.decision.quantized import int8_linears


SEED = 0
# Edge sizes (one value, fewer columns than a block, and one block with one column less, none, and one more), then
# the sizes of Qwen4's int8 layers, namely attention's q and o, the linear attention's in_proj_a and out_proj, the
# shared expert's down, and the hyper-connections' projections
SHAPES = [(1, 1), (3, 5), (7, 2047), (5, 2048), (4, 2049),
          (8192, 2048), (2048, 4096), (32, 2048), (2048, 512), (256, 8192), (8192, 256), (4, 8192)]


@pytest.fixture(autouse=True)
def _needs_triton():
    if not torch.cuda.is_available():
        pytest.skip("the kernel needs a GPU")
    pytest.importorskip("triton")


def _codes_and_scales(shape, dtype, seed=SEED):
    """Random codes over all of int8, and scales over several orders of magnitude, of both signs."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(-128, 128, shape, generator=generator, device="cuda", dtype=torch.int8)
    magnitude = torch.empty(shape[0], device="cuda").uniform_(-12, 0, generator=generator).exp2()
    sign = torch.where(torch.rand(shape[0], generator=generator, device="cuda") < 0.1, -1.0, 1.0)
    return codes, (magnitude * sign).to(dtype)


def _torch_expansion(codes, scales) -> torch.Tensor:
    """The expansion quantized.py runs without the kernel."""
    return (codes.to(scales.dtype) * scales.unsqueeze(1)).to(torch.bfloat16)


def _bitwise_equal(got: torch.Tensor, expected: torch.Tensor) -> bool:
    """Whether two bfloat16 tensors have the same bits (so that -0 and 0 differ)."""
    return got.dtype == expected.dtype and torch.equal(got.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", SHAPES)
def test_expand_int8_gives_the_same_bits_as_torch(shape, dtype):
    from hmf.model.hybrid_zoo.models.decision.quantized_kernels import expand_int8

    codes, scales = _codes_and_scales(shape, dtype)
    got = expand_int8(codes, scales)
    assert got.shape == codes.shape and _bitwise_equal(got, _torch_expansion(codes, scales))


def test_expand_int8_refuses_what_it_cannot_expand_bitwise():
    from hmf.model.hybrid_zoo.models.decision.quantized_kernels import expand_int8

    codes, scales = _codes_and_scales((4, 16), torch.bfloat16)
    with pytest.raises(ValueError, match="bfloat16 or float32"):
        expand_int8(codes, scales.half())
    with pytest.raises(ValueError, match="int8 codes"):
        expand_int8(codes.to(torch.uint8), scales)
    with pytest.raises(ValueError, match="int8 codes"):
        expand_int8(codes, scales[:3])


class Layers(nn.Module):
    """One linear layer, which linear_q35 stores in int8."""

    def __init__(self, inputs, outputs, bias):
        super().__init__()
        self.proj = nn.Linear(inputs, outputs, bias=bias)


def _int8_layer(shape, bias, dtype=torch.bfloat16, seed=SEED) -> nn.Linear:
    """A linear layer of shape [O, I] stored in int8, with random codes and scales (and bias), on the GPU."""
    outputs, inputs = shape
    torch.manual_seed(seed)
    layers = Layers(inputs, outputs, bias).to("cuda", torch.bfloat16)
    assert int8_linears(layers, {"proj": "int8"}) == 1
    codes, scales = _codes_and_scales(shape, dtype, seed)
    with torch.no_grad():
        layers.proj.weight.copy_(codes)
        layers.proj._parameters["weight_s"] = nn.Parameter(scales, requires_grad=False)
    return layers.proj


def _without_kernel(monkeypatch):
    monkeypatch.setattr(quantized, "_triton_available", lambda: False)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("tokens", [(1,), (3, 350)])
@pytest.mark.parametrize("shape", [(8192, 2048), (32, 2048), (4, 2049)])
def test_int8_layer_answers_bitwise_as_with_torch_expansion(shape, tokens, bias, monkeypatch):
    layer = _int8_layer(shape, bias)
    x = torch.randn(*tokens, shape[1], generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    x = x.to(torch.bfloat16)
    with torch.no_grad():
        got = layer(x)
        _without_kernel(monkeypatch)
        expected = layer(x)
    assert _bitwise_equal(got, expected)


def test_int8_layer_runs_kernel_only_where_it_is_bitwise(monkeypatch):
    import hmf.model.hybrid_zoo.models.decision.quantized_kernels as kernels

    calls = []
    original = kernels.expand_int8
    monkeypatch.setattr(kernels, "expand_int8", lambda *a: (calls.append(1), original(*a))[1])
    x = torch.randn(2, 64, device="cuda")
    with torch.no_grad():
        # bfloat16 inputs, with bfloat16 or float32 scales, run the kernel
        _int8_layer((16, 64), False)(x.bfloat16())
        _int8_layer((16, 64), False, torch.float32)(x.bfloat16())
        assert len(calls) == 2
        # float16 scales, float32 inputs, the CPU, and a machine without Triton run PyTorch's expansion
        _int8_layer((16, 64), False, torch.float16)(x.bfloat16())
        _int8_layer((16, 64), False, torch.float32)(x)
        _int8_layer((16, 64), False).to("cpu")(x.bfloat16().cpu())
        _without_kernel(monkeypatch)
        _int8_layer((16, 64), False)(x.bfloat16())
    assert len(calls) == 2


def test_int8_layer_records_in_cuda_graph_and_replays_new_inputs_and_weights():
    layer = _int8_layer((2048, 4096), True)
    static = torch.randn(37, 4096, device="cuda").to(torch.bfloat16)
    with torch.no_grad():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                layer(static)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            recorded = layer(static)
        # The replay reads new inputs, and new codes and scales copied in place, as loading a checkpoint copies them
        static.copy_(torch.randn(37, 4096, device="cuda").to(torch.bfloat16))
        codes, scales = _codes_and_scales((2048, 4096), torch.bfloat16, seed=2)
        layer.weight.copy_(codes)
        layer.weight_s.copy_(scales)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            graph.replay()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert _bitwise_equal(recorded, layer(static))


# NF4 weights


def _nf4_codes_and_scales(experts, outputs, inputs, group, seed=SEED, s8=False):
    """Random NF4 codes, two per byte, and their group scales, in bfloat16 or decoded from 8 bits."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (experts, outputs, inputs // 2)
    packed = torch.randint(0, 256, shape, generator=generator, device="cuda").to(torch.uint8)
    scales = torch.rand(experts, outputs, inputs // group, generator=generator, device="cuda") * 0.02
    if s8:  # experts_int4_s8: scales decoded from 8-bit codes, as quantized._decoded_scales does
        codes = torch.randint(0, 256, scales.shape, generator=generator, device="cuda").to(torch.uint8)
        offset_and_step = torch.rand(experts, outputs, 2, generator=generator, device="cuda").to(torch.bfloat16) * 1e-3
        return packed, (offset_and_step[..., :1] + codes.float() * offset_and_step[..., 1:]).to(torch.bfloat16)
    return packed, scales.to(torch.bfloat16)


@pytest.mark.parametrize("experts,outputs,inputs,group", [(4, 1024, 2048, 32), (4, 2048, 512, 32), (3, 7, 64, 16)])
@pytest.mark.parametrize("s8", [False, True])
def test_expand_nf4_gives_the_same_bits(experts, outputs, inputs, group, s8):
    from hmf.model.hybrid_zoo.models.decision.quantized import _nf4_levels, dequantize_nf4
    from hmf.model.hybrid_zoo.models.decision.quantized_kernels import expand_nf4

    packed, scales = _nf4_codes_and_scales(experts, outputs, inputs, group, seed=inputs, s8=s8)
    levels = _nf4_levels(scales)
    assert torch.equal(expand_nf4(packed, scales, levels), dequantize_nf4(packed, scales, levels))


def test_expand_nf4_refuses_what_it_does_not_take():
    from hmf.model.hybrid_zoo.models.decision.quantized import _nf4_levels
    from hmf.model.hybrid_zoo.models.decision.quantized_kernels import expand_nf4, nf4_takes

    packed, scales = _nf4_codes_and_scales(2, 4, 48, 16)  # 48 input channels, not a power of 2
    assert not nf4_takes(packed, scales)
    with pytest.raises(ValueError):
        expand_nf4(packed, scales, _nf4_levels(scales))
    assert not nf4_takes(packed, scales.float())


# NF4 weights expanded to FP8


# (outputs, inputs, group): tiles with a partial last tile of rows, then the 31B's q and down projections, then row by
# row for rows of bytes that do not split into whole tiles (100 bytes) or tiles that do not hold whole groups (48
# bytes a group), and a single row
FP8_SHAPES = [(33, 512, 32), (8192, 5376, 32), (5376, 21504, 32), (7, 200, 8), (5, 768, 96), (1, 64, 16)]


def _nf4_fp8_inputs(outputs, inputs, group, eight_bit, seed=SEED):
    """
    Random NF4 codes, two per byte, and their group scales, in bfloat16 over several orders of magnitude, or as
    8-bit codes with each row's offset and step in float32.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    packed = torch.randint(0, 256, (outputs, inputs // 2), generator=generator, device="cuda").to(torch.uint8)
    groups = (outputs, inputs // group)
    if eight_bit:
        codes = torch.randint(0, 256, groups, generator=generator, device="cuda").to(torch.uint8)
        offset_and_step = torch.rand(outputs, 2, generator=generator, device="cuda") * torch.tensor([1e-2, 1e-4],
                                                                                                    device="cuda")
        return packed, codes, offset_and_step
    magnitude = torch.empty(groups, device="cuda").uniform_(-12, 0, generator=generator).exp2()
    return packed, magnitude.to(torch.bfloat16), None


def _nf4_fp8_reference(packed, scales, offset_and_step):
    """
    The FP8 codes of NF4 weights and the inverses of their row scales, in PyTorch: each weight is
    bf16(level * scale) from float32 levels, divided by its row's scale (the row's largest magnitude over 448, in
    bfloat16) and clamped to e4m3's range.
    """
    from hmf.model.hybrid_zoo.models.decision.quantized import NF4_LEVELS

    levels = torch.tensor(NF4_LEVELS, device="cuda")
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.shape[0], -1).long()
    if offset_and_step is not None:
        scales = (offset_and_step[:, :1].double() + scales.double() * offset_and_step[:, 1:].double()).float()
    group = codes.shape[1] // scales.shape[1]
    weights = (levels[codes] * scales.float().repeat_interleave(group, 1)).to(torch.bfloat16).float()
    row_scales = (weights.abs().amax(1) / 448.0).clamp_min(1e-12).to(torch.bfloat16)
    inverses = 1.0 / row_scales.float()
    return (weights * inverses[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn), inverses


@pytest.mark.parametrize("outputs,inputs,group", FP8_SHAPES)
@pytest.mark.parametrize("eight_bit", [False, True], ids=["bf16_scales", "8_bit_scales"])
def test_nf4_to_fp8_gives_the_same_bits_as_torch(outputs, inputs, group, eight_bit):
    from hmf.model.hybrid_zoo.models.decision.quantized import NF4_LEVELS
    from hmf.model.hybrid_zoo.models.decision.quantized_kernels import nf4_to_fp8

    packed, scales, offset_and_step = _nf4_fp8_inputs(outputs, inputs, group, eight_bit, seed=inputs)
    expected, inverses = _nf4_fp8_reference(packed, scales, offset_and_step)
    levels = torch.tensor(NF4_LEVELS, device="cuda")
    got = nf4_to_fp8(packed, scales, levels, inverses, offset_and_step)
    assert got.dtype == torch.float8_e4m3fn and got.shape == (outputs, inputs)
    assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))


def test_nf4_to_fp8_refuses_what_it_does_not_take():
    from hmf.model.hybrid_zoo.models.decision.quantized import NF4_LEVELS
    from hmf.model.hybrid_zoo.models.decision.quantized_kernels import nf4_to_fp8

    packed, scales, _ = _nf4_fp8_inputs(4, 64, 16, False)
    levels, inverses = torch.tensor(NF4_LEVELS, device="cuda"), torch.ones(4, device="cuda")
    with pytest.raises(ValueError, match="on a GPU"):
        nf4_to_fp8(packed.cpu(), scales.cpu(), levels.cpu(), inverses.cpu())
    with pytest.raises(ValueError, match="do not fit"):
        nf4_to_fp8(packed, scales[:, :3], levels, inverses)
    with pytest.raises(ValueError, match="8-bit scales"):
        nf4_to_fp8(packed, scales, levels, inverses, torch.zeros(4, 2, device="cuda"))


# Rotated inputs converted to FP8


# (rows, inputs, block): tiles up to 2,048 rows, then whole rows, at the 31B's widths (hidden, attention output of a
# full layer, and MLP), and small blocks
ROTATION_SHAPES = [(1, 5376, 128), (350, 5376, 128), (2048, 16384, 128), (2049, 5376, 128), (4100, 21504, 128),
                   (37, 64, 16), (3000, 256, 64)]


@pytest.mark.parametrize("rows,inputs,block", ROTATION_SHAPES)
def test_rotate_to_fp8_agrees_with_torch_rotation_and_conversion(rows, inputs, block):
    from hmf.model.hybrid_zoo.models.decision.quantized import fp8_quantize_rows, hadamard, rotate
    from hmf.model.hybrid_zoo.models.decision.quantized_kernels import rotate_to_fp8

    generator = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, inputs, generator=generator, device="cuda").to(torch.bfloat16) * 3
    x[:, 7] *= 40  # an outlier channel, which the rotation spreads
    signs = (torch.randint(0, 2, (inputs,), generator=generator, device="cuda") * 2 - 1).to(torch.bfloat16)
    expected_codes, expected_scales = fp8_quantize_rows(rotate(x, signs, block))
    codes, scales = rotate_to_fp8(x, signs, hadamard(block, x))
    assert codes.dtype == torch.float8_e4m3fn and codes.shape == (rows, inputs) and scales.shape == (rows, 1)
    torch.testing.assert_close(scales, expected_scales, rtol=1e-2, atol=0)
    # Codes differ only where the rotation's rounding moves a value across a code boundary
    assert (codes.view(torch.uint8) == expected_codes.view(torch.uint8)).float().mean() > 0.97
    torch.testing.assert_close(codes.float() * scales, expected_codes.float() * expected_scales, rtol=0.15, atol=1e-3)


def test_rotate_to_fp8_refuses_what_it_does_not_take():
    from hmf.model.hybrid_zoo.models.decision.quantized import hadamard
    from hmf.model.hybrid_zoo.models.decision.quantized_kernels import rotate_to_fp8

    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    signs = torch.ones(64, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="on a GPU"):
        rotate_to_fp8(x.cpu(), signs.cpu(), hadamard(16, x.cpu()))
    with pytest.raises(ValueError, match="on a GPU"):
        rotate_to_fp8(x.float(), signs, hadamard(16, x))
    for block in (8, 128):  # smaller than a block product takes, and wider than the inputs
        with pytest.raises(ValueError, match="do not fit"):
            rotate_to_fp8(x, signs, hadamard(block, x))
