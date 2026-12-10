"""
Tests for the one-kernel expansion of int8 weights (models/decision/int8_kernels.py) and its use by int8 linear
layers (linear_q35, models/decision/quantized.py). The kernel's weights and the layers' outputs are compared bitwise
with PyTorch's expansion, at edge sizes and at the sizes of Qwen4's int8 layers. They need a GPU and Triton.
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
def test_kernel_expands_weights_bitwise_as_torch(shape, dtype):
    from hmf.model.hybrid_zoo.models.decision.int8_kernels import expand_int8

    codes, scales = _codes_and_scales(shape, dtype)
    got = expand_int8(codes, scales)
    assert got.shape == codes.shape and _bitwise_equal(got, _torch_expansion(codes, scales))


def test_kernel_refuses_what_it_cannot_expand_bitwise():
    from hmf.model.hybrid_zoo.models.decision.int8_kernels import expand_int8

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
    import hmf.model.hybrid_zoo.models.decision.int8_kernels as kernels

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
