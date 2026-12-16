"""
Tests for the fused steps of Qwen4's layers (models/decision/fused_layers.py), each compared bit for bit with the
PyTorch operations it replaces, and for the inputs each leaves to those operations. They need a GPU:

    - the decoder layer's stream update, with a strided block output;
    - the gated RMS norm, with silu and sigmoid gates, inputs of up to 65,537 rows, and its fallbacks;
    - the Gated DeltaNet layers' split into contiguous tensors, and the layouts it refuses;
    - the experts router's top-k, with ties, signed zeros, -inf, and constant rows, and the inputs it refuses;
    - the experts' weighted sum, with float32 and bfloat16 routing weights, a deferred unsort, and another k;
    - the experts' gate, at widths that are not multiples of its blocks, and the inputs it refuses.
"""

import pytest
import torch

from hmf.model.hybrid_zoo.models.decision import fused_layers


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused steps need a CUDA GPU")


# The stream update


@pytest.mark.parametrize("shape,streams", [((1, 65, 2048), 4), ((2, 37, 2048), 4), ((3, 5, 100), 3)])
@pytest.mark.parametrize("strided", [False, True])
def test_inject_gives_the_eager_bits(shape, streams, strided):
    generator = torch.Generator(device="cuda").manual_seed(shape[1])
    *lead, width = shape
    hyper = torch.randn(*lead, streams * width, generator=generator, device="cuda").to(torch.bfloat16)
    hidden = torch.randn(*lead, width, generator=generator, device="cuda").to(torch.bfloat16)
    if strided:  # a block output that is a view, as some blocks return
        hidden = torch.randn(*lead, 2 * width, generator=generator, device="cuda").to(torch.bfloat16)[..., ::2]
    weights = (2 * torch.rand(*lead, streams, generator=generator, device="cuda")).to(torch.bfloat16)
    eager = hyper + (hidden.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
    assert torch.equal(fused_layers.inject(hyper, hidden, weights), eager)


# The gated RMS norm


def _gated_norm(eps=1e-6, activation="silu"):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated

    norm = Qwen4MoeTextRMSNormGated(128, eps=eps, activation=activation).cuda().to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.normal_(1.0, 0.2)
    return norm


@pytest.mark.parametrize("shape", [(1, 128), (7, 128), (1000, 128), (65537, 128), (2, 33, 32, 128)])
@pytest.mark.parametrize("scale", [0.05, 3.0])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_gated_norm_gives_the_module_bits(shape, scale, activation):
    torch.manual_seed(0)
    norm = _gated_norm(activation=activation)
    x = (torch.randn(shape, device="cuda") * scale).bfloat16()
    z = (torch.randn(shape, device="cuda") * 2).bfloat16()
    with torch.no_grad():
        assert fused_layers.gated_norm_takes(norm, x, z)
        fused, plain = fused_layers.gated_norm(norm, x, z), norm(x, z)
    assert fused.dtype == plain.dtype and fused.shape == plain.shape
    assert torch.equal(fused, plain), f"{(fused != plain).sum().item()} of {plain.numel()} differ"


def test_installed_gated_norm_falls_back_where_the_kernel_does_not_apply():
    norm, plain = _gated_norm(), _gated_norm()
    plain.load_state_dict(norm.state_dict())
    holder = torch.nn.ModuleList([norm])
    assert fused_layers.install_fused_gated_norm(holder, False) == 0
    assert fused_layers.install_fused_gated_norm(holder, True) == 1
    assert getattr(vars(norm)["forward"], "fused_gated_norm", False)
    x = torch.randn(64, 256, device="cuda").bfloat16()[:, :128]  # not contiguous
    z = torch.randn(64, 128, device="cuda").bfloat16()
    assert not fused_layers.gated_norm_takes(norm, x, z)
    with torch.no_grad():
        assert torch.equal(norm(x, z), plain(x, z))
    y = x.contiguous().requires_grad_()
    assert not fused_layers.gated_norm_takes(norm, y, z)
    out = norm(y, z)
    out.float().sum().backward()
    assert y.grad is not None and torch.equal(out, plain(y, z))
    with pytest.raises(ValueError, match="needs Qwen4's gated norms"):
        fused_layers.install_fused_gated_norm(torch.nn.ModuleList([torch.nn.Linear(2, 2)]), True)


# The Gated DeltaNet layers' split


def _split_views(batch, length, heads=(16, 16, 32), dim=128):
    x = torch.randn(batch, length, sum(heads) * dim, device="cuda").bfloat16()
    q, k, v = torch.split(x, [h * dim for h in heads], dim=-1)
    return [t.reshape(batch, length, h, dim) for t, h in zip((q, k, v), heads)]


@pytest.mark.parametrize("batch,length", [(1, 1), (1, 2049), (3, 777), (1, 65536)])
def test_split_contiguous_gives_the_same_tensors(batch, length):
    views = _split_views(batch, length)
    assert fused_layers.split_takes(*views)
    for out, view in zip(fused_layers.split_contiguous(*views), views):
        assert out.is_contiguous() and out.shape == view.shape and torch.equal(out, view.contiguous())


def test_other_layouts_are_left_to_the_delta_rule():
    q, k, v = _split_views(1, 64)
    assert not fused_layers.split_takes(q.contiguous(), k, v)
    assert not fused_layers.split_takes(k, q, v)
    assert not fused_layers.split_takes(q, k, v.float())
    assert not fused_layers.split_takes(*_split_views(1, 64, heads=(3, 3, 6), dim=100))
    assert not fused_layers.split_takes(q.cpu(), k.cpu(), v.cpu())


# The router's top-k


def _router_cases(n, size, generator):
    x = torch.randn(n, size, device="cuda", generator=generator)
    yield "softmax", x.softmax(-1)
    yield "ties", torch.randint(0, 4, (n, size), device="cuda", generator=generator).float()
    yield "zeros", torch.where(x > 0, 0.0, -0.0)
    yield "inf", x.masked_fill(x > 0.5, float("-inf"))
    yield "constant", torch.full((n, size), 0.25, device="cuda")


@pytest.mark.parametrize("n", [1, 7, 4099, 65536])
@pytest.mark.parametrize("size", [256, 160, 1000])
@pytest.mark.parametrize("k", [8, 1, 2, 16])
def test_router_topk_gives_torch_topk(n, size, k):
    generator = torch.Generator(device="cuda").manual_seed(n + size + k)
    for name, x in _router_cases(n, size, generator):
        assert fused_layers.router_topk_takes(x, k)
        values, indices = fused_layers.router_topk(x, k)
        expected_values, expected_indices = torch.topk(x, k, dim=-1)
        assert torch.equal(indices, expected_indices), name
        assert torch.equal(values.view(torch.int32), expected_values.view(torch.int32)), name


def test_router_topk_falls_back():
    x = torch.randn(10, 2048, device="cuda")
    assert not fused_layers.router_topk_takes(x, 8)
    assert not fused_layers.router_topk_takes(x[:, :256].contiguous().double(), 8)
    assert not fused_layers.router_topk_takes(x[:, ::2], 8)
    assert torch.equal(fused_layers.router_topk(x, 8)[1], torch.topk(x, 8, dim=-1)[1])


# The experts' weighted sum


def _transformers_weighted_sum(rows, weights):
    return (rows * weights.unsqueeze(-1)).sum(dim=1).to(rows.dtype)


@pytest.mark.parametrize("tokens,hidden", [(5, 2048), (333, 2048), (4096, 2048), (7, 100)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_weighted_sum_gives_the_bits_of_transformers(tokens, hidden, dtype):
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    rows = torch.randn(tokens, 8, hidden, generator=generator, device="cuda").to(torch.bfloat16)
    weights = torch.rand(tokens, 8, generator=generator, device="cuda").softmax(-1).to(dtype)
    fused = fused_layers.weighted_sum(rows, weights, previous=_transformers_weighted_sum)
    assert torch.equal(fused, _transformers_weighted_sum(rows, weights))


def test_other_weighted_sums_run_transformers_function():
    rows = torch.randn(9, 4, 64, device="cuda").to(torch.bfloat16)  # 4 experts per token, not 8
    weights = torch.rand(9, 4, device="cuda")
    calls = []

    def previous(r, w):
        calls.append(1)
        return _transformers_weighted_sum(r, w)

    assert torch.equal(fused_layers.weighted_sum(rows, weights, previous=previous),
                       _transformers_weighted_sum(rows, weights))
    assert calls


@pytest.mark.parametrize("tokens", [1, 37, 4096])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_deferred_unsort_gives_the_same_bits(tokens, weight_dtype):
    import transformers.integrations.moe as moe

    torch.manual_seed(tokens)
    hidden = 2048
    sorted_rows = torch.randn(tokens * 8, hidden, device="cuda").bfloat16()
    perm = torch.randperm(tokens * 8, device="cuda")
    weights = torch.rand(tokens, 8, device="cuda").to(weight_dtype)
    plain = moe._weighted_sum(moe._unsort(sorted_rows, perm).view(tokens, 8, hidden), weights)
    fused = fused_layers.weighted_sum(sorted_rows.view(tokens, 8, hidden), weights, previous=moe._weighted_sum,
                                      perm=perm, unsort=moe._unsort)
    assert torch.equal(fused, plain)


# The experts' gate


class _Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers.activations import ACT2FN

        self.act_fn = ACT2FN["silu"]


@pytest.mark.parametrize("rows", [1, 37, 4099, 524288])
@pytest.mark.parametrize("width", [1024, 1536, 200])
@pytest.mark.parametrize("scale", [1.0, 8.0])
def test_fused_gate_gives_the_default_gate_bits(rows, width, scale):
    import transformers.integrations.moe as moe

    torch.manual_seed(rows + width)
    x = (torch.randn(rows, width, device="cuda") * scale).bfloat16()
    module = _Experts()
    assert fused_layers.gate_takes(module, x)
    assert torch.equal(fused_layers.gate(x), moe._default_apply_gate(module, x))


def test_fused_gate_falls_back():
    from transformers.activations import ACT2FN

    module = _Experts()
    x = torch.randn(10, 64, device="cuda").bfloat16()
    assert not fused_layers.gate_takes(module, x.float())
    assert not fused_layers.gate_takes(module, x[:, ::2])
    assert not fused_layers.gate_takes(module, x.cpu())
    module.act_fn = ACT2FN["gelu"]
    assert not fused_layers.gate_takes(module, x)
    assert not fused_layers.gate_takes(_Experts(), x.clone().requires_grad_())
