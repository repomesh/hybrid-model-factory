"""
Tests for the fused NF4 mixture-of-experts kernels (models/decision/quantized_moe_kernels.py) and their setting,
experts_nf4_fused (models/decision/quantized.py). The kernels are compared with the plain path, which expands the
experts to bfloat16 and runs the stock computation, at the sizes of Qwen4 (256 experts) and Qwen3.6 (192 experts) with
random codes and scales, and on a tiny Qwen4 decision model whose sizes fit the kernels' tiles. They need a GPU and
Triton, and the graph runner's test the flash_attn package too.

The grouped W4A16 product (nf4_moe_w4a16, the experts_nf4_w4a16 setting) is compared with a float32 reference of the
same NF4 experts, against which its error must be at most twice that of the bfloat16 plain path, with plain and 8-bit
scales, up to and beyond the 8,192 pairs of the fused kernels' routing, whose PyTorch routing must give the same rows.
"""

import pytest
import torch
import torch.nn as nn
import transformers

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers decision models
from hmf.model.hybrid_zoo.models.decision.configuration_decision import DecisionConfig
from hmf.model.hybrid_zoo.models.decision.modeling_decision import DecisionModel
from hmf.model.hybrid_zoo.models.decision.quantized import (
    NF4_LEVELS,
    dequantize_nf4,
    fused_nf4_experts,
    nf4_expert_scales_in_8_bits,
    nf4_experts,
)


SEED = 0
GROUP = 32
SIZES = {  # experts, hidden size, experts' intermediate size, experts per token
    "qwen4": (256, 2048, 512, 8),
    "qwen3_6": (192, 2048, 512, 8),
}


@pytest.fixture(autouse=True)
def _needs_triton():
    if not torch.cuda.is_available():
        pytest.skip("the fused kernels need a GPU")
    pytest.importorskip("triton")


class Experts(nn.Module):
    """Stacked experts computed as transformers' Qwen experts compute them (gate before up, SiLU)."""

    def __init__(self, num_experts: int, hidden: int, intermediate: int):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate, hidden))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden, intermediate))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for expert in top_k_index.unique().tolist():
            token, slot = torch.where(top_k_index == expert)
            gate, up = nn.functional.linear(hidden_states[token], self.gate_up_proj[expert]).chunk(2, dim=-1)
            h = nn.functional.linear(nn.functional.silu(gate) * up, self.down_proj[expert])
            out.index_add_(0, token, (h * top_k_weights[token, slot, None]).to(out.dtype))
        return out


def _experts(sizes, a8=False) -> Experts:
    """Experts with random NF4 codes and scales (8-bit scales with a8), on the GPU."""
    num_experts, hidden, intermediate, _ = sizes
    torch.manual_seed(SEED)
    experts = Experts(num_experts, hidden, intermediate)
    nf4_experts(experts, GROUP)
    nf4_expert_scales_in_8_bits(experts, a8)
    experts = experts.to("cuda")
    with torch.no_grad():
        for name, parameter in experts.named_parameters():
            if parameter.dtype == torch.uint8 and name in ("gate_up_proj", "down_proj"):
                parameter.copy_(torch.randint(0, 256, parameter.shape, dtype=torch.uint8))
            elif name.endswith("_s2"):
                parameter[..., 0].uniform_(0.01, 0.02)  # each row's offset
                parameter[..., 1].uniform_(1e-4, 2e-4)  # and step
            elif parameter.dtype == torch.uint8:
                parameter.copy_(torch.randint(0, 256, parameter.shape, dtype=torch.uint8))
            else:
                parameter.copy_((torch.rand(parameter.shape) * 0.01 + 0.01).to(torch.bfloat16))
    return experts.to(torch.bfloat16)


def _call(sizes, tokens, seed=SEED):
    """Random hidden states, distinct experts per token, and softmax routing weights."""
    num_experts, hidden, _, k = sizes
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=generator, device="cuda").to(torch.bfloat16)
    index = torch.rand(tokens, num_experts, generator=generator, device="cuda").argsort(-1)[:, :k]
    weights = torch.rand(tokens, k, generator=generator, device="cuda").softmax(-1)
    return x, index, weights


def _relative_error(got, expected) -> float:
    return ((got.float() - expected.float()).abs().max() / expected.float().abs().max()).item()


@torch.no_grad()
def _exact(experts: Experts, x, index, weights) -> torch.Tensor:
    """
    The experts' output computed in float32 from the same NF4 weights, scaled by the scales as the format defines them
    (8-bit ones decoded to bfloat16), as the reference both paths are measured against.
    """
    parameters = experts._parameters
    expanded = {}
    for name in ("gate_up_proj", "down_proj"):
        scales = parameters[name + "_s"]
        if name + "_s2" in parameters:
            offset_and_step = parameters[name + "_s2"]
            scales = (offset_and_step[..., :1] + scales.float() * offset_and_step[..., 1:]).to(torch.bfloat16)
        levels = torch.tensor(NF4_LEVELS, dtype=torch.float32, device=x.device)
        expanded[name] = dequantize_nf4(parameters[name], scales.float(), levels)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for expert in index.unique().tolist():
        token, slot = torch.where(index == expert)
        gate, up = (x[token].float() @ expanded["gate_up_proj"][expert].T).chunk(2, dim=-1)
        h = (torch.nn.functional.silu(gate) * up) @ expanded["down_proj"][expert].T
        out.index_add_(0, token, h * weights[token, slot, None].float())
    return out


@pytest.mark.parametrize("family", list(SIZES))
@pytest.mark.parametrize("a8", [False, True])
@pytest.mark.parametrize("tokens", [1, 7, 350])
def test_fused_kernels_answer_as_the_plain_path_within_bfloat16_rounding(family, a8, tokens):
    experts = _experts(SIZES[family], a8)
    call = _call(SIZES[family], tokens)
    exact = _exact(experts, *call)
    with torch.no_grad():
        plain = experts(*call)
        fused_nf4_experts(experts, {"max_pairs": 4096})
        fused = experts(*call)
    assert fused.shape == plain.shape and fused.dtype == torch.bfloat16
    # Both round to bfloat16 along the way, in different places: the plain path rounds the expanded weights and sums
    # the experts' outputs in bfloat16, and the kernels sum in float32. Measured against the same computation in
    # float32, the kernels are no less accurate than the plain path
    plain_error, fused_error = _relative_error(plain, exact), _relative_error(fused, exact)
    assert plain_error < 2e-2 and fused_error < 2e-2
    assert fused_error <= 1.25 * plain_error + 2e-3


def test_fused_kernels_run_only_small_calls_without_gradients(monkeypatch):
    experts = _experts(SIZES["qwen4"])
    fused_nf4_experts(experts, {"max_pairs": 64})
    calls = []
    import hmf.model.hybrid_zoo.models.decision.quantized_moe_kernels as kernels

    original = kernels.nf4_moe_fused
    monkeypatch.setattr(kernels, "nf4_moe_fused", lambda *a, **k: (calls.append(1), original(*a, **k))[1])
    with torch.no_grad():
        experts(*_call(SIZES["qwen4"], 8))  # 64 pairs: the kernels
        experts(*_call(SIZES["qwen4"], 9))  # 72 pairs: the plain path
    x, index, weights = _call(SIZES["qwen4"], 4)
    experts(x.requires_grad_(), index, weights)  # gradients needed: the plain path
    assert calls == [1]


def test_fused_kernels_record_in_a_cuda_graph_and_replay_new_calls():
    experts = _experts(SIZES["qwen4"], a8=True)
    fused_nf4_experts(experts, True)
    static = [t.clone() for t in _call(SIZES["qwen4"], 37, seed=1)]
    with torch.no_grad():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                experts(*static)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            recorded = experts(*static)
        new = _call(SIZES["qwen4"], 37, seed=2)
        for buffer, value in zip(static, new):
            buffer.copy_(value)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            graph.replay()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        # The routing writes each pair to its own row and sums each token's rows in a fixed order, so a replay gives
        # the eager call's output exactly
        torch.testing.assert_close(recorded, experts(*new), rtol=0, atol=0)


def test_settings_are_checked():
    experts = _experts(SIZES["qwen4"])
    with pytest.raises(ValueError, match="max_pairs"):
        fused_nf4_experts(experts, {"max_pairs": 10_000})
    with pytest.raises(ValueError, match="unknown settings"):
        fused_nf4_experts(experts, {"tile": 16})
    with pytest.raises(ValueError, match="needs NF4 experts"):
        fused_nf4_experts(Experts(4, 512, 64), True)
    small = Experts(4, 256, 48)
    nf4_experts(small, GROUP)
    with pytest.raises(ValueError, match="multiple of 512"):
        fused_nf4_experts(small, True)
    # The short names are read as the long ones
    assert fused_nf4_experts(experts, {"max_pairs": 4096, "BM": 32, "BN": 64, "BN2": 128, "nw": 8, "ns": 3,
                                       "nw2": 8, "ns2": 3}) == 1


QWEN4_TEXT = dict(
    vocab_size=128, hidden_size=512, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=1,
    head_dim=64, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
    num_experts=16, num_experts_per_tok=4, moe_intermediate_size=128, shared_expert_intermediate_size=128,
    hc_count=2, hc_lowrank=8, ple_layer_ids=[2], ple_embed_dim=32, heads_per_ngram=2, ngram_vocab_size_base=101,
    split_ngram_parts=1, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=256,
    indexer_compress_ratio=2,
    layer_types=["linear_attention", "linear_attention", "indexed_attention", "linear_attention"],
    output_gate_type="sigmoid", eos_token_id=1, max_position_embeddings=512,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
)


def _qwen4(fused: bool, ngram="gpu") -> DecisionModel:
    """A tiny Qwen4 decision model with NF4 experts and 8-bit scales, with random codes, the same for every call."""
    if not hasattr(transformers, "Qwen4MoeForConditionalGeneration"):
        pytest.skip(f"transformers {transformers.__version__} has no Qwen4")
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    settings = {"experts_int4": GROUP, "experts_int4_s8": True, **({"experts_nf4_fused": True} if fused else {})}
    config = DecisionConfig(text_config=Qwen4MoeTextConfig(**QWEN4_TEXT, **settings), decision_head_dim=16,
                            decision_attention="bidirectional",
                            decision_ngram_device="cpu" if ngram == "cpu" else None)
    torch.manual_seed(SEED)
    model = DecisionModel(config).eval().to("cuda", torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("gate_up_proj", "down_proj", "gate_up_proj_s", "down_proj_s")):
                parameter.copy_(torch.randint(0, 256, parameter.shape, generator=generator, device="cuda",
                                              dtype=torch.uint8))
            elif name.endswith("_s2"):
                parameter[..., 0].fill_(0.01)
                parameter[..., 1].fill_(1e-4)
    return model


def _batch(lengths, num_options, seed=SEED) -> dict:
    generator = torch.Generator().manual_seed(seed)
    rows, length = len(lengths), max(lengths)
    batch = {
        "input_ids": torch.full((rows, length), 1, dtype=torch.long),
        "attention_mask": torch.zeros(rows, length, dtype=torch.long),
        "opt_idx": torch.full((rows, max(num_options)), -1, dtype=torch.long),
        "answer_idx": torch.tensor([n - 1 for n in lengths]),
    }
    for j, (n, k) in enumerate(zip(lengths, num_options)):
        batch["input_ids"][j, :n] = torch.randint(2, 128, (n,), generator=generator)
        batch["attention_mask"][j, :n] = 1
        batch["opt_idx"][j, :k] = (torch.arange(k) + n - 1 - k).clamp_min(0)
    return {name: value.cuda() for name, value in batch.items()}


@pytest.mark.parametrize("ngram", ["gpu", "cpu"])
def test_qwen4_with_fused_experts_answers_as_with_the_plain_path(ngram):
    fused, plain = _qwen4(True, ngram), _qwen4(False, ngram)
    assert all(getattr(vars(m).get("forward"), "fused_nf4_experts", False)
               for m in fused.modules() if "gate_up_proj_s" in m._parameters)
    batch = _batch([40, 23, 9], [3, 5, 2])
    with torch.no_grad():
        got, expected = fused(**batch).log_probs.float(), plain(**batch).log_probs.float()
    torch.testing.assert_close(got, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("ngram", ["gpu", "cpu"])
def test_graph_runner_records_qwen4_with_fused_experts(ngram):
    from hmf.eval.decision.graphs import DecisionGraphRunner

    pytest.importorskip("flash_attn")
    model = _qwen4(True, ngram)
    runner = DecisionGraphRunner(model, 1, length_multiple=16)
    batch = _batch([50, 23, 9], [3, 5, 2], seed=1)
    prompts = ([row[: int(n)].tolist() for row, n in zip(batch["input_ids"], batch["attention_mask"].sum(-1))],
               [row[row >= 0].tolist() for row in batch["opt_idx"]], batch["answer_idx"].tolist())
    answers = runner(*prompts)
    assert len(runner.graphs) == 1
    with torch.no_grad():
        expected = model(**batch).log_probs.float().cpu()
    for j, row in enumerate(answers):
        torch.testing.assert_close(torch.tensor(row), expected[j, : len(row)], rtol=2e-2, atol=2e-2)
    entry = next(iter(runner.graphs.values()))
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        entry.graph.replay()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert runner(*prompts) == answers


# The grouped W4A16 product


def _w4a16_experts(num_experts=8, hidden=512, intermediate=128, group=32, s8=False, seed=0):
    """Random NF4 experts as nf4_experts stores them, with their codes and their scales, or the scales' 8-bit codes."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def codes(rows, inputs):
        shape = (num_experts, rows, inputs // 2)
        return torch.randint(0, 256, shape, generator=generator, device="cuda").to(torch.uint8)

    def scales(rows, inputs):
        if not s8:
            plain = torch.rand(num_experts, rows, inputs // group, generator=generator, device="cuda") * 0.05 + 0.01
            return plain.to(torch.bfloat16), None
        shape = (num_experts, rows, inputs // group)
        code = torch.randint(0, 256, shape, generator=generator, device="cuda").to(torch.uint8)
        steps = torch.stack([torch.full((num_experts, rows), 0.01), torch.full((num_experts, rows), 2e-4)], -1)
        return code, steps.to(torch.bfloat16).cuda()

    gate_up, (gate_up_scales, gate_up_steps) = codes(2 * intermediate, hidden), scales(2 * intermediate, hidden)
    down, (down_scales, down_steps) = codes(hidden, intermediate), scales(hidden, intermediate)
    return gate_up, gate_up_scales, down, down_scales, gate_up_steps, down_steps


def _expanded_weights(packed, scales, steps):
    """The 16-bit weights that the plain path multiplies by, from dequantize_nf4, with 8-bit scales decoded first."""
    from hmf.model.hybrid_zoo.models.decision.quantized import _nf4_levels

    if steps is not None:
        scales = (steps[..., :1] + scales.float() * steps[..., 1:]).to(torch.bfloat16)
    return dequantize_nf4(packed, scales, _nf4_levels(scales))


def _experts_reference(x, index, weights, gate_up, down, dtype):
    """The experts' output with these 16-bit weights, each expert's products and activation in dtype, summed in fp32."""
    import torch.nn.functional as F

    tokens, hidden = x.shape
    intermediate = gate_up.shape[1] // 2
    out = torch.zeros(tokens, hidden, dtype=torch.float32, device=x.device)
    for e in range(gate_up.shape[0]):
        t, j = (index == e).nonzero(as_tuple=True)
        if t.numel() == 0:
            continue
        xe = x[t].to(dtype)
        h = F.silu(xe @ gate_up[e, :intermediate].to(dtype).T) * (xe @ gate_up[e, intermediate:].to(dtype).T)
        y = (h @ down[e].to(dtype).T) * weights[t, j, None].to(dtype)
        out.index_add_(0, t, y.float())
    return out


def _routed(tokens, k, num_experts=8, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed + 7)
    x = (torch.randn(tokens, 512, generator=generator, device="cuda") * 0.5).to(torch.bfloat16)
    weights, index = torch.randn(tokens, num_experts, generator=generator, device="cuda").softmax(-1).topk(k, dim=-1)
    return x, index, (weights / weights.sum(-1, keepdim=True)).to(torch.bfloat16)


@pytest.mark.parametrize("tokens,k", [(5, 2), (37, 8), (300, 8), (2000, 8)])  # 16,000 pairs, past route's 8,192
@pytest.mark.parametrize("s8", [False, True])
def test_w4a16_matches_the_expanded_experts_within_bf16_rounding(tokens, k, s8):
    from hmf.model.hybrid_zoo.models.decision.quantized_moe_kernels import nf4_moe_w4a16

    gu, gs, dn, ds, gs2, ds2 = _w4a16_experts(s8=s8, seed=tokens)
    x, index, weights = _routed(tokens, k, seed=tokens)
    gate_up, down = _expanded_weights(gu, gs, gs2), _expanded_weights(dn, ds, ds2)
    reference = _experts_reference(x, index, weights, gate_up, down, torch.float32)
    plain = _experts_reference(x, index, weights, gate_up, down, torch.bfloat16)
    out = nf4_moe_w4a16(x, index, weights, gu, gs, dn, ds, gs2, ds2, block_k=64)
    wide = nf4_moe_w4a16(x, index, weights, gu, gs, dn, ds, gs2, ds2, block_k=128, block_n=128)
    plain_error = (plain - reference).abs().max().item()
    assert out.shape == x.shape and out.dtype == x.dtype
    assert (out.float() - reference).abs().max().item() <= 2 * plain_error
    assert (wide.float() - reference).abs().max().item() <= 2 * plain_error
    assert torch.equal(out, nf4_moe_w4a16(x, index, weights, gu, gs, dn, ds, gs2, ds2, block_k=64))


def test_large_routing_gives_the_rows_of_the_kernel_routing():
    from hmf.model.hybrid_zoo.models.decision.quantized_moe_kernels import route, route_large

    _, index, _ = _routed(300, 8, num_experts=16)
    kernel, large = route(index, 16, 32), route_large(index, 16, 32)
    for i in (2, 3, 4):  # each expert's first row and count, and the running total of tiles
        assert torch.equal(kernel[i], large[i])
    assert kernel[5] == large[5]
    # The same pairs in each expert's rows, in any order
    for start, count in zip(kernel[2].tolist(), kernel[3].tolist()):
        for i in (0, 1):
            assert sorted(kernel[i][start:start + count].tolist()) == sorted(large[i][start:start + count].tolist())


def test_w4a16_setting_installs_and_refuses_what_does_not_fit():
    from hmf.model.hybrid_zoo.models.decision.quantized import w4a16_nf4_experts

    gu, gs, dn, ds, _, _ = _w4a16_experts()
    module = torch.nn.Module()
    for name, value in (("gate_up_proj", gu), ("gate_up_proj_s", gs), ("down_proj", dn), ("down_proj_s", ds)):
        module.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    module.forward = lambda *args: "previous"
    with pytest.raises(ValueError, match="unknown"):
        w4a16_nf4_experts(module, {"tile": 4})
    with pytest.raises(ValueError, match="tiles"):
        w4a16_nf4_experts(module, {"block_k": 48})
    assert w4a16_nf4_experts(module, {"max_pairs": 64}) == 1
    x, index, weights = _routed(16, 8)  # 128 pairs, more than max_pairs, so the previous forward runs
    assert module.forward(x, index, weights) == "previous"
    x, index, weights = _routed(4, 8)
    with torch.no_grad():
        assert module.forward(x, index, weights).shape == x.shape
