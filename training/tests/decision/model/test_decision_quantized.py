"""
Tests for weights stored in 4 or 8 bits (models/decision/quantized.py), on tiny random Qwen4 and Qwen3.5 mixture of
experts decision models in bfloat16, and for dense projections in FP8 and NF4, with rotated inputs or without, on a
tiny random Gemma 4. Each test
quantizes a model's weights with a reference encoder written here, and compares the quantized model with the same
model whose weights are the decoded values. The tests run on a GPU if there is one, else on the CPU; the graph
runner's need a GPU and the flash_attn package, and the FP8 products a GPU of compute capability 8.9 or higher.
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
    install_quantized_weights,
    is_int8_linear,
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB_SIZE = 128
PAD = 1  # the tiny models' end-of-sequence token, which also pads
SEED = 0
GROUP = 8

QWEN4_TEXT = dict(
    vocab_size=VOCAB_SIZE, hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
    head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16, hc_count=2,
    hc_lowrank=8, ple_layer_ids=[2], ple_embed_dim=32, heads_per_ngram=2, ngram_vocab_size_base=101,
    split_ngram_parts=1, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=256,
    indexer_compress_ratio=2,
    layer_types=["linear_attention", "linear_attention", "indexed_attention", "linear_attention"],
    output_gate_type="sigmoid", eos_token_id=PAD, max_position_embeddings=512,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
)
QWEN35_TEXT = dict(
    vocab_size=VOCAB_SIZE, hidden_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
    head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
    layer_types=["linear_attention", "full_attention"], eos_token_id=PAD, max_position_embeddings=512,
)
GEMMA4_TEXT = dict(
    vocab_size=VOCAB_SIZE, hidden_size=64, intermediate_size=128, num_hidden_layers=5, num_attention_heads=4,
    num_key_value_heads=1, head_dim=16, global_head_dim=32, layer_types=["sliding_attention"] * 4 + ["full_attention"],
    sliding_window=16, num_kv_shared_layers=0, hidden_size_per_layer_input=8, vocab_size_per_layer_input=VOCAB_SIZE,
    max_position_embeddings=512, pad_token_id=0, bos_token_id=2, eos_token_id=PAD,
)
# Qwen4's int8 layers in these tests: attention, the linear-attention layers, the shared expert, and the
# hyper-connections' projections
INT8_LAYERS = (r"layers\.\d+\.(self_attn\.(q|k|v|o)_proj"
               r"|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
               r"|mlp\.shared_expert\.(gate|up|down)_proj"
               r"|(attn|mlp)_hyper_connection\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight))")
SETTINGS = {
    "nf4": {"experts_int4": GROUP},
    "nf4_s8": {"experts_int4": GROUP, "experts_int4_s8": True},
    "all": {"experts_int4": GROUP, "experts_int4_s8": True, "linear_q35": {INT8_LAYERS: "int8"}, "embed_int8": True},
}


def _text_config(family: str, **settings):
    if family == "gemma4":
        if not hasattr(transformers, "Gemma4TextConfig"):
            pytest.skip(f"transformers {transformers.__version__} has no Gemma 4")
        return transformers.Gemma4TextConfig(**GEMMA4_TEXT, **settings)
    if family == "qwen4":
        if not hasattr(transformers, "Qwen4MoeForConditionalGeneration"):
            pytest.skip(f"transformers {transformers.__version__} has no Qwen4")
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

        return Qwen4MoeTextConfig(**QWEN4_TEXT, **settings)
    if not hasattr(transformers, "Qwen3_5MoeTextConfig"):
        pytest.skip(f"transformers {transformers.__version__} has no Qwen3.5")
    return transformers.Qwen3_5MoeTextConfig(**QWEN35_TEXT, **settings)


def _model(family="qwen4", settings=None, ngram="gpu", dtype=torch.bfloat16, device=DEVICE) -> DecisionModel:
    """The tiny decision model in dtype on device, the same random weights for every call, with these settings."""
    config = DecisionConfig(text_config=_text_config(family, **(settings or {})), decision_head_dim=16,
                            decision_attention="causal" if family == "gemma4" else "bidirectional",
                            decision_ngram_device="cpu" if ngram == "cpu" and family == "qwen4" else None)
    torch.manual_seed(SEED)
    return DecisionModel(config).eval().to(device, dtype)


def _encode_nf4(weight: torch.Tensor):
    """Plain NF4 rounding of stacked weights [E, O, I], in groups of GROUP: the codes, two per byte, and the scales."""
    experts, outputs, inputs = weight.shape
    groups = weight.float().reshape(experts, outputs, inputs // GROUP, GROUP)
    scales = groups.abs().amax(-1).clamp_min(1e-8)
    levels = torch.tensor(NF4_LEVELS, device=weight.device)
    codes = ((groups / scales[..., None]).unsqueeze(-1) - levels).abs().argmin(-1).reshape(experts, outputs, inputs)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    return packed, scales.to(weight.dtype)


def _encode_scales_8bit(scales: torch.Tensor):
    """Group scales [E, O, G'] as 8-bit codes, with each row's offset and step."""
    low, high = scales.float().amin(-1, keepdim=True), scales.float().amax(-1, keepdim=True)
    step = ((high - low) / 255).clamp_min(1e-12)
    codes = ((scales.float() - low) / step).round().clamp(0, 255).to(torch.uint8)
    return codes, torch.cat((low, step), dim=-1)


def _encode_int8(weight: torch.Tensor):
    """Rows in int8, with each row's scale."""
    scales = (weight.float().abs().amax(1) / 127).clamp_min(1e-12)
    return (weight.float() / scales[:, None]).round().clamp(-127, 127).to(torch.int8), scales.to(weight.dtype)


@torch.no_grad()
def _quantized_pair(family="qwen4", setting="all", ngram="gpu"):
    """
    The model with a setting's stored weights, filled with the reference encoder's codes of the random model's
    weights, and the random model with the decoded weights in their place.
    """
    quantized, decoded = _model(family, SETTINGS[setting], ngram), _model(family, ngram=ngram)
    reference = dict(decoded.named_modules())
    for name, module in quantized.named_modules():
        target = reference[name]
        parameters = module._parameters
        if "gate_up_proj_s" in parameters:
            for weight in ("gate_up_proj", "down_proj"):
                packed, scales = _encode_nf4(getattr(target, weight))
                if weight + "_s2" in parameters:
                    codes, offset_and_step = _encode_scales_8bit(scales)
                    parameters[weight + "_s"].copy_(codes)
                    parameters[weight + "_s2"].copy_(offset_and_step)
                    # Decoded from the stored offsets and steps, which are in the model's dtype, as when it loads
                    stored = parameters[weight + "_s2"]
                    scales = (stored[..., :1] + codes.float() * stored[..., 1:]).to(torch.bfloat16)
                else:
                    parameters[weight + "_s"].copy_(scales)
                parameters[weight].copy_(packed)
                levels = torch.tensor(NF4_LEVELS, dtype=scales.dtype, device=scales.device)
                getattr(target, weight).copy_(dequantize_nf4(packed, scales, levels))
        elif "weight_s" in parameters:
            codes, scales = _encode_int8(target.weight)
            parameters["weight"].copy_(codes)
            parameters["weight_s"].copy_(scales)
            target.weight.copy_((codes.to(scales.dtype) * scales.unsqueeze(1)).to(target.weight.dtype))
    return quantized, decoded


def _batch(lengths, num_options, seed=SEED) -> dict:
    """Random right-padded prompts, each with its options just before its answer marker, last."""
    generator = torch.Generator().manual_seed(seed)
    rows, length = len(lengths), max(lengths)
    batch = {
        "input_ids": torch.full((rows, length), PAD, dtype=torch.long),
        "attention_mask": torch.zeros(rows, length, dtype=torch.long),
        "opt_idx": torch.full((rows, max(num_options)), -1, dtype=torch.long),
        "answer_idx": torch.tensor([n - 1 for n in lengths]),
    }
    for j, (n, k) in enumerate(zip(lengths, num_options)):
        batch["input_ids"][j, :n] = torch.randint(2, VOCAB_SIZE, (n,), generator=generator)
        batch["attention_mask"][j, :n] = 1
        batch["opt_idx"][j, :k] = (torch.arange(k) + n - 1 - k).clamp_min(0)
    return {name: value.to(DEVICE) for name, value in batch.items()}


@torch.no_grad()
def _log_probs(model, batch) -> torch.Tensor:
    return model(**batch).log_probs.float()


def test_nf4_codes_decode_to_their_levels_times_their_scales():
    torch.manual_seed(SEED)
    codes = torch.randint(0, 16, (3, 5, 16))
    scales = torch.rand(3, 5, 16 // GROUP, dtype=torch.bfloat16) + 0.5
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    levels = torch.tensor(NF4_LEVELS, dtype=torch.bfloat16)
    expected = (levels[codes].reshape(3, 5, -1, GROUP) * scales.unsqueeze(-1)).reshape(3, 5, 16)
    torch.testing.assert_close(dequantize_nf4(packed, scales, levels), expected, rtol=0, atol=0)


@pytest.mark.parametrize("family", ["qwen4", "qwen3_5"])
@pytest.mark.parametrize("setting", list(SETTINGS))
def test_quantized_model_answers_exactly_as_its_decoded_weights(family, setting):
    # Every expanded weight equals its decoded value bitwise, so the two models compute the same thing
    quantized, decoded = _quantized_pair(family, setting)
    batch = _batch([40, 23, 9], [3, 5, 2])
    torch.testing.assert_close(_log_probs(quantized, batch), _log_probs(decoded, batch), rtol=0, atol=0)


def test_qwen4_with_ngram_tables_in_cpu_memory_answers_as_its_decoded_weights():
    quantized, decoded = _quantized_pair("qwen4", "all", "cpu")
    batch = _batch([40, 23], [3, 2])
    torch.testing.assert_close(_log_probs(quantized, batch), _log_probs(decoded, batch), rtol=0, atol=0)


@pytest.mark.parametrize("ngram", ["gpu", "cpu"])
def test_int8_layers_expand_in_one_kernel_on_gpu_and_answer_bitwise_as_without_it(ngram, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("the kernel needs a GPU")
    pytest.importorskip("triton")
    import hmf.model.hybrid_zoo.models.decision.quantized_kernels as kernels
    import hmf.model.hybrid_zoo.models.decision.quantized as quantized

    calls = []
    original = kernels.expand_int8
    monkeypatch.setattr(kernels, "expand_int8", lambda *a: (calls.append(1), original(*a))[1])
    model, _ = _quantized_pair("qwen4", "all", ngram)
    batch = _batch([40, 23, 9], [3, 5, 2])
    got = _log_probs(model, batch)
    # Every int8 layer ran the kernel once
    assert len(calls) == sum(is_int8_linear(module) for module in model.modules())
    monkeypatch.setattr(quantized, "_triton_available", lambda: False)
    torch.testing.assert_close(got, _log_probs(model, batch), rtol=0, atol=0)
    assert len(calls) == sum(is_int8_linear(module) for module in model.modules())


def test_settings_change_exactly_the_modules_they_name():
    quantized = _model("qwen4", SETTINGS["all"])
    counts = install_quantized_weights(_model("qwen4").model, quantized.config.text_config)
    # 4 experts modules, and per layer the int8 layers the pattern names: attention (4) or linear attention (5),
    # the shared expert (3), and the two hyper-connections' projections (6)
    assert counts == {"experts_int4": 4, "experts_int4_s8": 4, "experts_nf4_fused": 0, "experts_nf4_w4a16": 0,
                      "experts_nf4_expand_kernel": 0, "linear_q35": 1 * 4 + 3 * 5 + 4 * (3 + 6),
                      "embed_int8": 1, "linear_fp8_sel": 0, "linear_int4": 0, "linear_int4_s8": 0, "linear_fp8": 0,
                      "linear_fp8_share": 0, "linear_int4_fp8": 0, "linear_rot": 0}
    for name, module in quantized.model.named_modules():
        if name.endswith(("mlp.gate", "shared_expert_gate")):
            assert module.weight.dtype == torch.bfloat16, name
    int8 = [name for name, module in quantized.model.named_modules() if is_int8_linear(module)]
    assert len(int8) == counts["linear_q35"]
    assert quantized.model.get_input_embeddings().weight.dtype == torch.int8


def test_routers_are_never_stored_in_int8():
    quantized = _model("qwen4", {"linear_q35": {r".*": "int8"}})
    for name, module in quantized.model.named_modules():
        if name.endswith(("mlp.gate", "shared_expert_gate")):
            assert not is_int8_linear(module), name


def test_model_without_settings_is_unchanged():
    model = _model("qwen4")
    assert install_quantized_weights(model.model, model.config.text_config) == {
        "experts_int4": 0, "experts_int4_s8": 0, "experts_nf4_fused": 0, "experts_nf4_w4a16": 0,
        "experts_nf4_expand_kernel": 0, "linear_q35": 0, "embed_int8": 0, "linear_fp8_sel": 0, "linear_int4": 0,
        "linear_int4_s8": 0, "linear_fp8": 0, "linear_fp8_share": 0, "linear_int4_fp8": 0, "linear_rot": 0}
    assert all(parameter.is_floating_point() for parameter in model.parameters())


def test_unsupported_settings_are_refused():
    with pytest.raises(ValueError, match="int8 only"):
        _model("qwen4", {"linear_q35": {INT8_LAYERS: "nf4"}})
    with pytest.raises(ValueError, match="needs NF4 experts"):
        _model("qwen4", {"experts_int4_s8": True})
    with pytest.raises(ValueError, match="needs NF4 experts"):
        _model("qwen4", {"experts_nf4_expand_kernel": True})
    with pytest.raises(ValueError, match="dequant_kernel must be triton"):
        _model("qwen4", {**SETTINGS["nf4"], "dequant_kernel": "torch"})


def test_dequant_kernel_triton_turns_on_the_nf4_expansion_kernel():
    # The setting's other name, which applies to whatever NF4 experts there are
    for extra in ({"dequant_kernel": "triton"}, {"experts_nf4_expand_kernel": True}):
        settings = {**SETTINGS["nf4_s8"], **extra}
        model = _model("qwen4", settings)
        experts = [m for m in model.modules() if "gate_up_proj_s" in m._parameters]
        assert experts and all(getattr(m, "nf4_expand_kernel", False) for m in experts)
    without_experts = _model("qwen4", {"dequant_kernel": "triton"}).config.text_config
    counts = install_quantized_weights(_model("qwen4").model, without_experts)
    assert counts["experts_nf4_expand_kernel"] == 0  # no NF4 experts, nothing to change


@pytest.mark.parametrize("setting", ["nf4", "nf4_s8"])
def test_nf4_experts_expanded_in_one_kernel_answer_bitwise_as_without_it(setting, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("the kernel needs a GPU")
    pytest.importorskip("triton")
    import hmf.model.hybrid_zoo.models.decision.quantized_kernels as kernels

    calls = []
    original = kernels.expand_nf4
    monkeypatch.setattr(kernels, "expand_nf4", lambda *a: (calls.append(1), original(*a))[1])
    plain, _ = _quantized_pair("qwen4", setting)
    kernel = _model("qwen4", {**SETTINGS[setting], "experts_nf4_expand_kernel": True})
    kernel.load_state_dict(plain.state_dict())  # strict: the setting adds no state_dict entry
    batch = _batch([40, 23, 9], [3, 5, 2])
    torch.testing.assert_close(_log_probs(kernel, batch), _log_probs(plain, batch), rtol=0, atol=0)
    # Every experts module expanded both of its weights with the kernel, and the plain model never did
    assert len(calls) == 2 * sum("gate_up_proj_s" in m._parameters for m in kernel.modules())


def test_saved_quantized_model_reloads_its_stored_weights_and_answers_as_its_decoded_weights(tmp_path):
    # Both models are reloaded with from_pretrained, which keeps some buffers (the rotary embedding's) in float32 where
    # casting a built model to bfloat16 does not, so that the two are built the same way
    from transformers import AutoModel

    quantized, decoded = _quantized_pair("qwen4", "all")
    quantized.save_pretrained(tmp_path / "quantized")
    decoded.save_pretrained(tmp_path / "decoded")
    def load(name):
        return AutoModel.from_pretrained(tmp_path / name, dtype=torch.bfloat16).to(DEVICE).eval()

    reloaded, reference = load("quantized"), load("decoded")
    saved = quantized.state_dict()
    # The codes reload in their own types, and the scales with the same values
    for name, tensor in reloaded.state_dict().items():
        if not tensor.is_floating_point():
            assert tensor.dtype == saved[name].dtype, name
        if not tensor.is_floating_point() or name.endswith(("_s", "_s2", "weight_s")):
            torch.testing.assert_close(tensor.to(saved[name].dtype), saved[name], rtol=0, atol=0, msg=name)
    batch = _batch([40, 23], [3, 2])
    torch.testing.assert_close(_log_probs(reloaded, batch), _log_probs(reference, batch), rtol=0, atol=0)


def test_hyper_connections_with_int8_projections_are_compiled(monkeypatch):
    import torch.utils._triton

    from hmf.model.hybrid_zoo.models.decision.hyper_connections import compile_hyper_connections

    monkeypatch.setattr(torch.utils._triton, "has_triton", lambda: True)
    quantized, _ = _quantized_pair("qwen4", "all")
    # The layers' two hyper-connections each have int8 projections, and the final one, which mixes the streams after
    # the last layer and which the pattern does not name, has plain ones
    names = compile_hyper_connections(quantized)
    assert len(names) == 2 * 4 + 1 and sum(name.endswith("hyper_connection_mixer") for name in names) == 1


@pytest.mark.parametrize("ngram", ["gpu", "cpu"])
def test_quantized_qwen4_with_compiled_hyper_connections_answers_as_eager(ngram):
    from hmf.model.hybrid_zoo.models.decision.hyper_connections import compile_hyper_connections

    if not torch.cuda.is_available():
        pytest.skip("compiling the hyper-connections for a GPU needs a GPU")
    pytest.importorskip("triton")
    eager, _ = _quantized_pair("qwen4", "all", ngram)
    compiled, _ = _quantized_pair("qwen4", "all", ngram)
    assert len(compile_hyper_connections(compiled)) == 2 * 4 + 1
    for lengths, num_options in (([40], [3]), ([50, 23, 9], [3, 5, 2]), ([300, 37], [4, 2])):
        batch = _batch(lengths, num_options)
        torch.testing.assert_close(_log_probs(compiled, batch), _log_probs(eager, batch), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled_hyper_connections"])
@pytest.mark.parametrize("ngram", ["gpu", "cpu"])
def test_graph_runner_records_a_quantized_qwen4(ngram, compiled):
    from hmf.eval.decision.graphs import DecisionGraphRunner
    from hmf.model.hybrid_zoo.models.decision.hyper_connections import compile_hyper_connections

    if not torch.cuda.is_available():
        pytest.skip("CUDA graphs need a GPU")
    pytest.importorskip("flash_attn")
    quantized, decoded = _quantized_pair("qwen4", "all", ngram)
    if compiled:
        pytest.importorskip("triton")
        compile_hyper_connections(quantized)
    runner = DecisionGraphRunner(quantized, PAD, length_multiple=16)
    batch = _batch([50, 23, 9], [3, 5, 2], seed=1)
    prompts = ([row[: int(n)].tolist() for row, n in zip(batch["input_ids"], batch["attention_mask"].sum(-1))],
               [row[row >= 0].tolist() for row in batch["opt_idx"]], batch["answer_idx"].tolist())
    answers = runner(*prompts)
    assert len(runner.graphs) == 1
    expected = _log_probs(decoded, batch)
    for j, row in enumerate(answers):
        torch.testing.assert_close(torch.tensor(row), expected[j, : len(row)].cpu(), rtol=2e-2, atol=2e-2)
    entry = next(iter(runner.graphs.values()))
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        entry.graph.replay()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert runner(*prompts) == answers


# Dense projections in FP8, on a tiny Gemma 4


needs_fp8 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="FP8 products need a GPU of compute capability 8.9 or higher",
)


def _encode_fp8(weight: torch.Tensor):
    """Rows in float8 e4m3, as uint8 bits, with each row's scale, and the weight they decode to."""
    scales = (weight.float().abs().amax(1) / 448.0).clamp_min(1e-12).to(weight.dtype)
    codes = (weight.float() / scales.float()[:, None]).to(torch.float8_e4m3fn)
    return codes.view(torch.uint8), scales, (codes.float() * scales.float()[:, None]).to(weight.dtype)


@torch.no_grad()
def _fp8_pair(settings):
    """The tiny Gemma 4 with FP8 projections, filled with the encoded weights, and the same model with them decoded."""
    quantized, decoded = _model("gemma4", settings), _model("gemma4")
    reference = dict(decoded.named_modules())
    for name, module in quantized.named_modules():
        if isinstance(module, nn.Linear) and module.weight.dtype == torch.uint8:
            codes, scales, weight = _encode_fp8(reference[name].weight)
            module.weight.copy_(codes)
            module.weight_s.copy_(scales)
            reference[name].weight.copy_(weight)
    return quantized, decoded


def _fp8_projections(model) -> list:
    return [name for name, module in model.model.named_modules()
            if isinstance(module, nn.Linear) and module.weight.dtype == torch.uint8]


def test_fp8_settings_change_exactly_the_projections_they_name():
    # Layer 1 whole, and layer 3's down_proj, then every other projection with linear_fp8
    selected = _model("gemma4", {"linear_fp8_sel": ["1", "3.down_proj"]})
    names = _fp8_projections(selected)
    assert len(names) == 7 + 1 and all(".1." in n or n.endswith("3.mlp.down_proj") for n in names)
    every = _model("gemma4", {"linear_fp8": True})
    assert len(_fp8_projections(every)) == 5 * 7
    counts = install_quantized_weights(_model("gemma4").model, every.config.text_config)
    assert counts["linear_fp8"] == 35 and counts["linear_fp8_sel"] == counts["linear_fp8_share"] == 0
    shared = _model("gemma4", {"linear_fp8": True, "linear_fp8_share": True})
    inputs = {id(getattr(m, "fp8_shared_input", None)) for m in shared.modules() if isinstance(m, nn.Linear)
              and m.weight.dtype == torch.uint8}
    assert len(inputs) == 1 and None not in inputs  # one slot for the whole model


@pytest.mark.parametrize("entry", ["x", "1.lm_head", "1.down"])
def test_fp8_selection_refuses_what_it_does_not_name(entry):
    with pytest.raises(ValueError, match="linear_fp8_sel"):
        _model("gemma4", {"linear_fp8_sel": [entry]})


@needs_fp8
def test_fp8_model_answers_close_to_its_decoded_weights():
    quantized, decoded = _fp8_pair({"linear_fp8": True})
    batch = _batch([40, 23, 9], [3, 5, 2])
    # Rows with fewer options than the batch's widest have -inf for the missing ones, in both models alike, and the
    # tolerance is for the inputs' rounding to FP8
    torch.testing.assert_close(_log_probs(quantized, batch), _log_probs(decoded, batch), rtol=0, atol=0.2)


@needs_fp8
def test_shared_fp8_inputs_are_converted_once_with_the_same_bits(monkeypatch):
    import hmf.model.hybrid_zoo.models.decision.quantized as quantized_module

    plain, _ = _fp8_pair({"linear_fp8": True})
    shared = _model("gemma4", {"linear_fp8": True, "linear_fp8_share": True})
    shared.load_state_dict(plain.state_dict())  # strict: sharing adds no state_dict entry
    batch = _batch([40, 23], [3, 2])
    expected = _log_probs(plain, batch)
    calls = []
    compiled = quantized_module._compiled_fp8_quantize_rows

    def counted():
        convert = compiled()
        return lambda x: (calls.append(1), convert(x))[1]

    monkeypatch.setattr(quantized_module, "_compiled_fp8_quantize_rows", counted)
    torch.testing.assert_close(_log_probs(shared, batch), expected, rtol=0, atol=0)
    # Per layer, q, k, and v share one conversion, o another, gate and up one more, and down its own
    assert len(calls) == 5 * 4


# Dense projections in NF4, on a tiny Gemma 4


NF4_PROJECTIONS = {"plain": {"linear_int4": GROUP}, "s8": {"linear_int4": GROUP, "linear_int4_s8": "a8"}}


def _encode_nf4_projection(weight: torch.Tensor, eight_bit: bool):
    """
    A projection's weight [O, I] in NF4 (_encode_nf4), with its scales in 8 bits if eight_bit, as the checkpoint
    stores them, and the weights they decode to: in bfloat16 without FP8, and as FP8 codes with their row scales.
    """
    packed, scales = (tensor[0] for tensor in _encode_nf4(weight.unsqueeze(0)))
    stored = {"weight": packed, "weight_s": scales}
    if eight_bit:
        codes, offset_and_step = _encode_scales_8bit(scales)
        stored = {"weight": packed, "weight_s": codes, "weight_s2": offset_and_step.view(torch.int32)}
        scales = (offset_and_step[:, :1].double() + codes.double() * offset_and_step[:, 1:].double()).float()
    levels = torch.tensor(NF4_LEVELS, device=weight.device)
    indices = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.shape[0], -1).long()
    scales = scales.repeat_interleave(indices.shape[1] // scales.shape[1], 1)
    # Without FP8, float32 levels times the decoded float32 scales, or bfloat16 levels times bfloat16 scales
    if eight_bit:
        bf16 = (levels[indices] * scales).to(torch.bfloat16)
    else:
        bf16 = levels.to(torch.bfloat16)[indices] * scales
    # For FP8, always from float32 levels
    weights = (levels[indices] * scales.float()).to(torch.bfloat16).float()
    row_scales = (weights.abs().amax(1) / 448.0).clamp_min(1e-12).to(torch.bfloat16)
    fp8 = (weights * (1.0 / row_scales.float())[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return stored, bf16, (fp8.view(torch.uint8), row_scales)


@torch.no_grad()
def _nf4_model(settings):
    """
    The tiny Gemma 4 with these settings, its NF4 projections filled with the encoded weights of the random model,
    and their FP8 ones with _encode_fp8's, and for each NF4 projection by name, its decoded weights
    (_encode_nf4_projection).
    """
    model, reference = _model("gemma4", settings), dict(_model("gemma4").named_modules())
    decoded = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.weight.dtype == torch.uint8:
            if module.weight_s.dim() == 1:
                codes, scales, _ = _encode_fp8(reference[name].weight)
                module.weight.copy_(codes)
                module.weight_s.copy_(scales)
                continue
            stored, bf16, fp8 = _encode_nf4_projection(reference[name].weight, "weight_s2" in module._parameters)
            for key, value in stored.items():
                module._parameters[key].copy_(value)
            decoded[name] = bf16, fp8
    return model, decoded


def test_nf4_projection_settings_change_exactly_the_projections_they_name():
    settings = {"linear_fp8_sel": ["1"], **NF4_PROJECTIONS["s8"], "linear_fp8": True, "linear_int4_fp8": True}
    model = _model("gemma4", settings)
    counts = install_quantized_weights(_model("gemma4").model, model.config.text_config)
    # Layer 1 stays in FP8, and the other 4 layers' 7 projections are in NF4, which linear_fp8 then leaves
    assert (counts["linear_fp8_sel"], counts["linear_int4"], counts["linear_int4_s8"], counts["linear_fp8"],
            counts["linear_int4_fp8"]) == (7, 28, 28, 0, 28)
    for name, module in model.model.named_modules():
        if not (isinstance(module, nn.Linear) and module.weight.dtype == torch.uint8):
            continue
        outputs, inputs = module.out_features, module.in_features
        if ".1." in name:
            assert module.weight.shape == (outputs, inputs) and module.weight_s.shape == (outputs,), name
            continue
        assert module.weight.shape == (outputs, inputs // 2), name
        assert module.weight_s.dtype == torch.uint8 and module.weight_s.shape == (outputs, inputs // GROUP), name
        assert module.weight_s2.dtype == torch.int32 and module.weight_s2.shape == (outputs, 2), name
    plain = _model("gemma4", NF4_PROJECTIONS["plain"])
    scales = [m.weight_s for m in plain.modules() if isinstance(m, nn.Linear) and m.weight.dtype == torch.uint8]
    assert len(scales) == 35 and all(s.dtype == torch.bfloat16 for s in scales)


def test_nf4_projection_settings_are_refused_where_they_do_not_apply():
    with pytest.raises(ValueError, match="a8 or u8"):
        _model("gemma4", {"linear_int4": GROUP, "linear_int4_s8": "b8"})
    with pytest.raises(ValueError, match="needs NF4 projections"):
        _model("gemma4", {"linear_int4_s8": "a8"})
    with pytest.raises(ValueError, match="needs NF4 projections"):
        _model("gemma4", {"linear_int4_fp8": True})
    for group in (3, 48):  # odd, and not dividing 64 inputs
        with pytest.raises(ValueError, match="does not fit"):
            _model("gemma4", {"linear_int4": group})


@pytest.mark.parametrize("form", list(NF4_PROJECTIONS))
def test_nf4_projections_answer_exactly_as_their_decoded_weights(form):
    quantized, decoded = _nf4_model(NF4_PROJECTIONS[form])
    reference = _model("gemma4")
    modules = dict(reference.named_modules())
    with torch.no_grad():
        for name, (bf16, _) in decoded.items():
            modules[name].weight.copy_(bf16)
    batch = _batch([40, 23, 9], [3, 5, 2])
    torch.testing.assert_close(_log_probs(quantized, batch), _log_probs(reference, batch), rtol=0, atol=0)


@needs_fp8
@pytest.mark.parametrize("share", [False, True], ids=["own_inputs", "shared_inputs"])
@pytest.mark.parametrize("form", list(NF4_PROJECTIONS))
def test_nf4_projections_in_fp8_answer_bitwise_as_fp8_projections_of_their_codes(form, share, monkeypatch):
    # Layer 1 stays in FP8 with its own codes, and every NF4 projection's FP8 weight and row scales are what the
    # reference computes from its codes, so a model with plain FP8 projections of those gives the same bits
    import hmf.model.hybrid_zoo.models.decision.quantized as quantized_module

    sharing = {"linear_fp8_share": True} if share else {}
    quantized, decoded = _nf4_model({"linear_fp8_sel": ["1"], **NF4_PROJECTIONS[form], "linear_int4_fp8": True,
                                     **sharing})
    reference = _model("gemma4", {"linear_fp8": True, **sharing})
    modules = dict(reference.named_modules())
    with torch.no_grad():
        for name, module in quantized.named_modules():
            if isinstance(module, nn.Linear) and module.weight.dtype == torch.uint8:
                codes, scales = decoded[name][1] if name in decoded else (module.weight, module.weight_s)
                modules[name].weight.copy_(codes)
                modules[name].weight_s.copy_(scales)
    batch = _batch([40, 23, 9], [3, 5, 2])
    expected = _log_probs(reference, batch)
    calls = []
    compiled = quantized_module._compiled_fp8_quantize_rows

    def counted():
        convert = compiled()
        return lambda x: (calls.append(1), convert(x))[1]

    monkeypatch.setattr(quantized_module, "_compiled_fp8_quantize_rows", counted)
    torch.testing.assert_close(_log_probs(quantized, batch), expected, rtol=0, atol=0)
    # With shared inputs, per layer, q, k, and v share one conversion, o another, gate and up one more, and down its
    # own; without, each of the 7 projections converts its own
    assert len(calls) == 5 * (4 if share else 7)


@needs_fp8
def test_nf4_fp8_row_scales_are_computed_once(monkeypatch):
    import hmf.model.hybrid_zoo.models.decision.quantized as quantized_module

    quantized, decoded = _nf4_model({**NF4_PROJECTIONS["s8"], "linear_int4_fp8": True})
    calls = []
    rows = quantized_module._nf4_linear_rows
    monkeypatch.setattr(quantized_module, "_nf4_linear_rows", lambda *a: (calls.append(1), rows(*a))[1])
    batch = _batch([40, 23], [3, 2])
    first = _log_probs(quantized, batch)
    # One step of NF4_EXPANSION_ROWS rows for each of the 35 projections, at the first forward only
    assert len(calls) == 35
    torch.testing.assert_close(_log_probs(quantized, batch), first, rtol=0, atol=0)
    assert len(calls) == 35
    modules = dict(quantized.named_modules())
    for name, (_, (_, row_scales)) in decoded.items():
        torch.testing.assert_close(modules[name].fp8_row_scales[0][0], row_scales.float(), rtol=0, atol=0)


# Rotated inputs of dense projections, on a tiny Gemma 4


ROTATION_BLOCK = 16


def _rotated(model) -> dict:
    return {name: module for name, module in model.model.named_modules() if "rot_d" in module._parameters}


@torch.no_grad()
def _rotated_pair():
    """
    The tiny Gemma 4 in float32 on the CPU with rotated inputs, each group of rotated projections with random signs
    (one group shares its rotated input, so its projections store the same signs) and each weight W stored as
    W diag(signs) H, from float64, and the same model without rotation. In bfloat16, the rotated
    weights' and inputs' rounding would change the answers more than the rotation's checks should allow, and a GPU
    may multiply float32 in TF32.
    """
    from hmf.model.hybrid_zoo.models.decision.quantized import hadamard

    rotated = _model("gemma4", {"linear_rot": ROTATION_BLOCK}, dtype=torch.float32, device="cpu")
    plain = _model("gemma4", dtype=torch.float32, device="cpu")
    # Every weight but the signs from the plain model, whatever the weights' initialization drew
    missing, unexpected = rotated.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(name.endswith(".rot_d") for name in missing)
    reference = dict(plain.model.named_modules())
    generator = torch.Generator().manual_seed(SEED)
    matrix = hadamard(ROTATION_BLOCK, torch.empty(0, dtype=torch.float64))
    group_signs = {}
    for name, module in _rotated(rotated).items():
        weight = reference[name].weight.double()
        outputs, inputs = weight.shape
        if module.rotation_group not in group_signs:
            group_signs[module.rotation_group] = (torch.randint(0, 2, (inputs,), generator=generator) * 2 - 1).double()
        signs = group_signs[module.rotation_group]
        stored = (weight * signs).reshape(outputs, inputs // ROTATION_BLOCK, ROTATION_BLOCK) @ matrix
        module.weight.copy_(stored.reshape(outputs, inputs))
        module.rot_d.copy_(signs)
    return rotated, plain


def test_rotation_settings_change_exactly_the_projections_they_name():
    model = _model("gemma4", {"linear_rot": ROTATION_BLOCK})
    names = sorted(_rotated(model))
    # q, k, v, gate, up, and down on every layer, and o only on layer 4, the one full-attention layer
    assert len(names) == 5 * 6 + 1
    assert [n for n in names if n.endswith("o_proj")] == ["layers.4.self_attn.o_proj"]
    for name, module in _rotated(model).items():
        assert module.rot_d.dtype == torch.bfloat16 and module.rot_d.shape == (module.in_features,), name
    counts = install_quantized_weights(_model("gemma4").model, model.config.text_config)
    assert counts["linear_rot"] == 31


def test_rotation_settings_are_refused_where_they_do_not_apply():
    with pytest.raises(ValueError, match="power of 2"):
        _model("gemma4", {"linear_rot": 12})
    with pytest.raises(ValueError, match="do not fit"):
        _model("gemma4", {"linear_rot": 128})  # wider than the 64 inputs of q
    with pytest.raises(ValueError, match="must be triton"):
        _model("gemma4", {"linear_rot": ROTATION_BLOCK, "linear_rot_kernel": "cuda"})
    with pytest.raises(ValueError, match="needs rotated inputs"):
        _model("gemma4", {"linear_rot_kernel": "triton"})
    with pytest.raises(ValueError, match="needs shared FP8 inputs"):
        _model("gemma4", {"linear_fp8": True, "linear_rot": ROTATION_BLOCK, "linear_rot_kernel": "triton"})
    with pytest.raises(ValueError, match="multiply in FP8"):
        _model("gemma4", {"linear_rot": ROTATION_BLOCK, "linear_rot_kernel": "triton"})


def test_rotation_keeps_norms_and_is_undone_by_rotating_again():
    from hmf.model.hybrid_zoo.models.decision.quantized import rotate

    torch.manual_seed(SEED)
    x = torch.randn(3, 5, 64, dtype=torch.float64)
    signs = (torch.randint(0, 2, (64,)) * 2 - 1).double()
    torch.testing.assert_close(rotate(rotate(x, signs, ROTATION_BLOCK), torch.ones(64, dtype=torch.float64),
                                      ROTATION_BLOCK) * signs, x)
    torch.testing.assert_close(rotate(x, signs, ROTATION_BLOCK).norm(dim=-1), x.norm(dim=-1))


def test_rotated_model_answers_as_its_unrotated_weights(monkeypatch):
    import hmf.model.hybrid_zoo.models.decision.quantized as quantized_module

    rotated, plain = _rotated_pair()
    # Each rotated projection alone gives its unrotated product
    reference = dict(plain.model.named_modules())
    torch.manual_seed(SEED)
    with torch.no_grad():
        for name, module in _rotated(rotated).items():
            x = torch.randn(2, 7, module.in_features)
            torch.testing.assert_close(module(x), reference[name](x), rtol=0, atol=1e-5,
                                       msg=lambda message, name=name: f"{name}: {message}")
    batch = {key: value.cpu() for key, value in _batch([40, 23, 9], [3, 5, 2]).items()}
    expected = _log_probs(plain, batch)
    calls = []
    rotate = quantized_module.rotate
    monkeypatch.setattr(quantized_module, "rotate", lambda *a: (calls.append(1), rotate(*a))[1])
    # Within float32 rounding
    torch.testing.assert_close(_log_probs(rotated, batch), expected, rtol=0, atol=1e-4)
    # Per layer, q, k, and v share one rotation, gate and up another, and down its own, and o on layer 4 one more
    assert len(calls) == 5 * 3 + 1


@needs_fp8
@pytest.mark.parametrize("form", ["fp8", "nf4"])
def test_rotation_kernel_answers_as_torch_rotation_within_rounding(form, monkeypatch):
    pytest.importorskip("triton")
    import hmf.model.hybrid_zoo.models.decision.quantized as quantized_module
    import hmf.model.hybrid_zoo.models.decision.quantized_kernels as kernels

    stored = {"linear_fp8": True} if form == "fp8" else {**NF4_PROJECTIONS["s8"], "linear_int4_fp8": True}
    settings = {**stored, "linear_fp8_share": True, "linear_rot": ROTATION_BLOCK}
    torch_rotation, _ = _nf4_model(settings)
    generator = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        group_signs = {}
        for module in _rotated(torch_rotation).values():
            group = module.rotation_group
            if group not in group_signs:
                group_signs[group] = torch.randint(0, 2, module.rot_d.shape, generator=generator) * 2 - 1
            module.rot_d.copy_(group_signs[group])
    kernel = _model("gemma4", {**settings, "linear_rot_kernel": "triton"})
    kernel.load_state_dict(torch_rotation.state_dict())  # strict: the kernel adds no state_dict entry
    batch = _batch([40, 23, 9], [3, 5, 2])
    expected = _log_probs(torch_rotation, batch)
    calls, conversions = [], []
    original = kernels.rotate_to_fp8
    monkeypatch.setattr(kernels, "rotate_to_fp8", lambda *a: (calls.append(1), original(*a))[1])
    compiled = quantized_module._compiled_fp8_quantize_rows

    def counted():
        convert = compiled()
        return lambda x: (conversions.append(1), convert(x))[1]

    monkeypatch.setattr(quantized_module, "_compiled_fp8_quantize_rows", counted)
    torch.testing.assert_close(_log_probs(kernel, batch), expected, rtol=0, atol=0.1)
    # The kernel converts each group's rotated input once, and only o on the 4 sliding layers converts its own input
    assert len(calls) == 5 * 3 + 1 and len(conversions) == 4
