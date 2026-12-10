"""
Tests for compiling a decision model's hyper-connections for inference (models/decision/hyper_connections.py), on a
tiny random Qwen4 text decoder, with its n-gram tables on the GPU and in CPU memory, and with the hyper-connections'
projections as plain linear layers or stored in int8 (linear_q35). The checks of what the compiled function computes
and of which models are changed run on the CPU. The others need a GPU and Triton, which
torch.compile uses for its GPU kernels, and the graph runner's need the flash_attn package too.
"""

import pytest
import torch
import transformers

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers decision models
from hmf.model.hybrid_zoo.models.decision import hyper_connections
from hmf.model.hybrid_zoo.models.decision.configuration_decision import DecisionConfig
from hmf.model.hybrid_zoo.models.decision.hyper_connections import (
    PROJECTIONS,
    compile_hyper_connections,
    gated_residual,
    is_hyper_connection,
    projection_weight,
)
from hmf.model.hybrid_zoo.models.decision.modeling_decision import DecisionModel
from hmf.model.hybrid_zoo.models.decision.quantized import int8_linears, is_int8_linear


pytestmark = pytest.mark.skipif(
    not hasattr(transformers, "Qwen4MoeForConditionalGeneration"),
    reason=f"transformers {transformers.__version__} has no Qwen4",
)

VOCAB_SIZE = 128
PAD = 1  # the tiny model's end-of-sequence token, which also pads
SEED = 0
LAYERS = 4

TEXT = dict(
    vocab_size=VOCAB_SIZE, hidden_size=64, num_hidden_layers=LAYERS, num_attention_heads=2, num_key_value_heads=1,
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
# Two hyper-connections in every layer, and the one that mixes the streams after the last layer
HYPER_CONNECTIONS = 2 * LAYERS + 1
# The projections of every hyper-connection, three in each layer's and two in the final one, which injects nothing
INT8_PROJECTIONS = r".*\.(" + "|".join(PROJECTIONS) + ")"


def _config(ngram="gpu", attention="bidirectional") -> DecisionConfig:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    return DecisionConfig(text_config=Qwen4MoeTextConfig(**TEXT), decision_head_dim=16, decision_attention=attention,
                          decision_ngram_device="cpu" if ngram == "cpu" else None)


def _with_int8_projections(model: DecisionModel) -> DecisionModel:
    """
    The model with its hyper-connections' projections stored in int8 (linear_q35), with codes and row scales encoded
    from their weights.
    """
    weights = {name: module.weight.detach().clone() for name, module in model.named_modules()
               if name.endswith(PROJECTIONS)}
    assert int8_linears(model, {INT8_PROJECTIONS: "int8"}) == len(weights) == 3 * 2 * LAYERS + 2
    with torch.no_grad():
        for name, module in model.named_modules():
            if name in weights:
                scales = (weights[name].float().abs().amax(1) / 127).clamp_min(1e-12)
                module.weight.copy_((weights[name].float() / scales[:, None]).round().clamp(-127, 127))
                module.weight_s.copy_(scales)
    return model


def _cpu_model(ngram="gpu", dtype=torch.float32, int8=False) -> DecisionModel:
    torch.manual_seed(SEED)
    model = DecisionModel(_config(ngram)).eval().to(dtype)
    return _with_int8_projections(model) if int8 else model


def _needs_triton() -> None:
    if not torch.cuda.is_available():
        pytest.skip("compiling the hyper-connections for a GPU needs a GPU")
    pytest.importorskip("triton")


def _model(ngram="gpu", int8=False) -> DecisionModel:
    """The tiny decision model in bfloat16 on the GPU, the same weights for every call."""
    _needs_triton()
    torch.manual_seed(SEED)
    model = DecisionModel(_config(ngram)).eval().to("cuda", torch.bfloat16)
    return _with_int8_projections(model) if int8 else model


@pytest.fixture(params=["gpu", "cpu"])
def ngram(request) -> str:
    """Where the n-gram embedding tables are kept."""
    return request.param


@pytest.fixture(params=[False, True], ids=["plain", "int8"])
def int8(request) -> bool:
    """Whether the hyper-connections' projections are stored in int8."""
    return request.param


@pytest.fixture
def triton_available(monkeypatch):
    """Makes the checks report Triton as available, for the tests that compile nothing."""
    import torch.utils._triton

    monkeypatch.setattr(torch.utils._triton, "has_triton", lambda: True)


def _hyper_connections(model) -> list:
    return [module for module in model.modules() if is_hyper_connection(module)]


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
    return {name: value.cuda() for name, value in batch.items()}


@torch.no_grad()
def _answers(model, batch) -> list:
    """Each row's log-probabilities over its own options."""
    log_probs = model(**batch).log_probs.float().cpu()
    counts = (batch["opt_idx"] >= 0).sum(-1).tolist()
    return [log_probs[j, :k] for j, k in enumerate(counts)]


def _close(got, expected, tol=2e-2) -> None:
    assert len(got) == len(expected)
    for x, y in zip(got, expected):
        torch.testing.assert_close(torch.as_tensor(x), torch.as_tensor(y), rtol=tol, atol=tol)


@pytest.mark.parametrize("final", [False, True])
def test_gated_residual_computes_what_transformers_forward_computes(final, int8):
    # A layer's hyper-connection returns the mixed input, the streams, and the injection weights, and the final one,
    # without injection weights, the mixed input only. Int8 projections pass their weights expanded as their own
    # forward expands them, so the function computes the same values
    module = _hyper_connections(_cpu_model(int8=int8))[-1 if final else 0]
    assert (module.block_inject_weight is None) == final
    assert all(is_int8_linear(getattr(module, name)) == int8 for name in PROJECTIONS
               if getattr(module, name) is not None)
    streams = torch.randn(3, 17, module.hc_count * module.hidden_size)
    norm = module.hc_norm
    with torch.no_grad():
        expected = module(streams)
        weights = [projection_weight(getattr(module, name), streams.dtype) for name in PROJECTIONS]
        got = gated_residual(streams, norm.weight, norm.eps, norm.group_size, *weights, module.hc_count)
    if final:
        got, expected = (got,), (expected,)
    for x, y in zip(got, expected):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_qwen4_hyper_connections_are_recognized_by_their_parts():
    # If a version of transformers changes Qwen4's hyper-connections, so that none is recognized, compiling them would
    # quietly do nothing, so this test fails instead
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

    found = _hyper_connections(_cpu_model())
    assert len(found) == HYPER_CONNECTIONS
    assert all(type(module) is Qwen4MoeTextGatedResidual for module in found)
    assert sum(module.block_inject_weight is None for module in found) == 1


def test_every_hyper_connection_is_compiled_once(triton_available, int8):
    model = _cpu_model(int8=int8)
    names = compile_hyper_connections(model)
    assert len(names) == HYPER_CONNECTIONS
    assert all(vars(module)["forward"].compiled_hyper_connection for module in _hyper_connections(model))
    forwards = [vars(module)["forward"] for module in _hyper_connections(model)]
    # Compiling again changes nothing more
    assert compile_hyper_connections(model) == names
    assert [vars(module)["forward"] for module in _hyper_connections(model)] == forwards


def test_model_without_hyper_connections_is_left_as_it_is():
    torch.manual_seed(SEED)
    qwen3 = DecisionModel(DecisionConfig(text_config=transformers.Qwen3Config(
        vocab_size=VOCAB_SIZE, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16), decision_head_dim=16)).eval()
    forwards = [vars(module).get("forward") for module in qwen3.modules()]
    assert compile_hyper_connections(qwen3) == []
    assert [vars(module).get("forward") for module in qwen3.modules()] == forwards


def test_model_in_training_mode_is_refused():
    with pytest.raises(ValueError, match="inference only"):
        compile_hyper_connections(_cpu_model().train())


def test_compiling_needs_triton(monkeypatch):
    import torch.utils._triton

    monkeypatch.setattr(torch.utils._triton, "has_triton", lambda: False)
    with pytest.raises(ValueError, match="needs Triton"):
        compile_hyper_connections(_cpu_model())


def test_hyper_connection_in_training_mode_runs_its_own_forward(triton_available, monkeypatch):
    model = _cpu_model()
    compile_hyper_connections(model)

    def refuse():
        raise AssertionError("the compiled function ran in training mode")

    monkeypatch.setattr(hyper_connections, "_compiled_gated_residual", refuse)
    model.train()
    for module in _hyper_connections(model):
        module(torch.randn(2, 5, module.hc_count * module.hidden_size))


class OtherLinear(torch.nn.Linear):
    """A linear layer of another class, as a quantized model's may be."""


@pytest.mark.parametrize("other", ["other_class", "int8_with_bias", "int8_with_other_forward"])
def test_hyper_connection_with_other_projections_keeps_its_forward(triton_available, other):
    model = _cpu_model()
    first = _hyper_connections(model)[0]
    down = first.input_mix_weight_down
    if other == "other_class":
        first.input_mix_weight_down = OtherLinear(down.in_features, down.out_features, bias=False)
    else:
        first.input_mix_weight_down = torch.nn.Linear(down.in_features, down.out_features,
                                                      bias=other == "int8_with_bias")
        assert int8_linears(first, {"input_mix_weight_down": "int8"}) == 1
        if other == "int8_with_other_forward":
            first.input_mix_weight_down.forward = lambda x: x
    names = compile_hyper_connections(model)
    assert len(names) == HYPER_CONNECTIONS - 1
    assert "forward" not in vars(first)


def test_compiled_model_answers_as_eager(ngram, int8):
    eager, compiled = _model(ngram, int8), _model(ngram, int8)
    compile_hyper_connections(compiled)
    for lengths, num_options in (([40], [3]), ([50, 23, 9], [3, 5, 2]), ([300, 37], [4, 2])):
        batch = _batch(lengths, num_options)
        _close(_answers(compiled, batch), _answers(eager, batch))


def test_compiled_hyper_connection_matches_its_own_forward_closely(int8):
    model = _model(int8=int8)
    module = _hyper_connections(model)[0]
    streams = torch.randn(4, 33, module.hc_count * module.hidden_size, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        expected = module(streams)
        compile_hyper_connections(model)
        got = module(streams)
    for x, y in zip(got, expected):
        torch.testing.assert_close(x.float(), y.float(), rtol=2e-2, atol=2e-2)


def test_one_compile_covers_every_batch_size_length_and_projection_kind(monkeypatch):
    from torch._dynamo.testing import CompileCounterWithBackend

    _needs_triton()
    # The compiles of earlier tests would count toward torch.compile's limit for the function
    torch._dynamo.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(gated_residual, fullgraph=True, backend=counter)
    monkeypatch.setattr(hyper_connections, "_compiled_gated_residual", lambda: compiled)
    shapes = [([40], [3]), ([50, 23], [3, 2]), ([90, 12, 7], [4, 2, 2]), ([120, 64, 33, 20], [2, 2, 3, 3]),
              ([17], [2]), ([200, 100], [3, 3])]
    for int8 in (False, True):
        model = _model(int8=int8)
        compile_hyper_connections(model)
        for lengths, num_options in shapes:
            _answers(model, _batch(lengths, num_options))
    # A function is compiled for the layers' hyper-connections and one for the final one, which returns less, and
    # batch size 1 may add some, since compiling fixes dimensions of size 1. The model with int8 projections reuses
    # them. One compile per shape and model would make twenty-four
    assert counter.frame_count <= 6


def test_graph_runner_records_the_compiled_hyper_connections(ngram, int8):
    from hmf.eval.decision.graphs import DecisionGraphRunner

    pytest.importorskip("flash_attn")
    eager, compiled = _model(ngram, int8), _model(ngram, int8)
    compile_hyper_connections(compiled)
    runner = DecisionGraphRunner(compiled, PAD, length_multiple=16)
    batch = _batch([50, 23, 9], [3, 5, 2], seed=1)
    prompts = ([row[: int(n)].tolist() for row, n in zip(batch["input_ids"], batch["attention_mask"].sum(-1))],
               [row[row >= 0].tolist() for row in batch["opt_idx"]], batch["answer_idx"].tolist())
    answers = runner(*prompts)
    assert len(runner.graphs) == 1
    _close(answers, _answers(eager, batch))
    entry = next(iter(runner.graphs.values()))
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        entry.graph.replay()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert runner(*prompts) == answers


def test_predictor_with_compiled_hyper_connections_answers_as_eager_predictor(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from hmf.eval.decision.predictor import DecisionPredictor

    _needs_triton()
    vocab = {"[UNK]": 0, "[PAD]": PAD, **{f"tok{i}": i + 2 for i in range(40)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]").save_pretrained(tmp_path)
    _cpu_model().save_pretrained(tmp_path)
    rows = [{"kind": "choice", "state": " ".join(f"tok{(i + k) % 40}" for k in range(5 + 7 * i)),
             "instructions": "tok1 ?", "options": [[f"tok{(i + k) % 40}", None] for k in range(2 + i % 3)]}
            for i in range(6)]
    compiled = DecisionPredictor(str(tmp_path), device="cuda", calibration=None, compile_hyper_connections=True)
    plain = DecisionPredictor(str(tmp_path), device="cuda", calibration=None)
    found = _hyper_connections(compiled.model.model)
    assert len(found) == HYPER_CONNECTIONS
    assert all(vars(module)["forward"].compiled_hyper_connection for module in found)
    assert all("forward" not in vars(module) for module in _hyper_connections(plain.model.model))
    _close(compiled.log_probs(rows), plain.log_probs(rows))
