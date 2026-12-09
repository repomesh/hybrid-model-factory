"""
Tests for running a bidirectional Qwen4 decision model from its prompts' lengths (seq_lens) instead of a mask, which
lets batches within the indexers' budget attend with flash attention 2 and be recorded in CUDA graphs (see
models/decision/indexed_attention.py). Longer batches keep the indexers' selection and a mask, exactly as before.

The tests use a tiny random Qwen4 text decoder in bfloat16 on the GPU, with Gated DeltaNet layers around one indexed
attention layer and the n-gram embedding at the second layer. Most of them run once with the n-gram tables on the GPU
and once with the tables in CPU memory (decision_ngram_device "cpu"). A CUDA graph of the model itself can be recorded
with the tables on the GPU only, and the graph runner (eval/decision/graphs.py), whose graphs read the rows of tables
in CPU memory from buffers, is tested with both. The tests need a GPU and the flash_attn package, except the checks of
which models may run from seq_lens, which run on the CPU.
"""

import pytest
import torch
import transformers

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers decision models
from hmf.model.hybrid_zoo.models.decision.configuration_decision import DecisionConfig
from hmf.model.hybrid_zoo.models.decision.indexed_attention import is_indexer
from hmf.model.hybrid_zoo.models.decision.modeling_decision import DecisionModel, varlen_kwargs


pytestmark = pytest.mark.skipif(
    not hasattr(transformers, "Qwen4MoeForConditionalGeneration"),
    reason=f"transformers {transformers.__version__} has no Qwen4",
)

VOCAB_SIZE = 128
PAD = 1  # the tiny model's end-of-sequence token, which also pads
SEED = 0
BUDGET = 64

TEXT = dict(
    vocab_size=VOCAB_SIZE, hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
    head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16, hc_count=2,
    hc_lowrank=8, ple_layer_ids=[2], ple_embed_dim=32, heads_per_ngram=2, ngram_vocab_size_base=101,
    split_ngram_parts=1, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=BUDGET,
    indexer_compress_ratio=2,
    layer_types=["linear_attention", "linear_attention", "indexed_attention", "linear_attention"],
    output_gate_type="sigmoid", eos_token_id=PAD, max_position_embeddings=512,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
)


def _needs_flash_attention() -> None:
    if not torch.cuda.is_available():
        pytest.skip("flash attention needs a GPU")
    pytest.importorskip("flash_attn")


def _config(attention: str, mode: str, ngram: str, budget: int) -> DecisionConfig:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    return DecisionConfig(
        text_config=Qwen4MoeTextConfig(**{**TEXT, "indexer_budget": budget}), decision_head_dim=16,
        decision_attention=attention, decision_indexed_attention=mode,
        decision_ngram_device="cpu" if ngram == "cpu" else None,
    )


def _model(attention="bidirectional", mode="sparse", ngram="gpu", dtype=torch.bfloat16, budget=BUDGET):
    """The tiny decision model on the GPU, the same weights for every call, loaded with transformers' SDPA."""
    _needs_flash_attention()
    torch.manual_seed(SEED)
    model = DecisionModel(_config(attention, mode, ngram, budget)).eval().to("cuda", dtype)
    assert model.model.config._attn_implementation == "sdpa"
    return model


@pytest.fixture(params=["gpu", "cpu"])
def ngram(request) -> str:
    """Where the n-gram embedding tables are kept."""
    return request.param


def _cpu_model(attention="bidirectional", dtype=torch.bfloat16):
    """The tiny decision model in CPU memory, for the checks that run nothing on the GPU."""
    torch.manual_seed(SEED)
    return DecisionModel(_config(attention, "sparse", "gpu", BUDGET)).eval().to(dtype)


@pytest.fixture
def flash_attention_available(monkeypatch):
    """Makes transformers report flash attention 2 as available, as it is on a GPU with the flash_attn package."""
    monkeypatch.setattr(transformers.utils, "is_flash_attn_2_available", lambda: True)


def _batch(lengths, num_options, seed=SEED, device="cuda") -> dict:
    """
    Random right-padded prompts of the given lengths, each with its options just before its answer marker, last, as
    both a padding mask and the prompts' lengths.
    """
    generator = torch.Generator().manual_seed(seed)
    rows, length, options = len(lengths), max(lengths), max(num_options)
    batch = {
        "input_ids": torch.full((rows, length), PAD, dtype=torch.long),
        "attention_mask": torch.zeros(rows, length, dtype=torch.long),
        "opt_idx": torch.full((rows, options), -1, dtype=torch.long),
        "answer_idx": torch.tensor([n - 1 for n in lengths]),
        "seq_lens": torch.tensor(lengths, dtype=torch.int32),
    }
    for j, (n, k) in enumerate(zip(lengths, num_options)):
        batch["input_ids"][j, :n] = torch.randint(2, VOCAB_SIZE, (n,), generator=generator)
        batch["attention_mask"][j, :n] = 1
        batch["opt_idx"][j, :k] = (torch.arange(k) + n - 1 - k).clamp_min(0)
    return {name: value.to(device) for name, value in batch.items()}


@torch.no_grad()
def _masked(model, batch) -> torch.Tensor:
    """The answers of the pass with a padding mask, with SDPA, through the indexers or the short-prompt mask."""
    inputs = {name: batch[name] for name in ("input_ids", "attention_mask", "opt_idx", "answer_idx")}
    return model(**inputs).log_probs.float()


@torch.no_grad()
def _varlen(model, batch) -> torch.Tensor:
    """The answers of the pass from the prompts' lengths (flash attention 2)."""
    inputs = {name: batch[name] for name in ("input_ids", "seq_lens", "opt_idx", "answer_idx")}
    return model(attention_mask=None, **inputs).log_probs.float()


def _options(log_probs, batch) -> list:
    """Each row's log-probabilities over its own options."""
    counts = (batch["opt_idx"] >= 0).sum(-1).tolist()
    return [log_probs[j, : max(k, 1)] for j, k in enumerate(counts)]


def _close(got, expected, batch, tol=2e-2) -> None:
    for x, y in zip(_options(got, batch), _options(expected, batch)):
        torch.testing.assert_close(x, y, rtol=tol, atol=tol)


def _attentions(model) -> list:
    """The indexed attention layers of a model, which are the modules with an indexer."""
    return [m for m in model.modules() if isinstance(getattr(m, "indexer", None), torch.nn.Module)
            and is_indexer(m.indexer)]


def _count_indexer_runs(model) -> list:
    """A counter of how often an indexer really scores, which its projection does and a skipped indexer does not."""
    count = [0]
    for attention in _attentions(model):
        attention.indexer.index_qk_proj.register_forward_hook(lambda *_: count.__setitem__(0, count[0] + 1))
    return count


def _seen_implementations(model) -> list:
    """Records, at each indexed attention layer's call, the attention its config asks for and the backbone's."""
    seen = []

    def record(attention):
        seen.append((attention.config._attn_implementation, model.model.config._attn_implementation))

    for attention in _attentions(model):
        attention.o_proj.register_forward_pre_hook(lambda *_, a=attention: record(a))
    return seen


def _without_short_path(model):
    """The model with its attention layers' short-prompt path removed, so that every batch runs the indexers."""
    for attention in _attentions(model):
        del attention.forward
    return model


SHORT_CASES = [
    ([40], [3]),  # one prompt
    ([50, 23, 9], [3, 5, 2]),  # prompts of different lengths and numbers of options, padded
    ([37, 1, 1], [4, 1, 1]),  # one-token rows, as the graph runner pads batches with
    ([BUDGET], [3]),  # exactly at the budget
    ([BUDGET, 12], [6, 2]),  # padded up to exactly the budget
]


@pytest.mark.parametrize("mode", ["sparse", "dense"])
@pytest.mark.parametrize("lengths,num_options", SHORT_CASES)
def test_flash_attention_answers_as_sdpa_short_path(ngram, mode, lengths, num_options):
    batch = _batch(lengths, num_options)
    model = _model(mode=mode, ngram=ngram)
    reference = _masked(_model(mode=mode, ngram=ngram, dtype=torch.float32), batch)
    flash, sdpa = _varlen(model, batch), _masked(model, batch)
    _close(flash, sdpa, batch)
    _close(flash, reference, batch)

    def error(answers) -> float:
        return max((a - b).abs().max().item() for a, b in zip(_options(answers, batch), _options(reference, batch)))

    # Flash attention 2 is no further from the float32 answers than SDPA in bfloat16 is
    assert error(flash) <= 2 * error(sdpa) + 5e-3


@pytest.mark.parametrize("lengths,num_options", SHORT_CASES[1:3])
def test_flash_attention_answers_padded_batch_as_each_prompt_alone(ngram, lengths, num_options):
    model = _model(ngram=ngram)
    batch = _batch(lengths, num_options)
    together = _varlen(model, batch)
    for j in range(len(lengths)):
        alone = {name: value[j : j + 1] for name, value in batch.items()}
        alone["input_ids"] = alone["input_ids"][:, : lengths[j]]
        alone["attention_mask"] = alone["attention_mask"][:, : lengths[j]]
        alone["opt_idx"] = alone["opt_idx"][:, : max(num_options[j], 1)]
        torch.testing.assert_close(_options(together, batch)[j], _options(_varlen(model, alone), alone)[0],
                                   rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("lengths", [[1], [1, 1]])
def test_flash_attention_answers_one_token_prompts(ngram, lengths):
    # Flash attention's kernel for batches of one-token queries takes every sequence to be one token long, which the
    # empty padding sequences of the prompts' boundaries are not (see varlen_kwargs)
    model = _model(ngram=ngram)
    batch = _batch(lengths, [1] * len(lengths))
    _close(_varlen(model, batch), _masked(model, batch), batch)


@pytest.mark.parametrize("mode", ["sparse", "dense"])
def test_flash_attention_skips_indexers(ngram, mode):
    model = _model(mode=mode, ngram=ngram)
    runs = _count_indexer_runs(model)
    _varlen(model, _batch([50, 23], [3, 2]))
    assert runs[0] == 0


def test_flash_attention_attends_in_both_directions(ngram):
    # Changing a late token changes the hidden states of earlier positions, which causal attention would not
    model = _model(ngram=ngram)
    batch = _batch([48], [3])
    changed = {**batch, "input_ids": batch["input_ids"].clone()}
    position = 45
    changed["input_ids"][0, position] = (changed["input_ids"][0, position] + 1 - 2) % (VOCAB_SIZE - 2) + 2
    hidden = []
    model.model.register_forward_hook(lambda _, __, out: hidden.append(out.last_hidden_state[0, :position].float()))
    _varlen(model, batch)
    _varlen(model, changed)
    assert not torch.allclose(hidden[0], hidden[1])


def test_only_attention_layer_sees_flash_attention_during_its_call(ngram):
    model = _model(ngram=ngram)
    seen = _seen_implementations(model)
    config, attention = model.model.config, _attentions(model)[0]
    batch = _batch([50, 23], [3, 2])
    _varlen(model, batch)
    _masked(model, batch)
    # The layer's call sees flash attention 2 from seq_lens and SDPA from a mask. The backbone's config asks for SDPA
    # throughout, even during the layer's call
    assert seen == [("flash_attention_2", "sdpa"), ("sdpa", "sdpa")]
    assert attention.config is config and config._attn_implementation == "sdpa"
    for key in config.sub_configs:
        sub = getattr(config, key, None)
        assert sub is None or sub._attn_implementation == "sdpa"


def test_attention_layer_is_restored_after_each_call_even_when_it_fails(ngram):
    model = _model(ngram=ngram)
    attention = _attentions(model)[0]
    config, indexer_forward = attention.config, vars(attention.indexer)["forward"]
    batch = _batch([50, 23], [3, 2])
    _varlen(model, batch)
    assert attention.config is config and vars(attention.indexer)["forward"] is indexer_forward

    def fail(*_):
        raise RuntimeError("the attention failed")

    hook = attention.o_proj.register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match="the attention failed"):
        _varlen(model, batch)
    hook.remove()
    assert attention.config is config and vars(attention.indexer)["forward"] is indexer_forward
    assert config._attn_implementation == "sdpa"
    # The model still answers as a fresh one does
    _close(_varlen(model, batch), _varlen(_model(ngram=ngram), batch), batch, tol=1e-3)


@pytest.mark.parametrize("over", [0, 1])
def test_seq_lens_is_taken_up_to_exactly_indexer_budget(ngram, over):
    model = _model(ngram=ngram)
    seen = _seen_implementations(model)
    batch = _batch([BUDGET + over, 10], [3, 2])
    if over:
        with pytest.raises(ValueError, match=f"at most the indexers' budget \\({BUDGET} tokens\\)"):
            _varlen(model, batch)
        assert seen == []
    else:
        _varlen(model, batch)
        assert seen == [("flash_attention_2", "sdpa")]


def test_attention_layer_refuses_prompt_boundaries_beyond_its_budget(ngram):
    # The backbone itself, given boundaries for a batch longer than the budget, is refused by the attention layer
    model = _model(ngram=ngram)
    model._check_varlen()
    batch = _batch([BUDGET + 2], [3])
    with pytest.raises(ValueError, match="Indexed attention takes the prompts' boundaries"), torch.no_grad():
        model.model(input_ids=batch["input_ids"], attention_mask=None, is_causal=False,
                    **varlen_kwargs(batch["seq_lens"], BUDGET + 2))


def test_flash_attention_pass_can_be_recorded_in_cuda_graph():
    # The n-gram tables are on the GPU, since the rows of tables in CPU memory are copied from the CPU, which a graph
    # cannot record
    model = _model()
    static = _batch([50, 23], [3, 2], seed=1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _varlen(model, static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad():
        recorded = model(attention_mask=None, **{k: static[k] for k in ("input_ids", "seq_lens", "opt_idx",
                                                                         "answer_idx")}).log_probs
    new = _batch([50, 23], [3, 2], seed=2)
    for name in ("input_ids", "seq_lens", "opt_idx", "answer_idx"):
        static[name].copy_(new[name])
    graph.replay()
    _close(recorded.float(), _varlen(model, new), new, tol=1e-3)


def test_answers_beyond_budget_are_exactly_those_without_short_path(ngram):
    batch = _batch([120, 70], [3, 4])
    model, reference = _model(ngram=ngram), _without_short_path(_model(ngram=ngram))
    runs, seen = _count_indexer_runs(model), _seen_implementations(model)
    torch.testing.assert_close(_masked(model, batch), _masked(reference, batch), rtol=0, atol=0)
    assert runs[0] == len(_attentions(model)) and seen == [("sdpa", "sdpa")]


def test_batch_with_one_long_prompt_takes_long_path(ngram):
    # The padded length decides, so a short prompt batched with a long one runs the indexers, and since its whole
    # prompt is within the budget, it answers as it does alone
    model = _model(ngram=ngram)
    runs = _count_indexer_runs(model)
    batch = _batch([150, 30], [3, 2])
    together = _masked(model, batch)
    assert runs[0] == len(_attentions(model))
    alone = _batch([30], [2])
    alone["input_ids"] = batch["input_ids"][1:, :30]
    torch.testing.assert_close(_options(together, batch)[1], _options(_varlen(model, alone), alone)[0],
                               rtol=2e-2, atol=2e-2)


def test_seq_lens_keeps_prompt_boundaries_away_from_recurrent_and_ngram_layers(ngram):
    model = _model(ngram=ngram)
    model._check_varlen()  # adds the hooks that drop the boundaries, which run before the ones below
    seen = {}
    for name, module in model.model.named_modules():
        if name.endswith(("linear_attn", ".ple")):
            module.register_forward_pre_hook(lambda m, _, kwargs, name=name: seen.__setitem__(name, set(kwargs)),
                                             with_kwargs=True)
    _varlen(model, _batch([50, 23], [3, 2]))
    assert any(name.endswith(".ple") for name in seen) and any(name.endswith("linear_attn") for name in seen)
    assert all(not keys & {"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"} for keys in seen.values())


def test_causal_qwen4_is_refused_seq_lens_and_has_no_flash_attention_path():
    model = _cpu_model("causal")
    assert all("forward" not in vars(attention) for attention in _attentions(model))
    for refused in (model._check_varlen, model.varlen_max_length,
                    lambda: _varlen(model, _batch([20], [2], device="cpu"))):
        with pytest.raises(ValueError, match="decision_attention: bidirectional"):
            refused()


def test_bidirectional_qwen4_without_short_path_is_refused_seq_lens():
    model = _without_short_path(_cpu_model())
    with pytest.raises(ValueError, match="decision_attention: bidirectional"):
        model._check_varlen()


def test_backbone_with_other_attention_layers_is_refused_seq_lens():
    model = _cpu_model()
    model.model.config.layer_types = [*model.model.config.layer_types[:-1], "full_attention"]
    with pytest.raises(ValueError, match=r"also has layer types \['full_attention'\]"):
        model._check_varlen()


def test_seq_lens_needs_flash_attention_2_to_be_available(monkeypatch):
    monkeypatch.setattr(transformers.utils, "is_flash_attn_2_available", lambda: False)
    with pytest.raises(ValueError, match="needs the flash_attn package and a GPU"):
        _cpu_model()._check_varlen()


def test_seq_lens_needs_model_in_half_precision(flash_attention_available):
    with pytest.raises(ValueError, match="bfloat16 or float16, and this one is in torch.float32"):
        _cpu_model(dtype=torch.float32)._check_varlen()
    for dtype in (torch.bfloat16, torch.float16):
        _cpu_model(dtype=dtype)._check_varlen()


def test_varlen_max_length_is_indexer_budget_with_indexed_attention_only(flash_attention_available):
    assert _cpu_model().varlen_max_length() == BUDGET
    qwen3 = DecisionModel(DecisionConfig(text_config=transformers.Qwen3Config(
        vocab_size=VOCAB_SIZE, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16), decision_head_dim=16))
    with pytest.raises(ValueError, match="flash attention"):
        qwen3.varlen_max_length()  # loaded with transformers' default attention
    qwen3.model.config._attn_implementation = "flash_attention_2"
    assert qwen3.varlen_max_length() is None


def _runner(model, **kwargs):
    from hmf.eval.decision.graphs import DecisionGraphRunner

    return DecisionGraphRunner(model, PAD, **{"length_multiple": 16, **kwargs})


def _prompts(lengths, num_options, seed=SEED) -> tuple:
    """The runner's inputs for random prompts (see _batch), and the same prompts as a batch."""
    batch = _batch(lengths, num_options, seed, device="cpu")
    prompts = (
        [batch["input_ids"][j, :n].tolist() for j, n in enumerate(lengths)],
        [batch["opt_idx"][j, :k].tolist() for j, k in enumerate(num_options)],
        batch["answer_idx"].tolist(),
    )
    return prompts, {name: value.cuda() for name, value in batch.items()}


def _answers(log_probs, batch) -> list:
    return [x.cpu().tolist() for x in _options(log_probs, batch)]


def _same(got, expected, tol=2e-2) -> None:
    assert len(got) == len(expected)
    for x, y in zip(got, expected):
        torch.testing.assert_close(torch.tensor(x), torch.tensor(y), rtol=tol, atol=tol)


RUNNER_CASES = [
    ([40], [3]),  # one prompt
    ([50, 23, 9], [3, 5, 2]),  # three prompts of different lengths, in a bucket of four rows
    ([BUDGET], [3]),  # exactly at the budget
    ([60, 1], [9, 1]),  # more options than the smallest option bucket, and a one-token prompt
]


@pytest.mark.parametrize("mode", ["sparse", "dense"])
@pytest.mark.parametrize("lengths,num_options", RUNNER_CASES)
def test_runner_graphs_answer_as_model_does(ngram, mode, lengths, num_options):
    model = _model(mode=mode, ngram=ngram)
    runner = _runner(model)
    prompts, batch = _prompts(lengths, num_options)
    graphed = runner(*prompts)
    assert len(runner.graphs) == 1
    _same(graphed, _answers(_varlen(model, batch), batch))
    _same(graphed, _answers(_masked(model, batch), batch))
    # A second call replays the recorded graph and gives the same answers exactly
    assert runner(*prompts) == graphed


def test_runner_graphs_answer_same_with_tables_on_gpu_and_in_cpu_memory():
    prompts, _ = _prompts([50, 23, 9], [3, 5, 2])
    _same(_runner(_model(ngram="cpu"))(*prompts), _runner(_model(ngram="gpu"))(*prompts), tol=1e-3)


def test_runner_graphs_replay_with_new_inputs_and_other_shapes_in_between(ngram):
    model = _model(ngram=ngram)
    runner = _runner(model)
    (first, _), (second, second_batch) = _prompts([40], [3], seed=1), _prompts([40], [3], seed=2)
    other, other_batch = _prompts([50, 23], [4, 4], seed=3)
    answers = runner(*first)
    runner(*other)
    # The first bucket's graph, replayed on new inputs after another graph ran, answers them as the model does
    _same(runner(*second), _answers(_varlen(model, second_batch), second_batch))
    _same(runner(*other), _answers(_varlen(model, other_batch), other_batch))
    assert runner(*second) != answers and len(runner.graphs) == 2


def test_each_replay_reads_fresh_ngram_rows_and_never_ngram_table():
    from hmf.model.hybrid_zoo.models.decision.cpu_tables import ngram_tables

    model = _model(ngram="cpu")
    runner = _runner(model)
    prompts, _ = _prompts([40], [3])
    answers = runner(*prompts)
    entry = next(iter(runner.graphs.values()))
    assert len(entry.ngram_rows) == 1 and entry.ngram_rows[0].is_cuda
    (_, table), = ngram_tables(model)
    weights = table.weight.data.clone()
    table.weight.data.zero_()
    # The graph alone reads the buffer, which still holds the rows of the real table
    entry.graph.replay()
    assert entry.log_probs[:1, :3].float().cpu().tolist() == answers
    # The runner fills the buffer from the table before each replay
    assert runner(*prompts) != answers
    table.weight.data.copy_(weights)
    assert runner(*prompts) == answers


def test_runner_caps_its_graphs_at_indexer_budget():
    runner = _runner(_model())
    assert runner.max_length == BUDGET and runner.varlen_max_length == BUDGET
    assert runner.bucket(1, BUDGET, 3) == (1, BUDGET, 8)
    assert runner.bucket(1, BUDGET + 1, 3) is None
    assert _runner(_model(), max_length=32).max_length == 32


def test_warm_up_records_graphs_up_to_indexer_budget_only(ngram):
    runner = _runner(_model(ngram=ngram))
    runner.warm_up([10, 40, BUDGET, 100], batches=(1, 2))
    assert set(runner.graphs) == {(rows, length, 8) for rows in (1, 2) for length in (16, 48, BUDGET)}
    # With the tables in CPU memory, each graph has a buffer of its own shape, and with the tables on the GPU, none
    buffers = [entry.ngram_rows for entry in runner.graphs.values()]
    if ngram == "cpu":
        assert all(len(rows) == 1 for rows in buffers)
        assert len({rows[0].data_ptr() for rows in buffers}) == len(buffers)
        for (rows, length, _), entry in runner.graphs.items():
            assert entry.ngram_rows[0].shape[:2] == (rows, length)
    else:
        assert buffers == [[]] * len(buffers)


def test_runner_replays_make_cpu_wait_for_nothing(ngram):
    runner = _runner(_model(ngram=ngram))
    runner(*_prompts([40], [3])[0])
    entry = next(iter(runner.graphs.values()))
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        entry.graph.replay()
    finally:
        torch.cuda.set_sync_debug_mode("default")


@pytest.mark.parametrize("lengths,num_options", [([100], [3]), ([150, 30], [3, 2])])
def test_long_batches_run_without_graph_with_indexers_and_mask(ngram, lengths, num_options):
    # A batch with any prompt beyond the budget, including a short prompt batched with a long one
    model = _model(ngram=ngram)
    runner = _runner(model)
    runs, seen = _count_indexer_runs(model), _seen_implementations(model)
    prompts, batch = _prompts(lengths, num_options)
    answers = runner(*prompts)
    assert runner.graphs == {} and runs[0] == len(_attentions(model)) and seen == [("sdpa", "sdpa")]
    _same(answers, _answers(_masked(_model(ngram=ngram), batch), batch))


def test_model_reads_its_ngram_tables_as_usual_after_recording(ngram):
    model = _model(ngram=ngram)
    runner = _runner(model)
    runner(*_prompts([40], [3])[0])
    assert all("_ngram_rows" not in vars(embedding) for embedding in runner.ngram.embeddings)
    # A long batch through the runner, and the model's own passes, answer as a model that never recorded a graph
    prompts, batch = _prompts([120, 70], [3, 4], seed=4)
    fresh = _model(ngram=ngram)
    _same(runner(*prompts), _answers(_masked(fresh, batch), batch))
    torch.testing.assert_close(_masked(model, batch), _masked(fresh, batch), rtol=0, atol=0)
    short = _batch([50, 23], [3, 2], seed=5)
    torch.testing.assert_close(_varlen(model, short), _varlen(fresh, short), rtol=0, atol=0)


@pytest.mark.parametrize("settings,lengths,num_options", [
    ({"max_batch": 2}, [50, 23, 9], [3, 5, 2]),  # more rows than a graph takes
    ({"option_buckets": (4,)}, [40], [6]),  # more options than a graph takes
    ({"length_multiple": 48}, [60], [3]),  # padded beyond the budget by the multiple, but within it unpadded
])
def test_short_batches_outside_every_bucket_run_eagerly_from_prompt_lengths(ngram, settings, lengths,
                                                                                    num_options):
    model = _model(ngram=ngram)
    runner = _runner(model, **settings)
    seen = _seen_implementations(model)
    prompts, batch = _prompts(lengths, num_options)
    answers = runner(*prompts)
    assert runner.graphs == {} and seen == [("flash_attention_2", "sdpa")]
    _same(answers, _answers(_varlen(model, batch), batch))


def test_runner_refuses_causal_qwen4():
    with pytest.raises(ValueError, match="decision_attention: bidirectional"):
        _runner(_model("causal"))


def test_ngram_rows_are_kept_only_for_tables_in_cpu_memory_and_installed_once():
    from hmf.model.hybrid_zoo.models.decision.cpu_tables import NGramRows

    assert NGramRows(_model(ngram="gpu")).embeddings == []
    model = _model(ngram="cpu")
    first, second = NGramRows(model), NGramRows(model)
    (embedding,) = first.embeddings
    assert second.embeddings == [embedding]
    # A second NGramRows does not wrap the forward again, so the wrapped forward is still the class's own
    assert embedding.forward.ngram_forward.__func__ is type(embedding).forward
    ids = torch.randint(2, VOCAB_SIZE, (2, 20), device="cuda")
    (rows,) = first.rows(ids)
    torch.testing.assert_close(rows, type(embedding).forward(embedding, ids, None), rtol=0, atol=0)
    with first.given([torch.zeros_like(rows)]):
        assert embedding(ids, None).abs().sum() == 0
    torch.testing.assert_close(embedding(ids, None), rows, rtol=0, atol=0)


def test_models_load_for_graphs_with_flash_attention_2_except_with_indexed_attention():
    from hmf.eval.decision.graphs import attention_for_graphs

    assert attention_for_graphs(_config("bidirectional", "sparse", "gpu", BUDGET)) is None
    qwen3 = DecisionConfig(text_config=transformers.Qwen3Config(vocab_size=VOCAB_SIZE, hidden_size=64,
                                                                num_hidden_layers=2, num_attention_heads=4))
    assert attention_for_graphs(qwen3) == "flash_attention_2"


def _saved_model(path, ngram, budget) -> str:
    """The tiny model saved with a word-level tokenizer, as the predictor loads models."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"[UNK]": 0, "[PAD]": PAD, **{f"tok{i}": i + 2 for i in range(40)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]").save_pretrained(path)
    torch.manual_seed(SEED)
    DecisionModel(_config("bidirectional", "sparse", ngram, budget)).save_pretrained(path)
    return str(path)


def _row(i: int, state_tokens: int) -> dict:
    words = [f"tok{(i * 7 + k) % 40}" for k in range(state_tokens)]
    return {"kind": "choice", "state": " ".join(words), "instructions": f"tok{i % 40} ?",
            "options": [[f"tok{(i + k) % 40}", None] for k in range(2 + i % 3)]}


def test_predictor_answers_bidirectional_qwen4_through_graphs_as_without_them(ngram, tmp_path, monkeypatch):
    # The predictor loads the model for graphs, which for Qwen4 must keep SDPA, since transformers refuses flash
    # attention 2 for it. It answers the rows longest first, 8 at a time, so the long row and the 7 longest short rows
    # run eagerly (the long row is beyond the budget), and the other 9 short rows replay graphs in two batches
    from hmf.eval.decision.predictor import DecisionPredictor

    _needs_flash_attention()
    budget = 256
    path = _saved_model(tmp_path, ngram, budget)
    graphed = DecisionPredictor(path, device="cuda", calibration=None, cuda_graphs=True)
    plain = DecisionPredictor(path, device="cuda", calibration=None)
    assert graphed.model.graphs is not None and plain.model.graphs is None
    assert graphed.model.model.model.config._attn_implementation == "sdpa"
    assert graphed.model.graphs.max_length == budget
    rows = [_row(i, 10 + 6 * i) for i in range(16)] + [_row(16, 2 * budget)]
    replays = []
    replay = torch.cuda.CUDAGraph.replay
    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", lambda self: (replays.append(1), replay(self))[1])
    with_graphs = graphed.log_probs(rows)
    assert len(replays) == 2, f"{len(replays)} batches replayed a graph, rather than 2"
    without = plain.log_probs(rows)
    assert with_graphs[-1] is not None and without[-1] is not None  # the long row ran rather than being cut by max_len
    _same(with_graphs, without)

