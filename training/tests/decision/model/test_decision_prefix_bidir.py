"""
Tests for decision_attention: prefix_bidir, Strands Decider v2's attention (prefix_bidir_mask and
prefix_bidir_layer_masks in modeling_decision.py, and DecisionModel with prefix_end).

The forward tests run a tiny Gemma 4 text model with the features of Gemma 4 E2B (sliding-window layers with a
window of 4 tokens, full attention layers, keys and values shared by the last layers, and per-layer inputs), with
SDPA and eager attention, on the CPU or the GPU. The tests against Strands Decider's own mask builders read them from
a clone of strands-decider, without importing its package, and are skipped unless HMF_STRANDS_DECIDER_DIR is set:

    HMF_STRANDS_DECIDER_DIR=path/to/strands-decider pytest tests/decision/model/test_decision_prefix_bidir.py

The test of a backbone with recurrent layers (Qwen3.5) needs CUDA and flash-linear-attention.
"""

import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import transformers
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers hybrid and decision models
from hmf.model.hybrid_zoo.models.decision.configuration_decision import DecisionConfig
from hmf.model.hybrid_zoo.models.decision import modeling_decision
from hmf.model.hybrid_zoo.models.decision.modeling_decision import (
    DecisionModel,
    prefix_bidir_layer_masks,
    prefix_bidir_mask,
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STRANDS_DIR = os.environ.get("HMF_STRANDS_DECIDER_DIR")
VOCAB = 97
SLIDING, FULL = "sliding_attention", "full_attention"
WINDOW = 4
# Ten layers in two groups of four sliding-window layers and one full attention layer, of which the last four share
# the keys and values of earlier layers, as in Gemma 4 E2B
TINY_GEMMA4 = {
    "vocab_size": VOCAB, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 10,
    "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 16, "global_head_dim": 32,
    "layer_types": ([SLIDING] * 4 + [FULL]) * 2, "sliding_window": WINDOW, "num_kv_shared_layers": 4,
    "hidden_size_per_layer_input": 8, "vocab_size_per_layer_input": VOCAB, "use_double_wide_mlp": True,
    "final_logit_softcapping": 30.0, "max_position_embeddings": 256, "pad_token_id": 0, "bos_token_id": 2,
    "eos_token_id": 1,
}
ATTENTION = ("sdpa", "eager")
needs_strands = pytest.mark.skipif(STRANDS_DIR is None, reason="set HMF_STRANDS_DECIDER_DIR to a strands-decider clone")


def _reference_mask(lengths, prefix_ends, seq_len) -> torch.Tensor:
    """
    The prefix_bidir mask built row by row, as Strands Decider's runtime builds it for one prompt (attention_mask in
    core/runtime.py: the state never sees the question, and every other pair of real tokens attends), with the
    padding of its prefix_bidir_masks: no query sees a padded key, and a padded query sees every real key.
    """
    rows = []
    for length, prefix_end in zip(lengths, prefix_ends):
        row = torch.zeros(seq_len, seq_len, dtype=torch.bool)
        real = torch.ones(length, length, dtype=torch.bool)
        real[:prefix_end, prefix_end:] = False
        row[:length, :length] = real
        row[length:, :length] = True
        rows.append(row)
    return torch.stack(rows)[:, None]


def _padding_mask(lengths, seq_len) -> torch.Tensor:
    return (torch.arange(seq_len)[None, :] < torch.tensor(lengths)[:, None]).long()


def _strands_function(relative_path: str, name: str, namespace: dict):
    """A function of Strands Decider's source, compiled on its own, so that its package need not be importable."""
    path = Path(STRANDS_DIR) / relative_path
    if not path.is_file():
        pytest.skip(f"HMF_STRANDS_DECIDER_DIR has no {relative_path}")
    source = path.read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), relative_path, "exec"), namespace)
    return namespace[name]


# Tests of the mask


def test_mask_matches_reference_row_by_row():
    lengths, prefix_ends, seq_len = [9, 5, 7, 3], [4, 5, 1, 0], 9
    mask = prefix_bidir_mask(_padding_mask(lengths, seq_len), torch.tensor(prefix_ends))
    assert mask.shape == (4, 1, seq_len, seq_len) and mask.dtype == torch.bool
    assert torch.equal(mask, _reference_mask(lengths, prefix_ends, seq_len))


def test_layer_masks_for_each_attention_implementation():
    attention_mask, prefix_end = _padding_mask([6, 4], 6), torch.tensor([3, 2])
    allowed = prefix_bidir_mask(attention_mask, prefix_end)
    config = SimpleNamespace(_attn_implementation="sdpa", layer_types=[SLIDING, FULL])
    masks = prefix_bidir_layer_masks(config, attention_mask, prefix_end, torch.float32)
    assert set(masks) == {SLIDING, FULL} and all(torch.equal(m, allowed) for m in masks.values())
    config = SimpleNamespace(_attn_implementation="eager", layer_types=["linear_attention", FULL])
    masks = prefix_bidir_layer_masks(config, attention_mask, prefix_end, torch.bfloat16)
    assert masks["linear_attention"] is attention_mask
    assert masks[FULL].dtype == torch.bfloat16 and torch.equal(masks[FULL] == 0, allowed)
    assert (masks[FULL][~allowed] == torch.finfo(torch.bfloat16).min).all()
    for bad in (SimpleNamespace(_attn_implementation="flash_attention_2", layer_types=[FULL]),
                SimpleNamespace(_attn_implementation="flex_attention", layer_types=[FULL])):
        with pytest.raises(ValueError, match="needs SDPA or eager attention"):
            prefix_bidir_layer_masks(bad, attention_mask, prefix_end, torch.float32)
    with pytest.raises(ValueError, match="does not support layer types \\['chunked_attention'\\]"):
        prefix_bidir_layer_masks(SimpleNamespace(_attn_implementation="sdpa", layer_types=["chunked_attention"]),
                                 attention_mask, prefix_end, torch.float32)


@needs_strands
def test_mask_matches_strands_runtime_mask():
    attention_mask = _strands_function("src/strands_decider/core/runtime.py", "attention_mask", {"np": np})
    for state_len, total_len in [(0, 5), (3, 3), (4, 9), (1, 2)]:
        ours = prefix_bidir_mask(torch.ones(1, total_len, dtype=torch.long), torch.tensor([state_len]))[0, 0]
        assert np.array_equal(ours.numpy(), attention_mask(state_len, total_len)), (state_len, total_len)


@needs_strands
def test_layer_masks_match_strands_prefix_bidir_masks():
    prefix_bidir_masks = _strands_function(
        "src/strands_decider/modeling.py", "prefix_bidir_masks", {"torch": torch, "Any": Any}
    )
    lengths, seq_len = [9, 5, 7, 3], 9
    attention_mask, prefix_end = _padding_mask(lengths, seq_len), torch.tensor([4, 5, 1, 0])
    for implementation, layer_types, dtype in [
        ("sdpa", [SLIDING, FULL], torch.float32),
        ("eager", [SLIDING, FULL], torch.float32),
        ("eager", ["linear_attention", FULL], torch.bfloat16),
    ]:
        config = SimpleNamespace(_attn_implementation=implementation, layer_types=layer_types)
        ours = prefix_bidir_layer_masks(config, attention_mask, prefix_end, dtype)
        theirs = prefix_bidir_masks(config, attention_mask, prefix_end, dtype)
        assert set(ours) == set(theirs)
        for layer_type in ours:
            assert ours[layer_type].dtype == theirs[layer_type].dtype
            assert torch.equal(ours[layer_type], theirs[layer_type]), (implementation, layer_type)


# Tests of a tiny Gemma 4 under prefix_bidir


@pytest.fixture
def exact_float32():
    """
    On a GPU, turns off TF32 (which rounds float32 matrix products to 10 bits of mantissa) and runs SDPA with its
    math kernel for the test, so that prompts batched and padded in different ways give the same answers up to the
    order of float32 sums, as on the CPU. The label head's logits reach about 10, so TF32's rounding, about 1e-3 of
    each value, would move the log-probabilities by several thousandths.
    """
    if not torch.cuda.is_available():
        yield
        return
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        pytest.skip("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 keeps TF32 on in cuBLAS, so run this test with it unset")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    matmul_tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    precision = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul_tf32, cudnn_tf32
        torch.set_float32_matmul_precision(precision)


def _model(attn_implementation: str, decision_attention: str = "prefix_bidir", seed: int = 0) -> DecisionModel:
    config = DecisionConfig(text_config=Gemma4TextConfig(**TINY_GEMMA4), decision_head_type="label_trained",
                            decision_num_labels=4, decision_attention=decision_attention)
    torch.manual_seed(seed)
    model = DecisionModel(config)
    model.model.set_attn_implementation(attn_implementation)
    model.decision_head.copy_rows(torch.randn(4, TINY_GEMMA4["hidden_size"]))
    assert model.model.config._attn_implementation == attn_implementation
    return model.float().to(DEVICE).eval()


def _ids(*rows, pad: int = 0):
    """Right-padded token ids and their padding mask, on DEVICE."""
    seq_len = max(len(row) for row in rows)
    input_ids = torch.full((len(rows), seq_len), pad, dtype=torch.long)
    for i, row in enumerate(rows):
        input_ids[i, : len(row)] = torch.tensor(row)
    return input_ids.to(DEVICE), _padding_mask([len(row) for row in rows], seq_len).to(DEVICE)


def _hidden(model, *rows, prefix_end) -> torch.Tensor:
    input_ids, attention_mask = _ids(*rows)
    with torch.no_grad():
        out = model._prefix_bidir_backbone(input_ids, attention_mask, torch.tensor(prefix_end, device=DEVICE), None)
    return out.last_hidden_state


# A state of 10 tokens, longer than the window, and two questions of different lengths
STATE = [2, 11, 12, 13, 14, 15, 16, 17, 18, 19]
QUESTIONS = ([30, 31, 32, 33, 34], [40, 41, 42])
# Prompts of other lengths change the order of SDPA's float32 sums
TOLERANCE = {"rtol": 1e-4, "atol": 1e-4}


@pytest.mark.parametrize("attn_implementation", ATTENTION)
def test_state_does_not_see_question(attn_implementation, exact_float32):
    model = _model(attn_implementation)
    first = _hidden(model, STATE + QUESTIONS[0], prefix_end=[len(STATE)])
    second = _hidden(model, STATE + QUESTIONS[1], prefix_end=[len(STATE)])
    torch.testing.assert_close(first[:, : len(STATE)], second[:, : len(STATE)], **TOLERANCE)
    # The state alone, with no question, gives the same hidden states too
    alone = _hidden(model, STATE, prefix_end=[len(STATE)])
    torch.testing.assert_close(first[:, : len(STATE)], alone, **TOLERANCE)


@pytest.mark.parametrize("attn_implementation", ATTENTION)
def test_state_and_question_attend_both_ways_past_window(attn_implementation, exact_float32):
    model = _model(attn_implementation)
    prompt = STATE + QUESTIONS[0]
    base = _hidden(model, prompt, prefix_end=[len(STATE)])[0]
    # The last state token, 9 tokens after the first and so outside its window, changes the first token's state
    changed = _hidden(model, STATE[:-1] + [50] + QUESTIONS[0], prefix_end=[len(STATE)])[0]
    assert not torch.allclose(base[0], changed[0], **TOLERANCE)
    # The question's last token changes its first token, which a causal model would not see
    changed = _hidden(model, prompt[:-1] + [51], prefix_end=[len(STATE)])[0]
    assert not torch.allclose(base[len(STATE)], changed[len(STATE)], **TOLERANCE)


@pytest.mark.parametrize("attn_implementation", ATTENTION)
def test_every_layer_gets_same_mask_without_window(attn_implementation, exact_float32, monkeypatch):
    # Compared exactly with a run at the prompt's own length, so the model does not pad it here
    monkeypatch.setattr(modeling_decision, "PREFIX_BIDIR_LENGTH_MULTIPLE", 1)
    model = _model(attn_implementation)
    prompt = STATE + QUESTIONS[0]
    input_ids, attention_mask = _ids(prompt)
    prefix_end = torch.tensor([len(STATE)], device=DEVICE)
    ours = _hidden(model, prompt, prefix_end=[len(STATE)])
    allowed = prefix_bidir_mask(attention_mask, prefix_end)
    positions = torch.arange(len(prompt), device=DEVICE)
    windowed = allowed & ((positions[:, None] - positions[None, :]).abs() < WINDOW)

    def run(sliding_allowed):
        def additive(m):
            return m if attn_implementation == "sdpa" else torch.zeros(m.shape, device=DEVICE).masked_fill(
                ~m, torch.finfo(torch.float32).min)
        masks = {FULL: additive(allowed), SLIDING: additive(sliding_allowed)}
        with torch.no_grad():
            return model.model(input_ids=input_ids, attention_mask=masks, use_cache=False).last_hidden_state

    torch.testing.assert_close(ours, run(allowed), rtol=0, atol=0)
    assert not torch.allclose(ours, run(windowed), **TOLERANCE)


@pytest.mark.parametrize("attn_implementation", ATTENTION)
def test_padding_gives_same_answers(attn_implementation, exact_float32):
    model = _model(attn_implementation)
    rows = [STATE + QUESTIONS[0], STATE[:6] + QUESTIONS[1]]
    prefix_ends = [len(STATE), 6]
    answers = []
    for batch in ([rows[0]], [rows[1]], rows):
        input_ids, attention_mask = _ids(*batch)
        indices = [rows.index(row) for row in batch]
        with torch.no_grad():
            out = model(
                input_ids=input_ids, attention_mask=attention_mask,
                opt_idx=torch.tensor([[0, 1, 2]] * len(batch), device=DEVICE),
                answer_idx=torch.tensor([len(rows[i]) - 1 for i in indices], device=DEVICE),
                prefix_end=torch.tensor([prefix_ends[i] for i in indices], device=DEVICE),
            )
        answers.append(out.log_probs)
    torch.testing.assert_close(answers[2], torch.cat(answers[:2]), **TOLERANCE)
    assert torch.isfinite(answers[2]).all()
    # The hidden states of the shorter prompt's real tokens do not change with its padding
    alone = _hidden(model, rows[1], prefix_end=[6])
    padded = _hidden(model, *rows, prefix_end=prefix_ends)[1:, : len(rows[1])]
    torch.testing.assert_close(alone, padded, **TOLERANCE)


def test_backbone_gets_token_ids():
    model = _model("sdpa")
    calls = []
    forward = model.model.forward

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return forward(*args, **kwargs)

    model.model.forward = spy
    _hidden(model, STATE + QUESTIONS[0], prefix_end=[len(STATE)])
    assert calls[0]["input_ids"] is not None and calls[0].get("inputs_embeds") is None
    assert set(calls[0]["attention_mask"]) == {SLIDING, FULL}


def _backbone_lengths(model, run) -> list:
    """The sequence lengths the backbone is given while run() runs."""
    lengths = []
    forward = model.model.forward

    def spy(*args, **kwargs):
        # The bidirectional mode gives the backbone embeddings rather than token ids
        inputs = kwargs["input_ids"] if kwargs.get("input_ids") is not None else kwargs["inputs_embeds"]
        lengths.append(inputs.size(1))
        return forward(*args, **kwargs)

    model.model.forward = spy
    try:
        run()
    finally:
        model.model.forward = forward
    return lengths


def _answer(model, rows, prefix_ends):
    input_ids, attention_mask = _ids(*rows)
    with torch.no_grad():
        return model(
            input_ids=input_ids, attention_mask=attention_mask,
            opt_idx=torch.tensor([[0, 1, 2]] * len(rows), device=DEVICE),
            answer_idx=torch.tensor([len(row) - 1 for row in rows], device=DEVICE),
            prefix_end=torch.tensor(prefix_ends, device=DEVICE),
        ).log_probs


def test_prefix_bidir_pads_batches_to_multiple_of_8():
    rows, prefix_ends = [STATE + QUESTIONS[0], STATE[:6] + QUESTIONS[1]], [len(STATE), 6]
    assert len(rows[0]) % modeling_decision.PREFIX_BIDIR_LENGTH_MULTIPLE != 0
    model = _model("sdpa")
    assert _backbone_lengths(model, lambda: _answer(model, rows, prefix_ends)) == [16]
    # The backbone's hidden states come back at the batch's own length
    assert _hidden(model, *rows, prefix_end=prefix_ends).size(1) == len(rows[0])
    for decision_attention in ("causal", "bidirectional"):
        other = _model("sdpa", decision_attention=decision_attention)
        assert _backbone_lengths(other, lambda: _answer(other, rows, prefix_ends)) == [len(rows[0])]


@pytest.mark.parametrize("attn_implementation", ATTENTION)
def test_padding_to_multiple_of_8_leaves_answers_unchanged(attn_implementation, exact_float32, monkeypatch):
    rows, prefix_ends = [STATE + QUESTIONS[0], STATE[:6] + QUESTIONS[1]], [len(STATE), 6]
    model = _model(attn_implementation)
    padded = _answer(model, rows, prefix_ends), _hidden(model, *rows, prefix_end=prefix_ends)
    monkeypatch.setattr(modeling_decision, "PREFIX_BIDIR_LENGTH_MULTIPLE", 1)
    unpadded = _answer(model, rows, prefix_ends), _hidden(model, *rows, prefix_end=prefix_ends)
    real = torch.tensor([[1] * len(rows[0]), [1] * len(rows[1]) + [0] * (len(rows[0]) - len(rows[1]))], device=DEVICE)
    # Padded keys get no weight, so only the order of float32 sums changes, by about 1e-5 on the CPU
    torch.testing.assert_close(padded[0], unpadded[0], **TOLERANCE)
    torch.testing.assert_close(padded[1][real.bool()], unpadded[1][real.bool()], **TOLERANCE)


def test_causal_and_bidirectional_ignore_prefix_end(exact_float32):
    for decision_attention in ("causal", "bidirectional"):
        model = _model("sdpa", decision_attention=decision_attention)
        input_ids, attention_mask = _ids(STATE + QUESTIONS[0])
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask,
                  "opt_idx": torch.tensor([[0, 1]], device=DEVICE), "answer_idx": torch.tensor([14], device=DEVICE)}
        with torch.no_grad():
            torch.testing.assert_close(
                model(**inputs).log_probs, model(**inputs, prefix_end=torch.tensor([10], device=DEVICE)).log_probs
            )


# Tests of the combinations that prefix_bidir refuses


def test_prefix_bidir_refuses_missing_prefix_end_lengths_graphs_and_sequence_parallelism():
    model = _model("sdpa")
    input_ids, attention_mask = _ids(STATE + QUESTIONS[0])
    inputs = {"input_ids": input_ids, "attention_mask": attention_mask,
              "opt_idx": torch.tensor([[0, 1]], device=DEVICE), "answer_idx": torch.tensor([14], device=DEVICE)}
    prefix_end = torch.tensor([len(STATE)], device=DEVICE)
    with pytest.raises(ValueError, match="needs prefix_end"):
        model(**inputs)
    with pytest.raises(ValueError, match="cannot run from prompt lengths"):
        model(**inputs, prefix_end=prefix_end, seq_lens=torch.tensor([15], device=DEVICE))
    # CUDA graphs check the same, through _check_varlen
    with pytest.raises(ValueError, match="nor through CUDA graphs"):
        model._check_varlen()
    model.sequence_parallel_group = object()
    with pytest.raises(ValueError, match="does not support sequence parallelism"):
        model(**inputs, prefix_end=prefix_end)
    model.sequence_parallel_group = None
    model.model.config._attn_implementation = "flash_attention_2"
    with pytest.raises(ValueError, match="needs SDPA or eager attention"):
        model(**inputs, prefix_end=prefix_end)


def test_prefix_bidir_refuses_hybrid_backbone():
    from hmf.model.hybrid_zoo.models.hybrid_gemma4.configuration_hybrid_gemma4 import HybridGemma4TextConfig

    text_config = HybridGemma4TextConfig(**TINY_GEMMA4, hybrid_override_pattern="-".join(["*"] * 10))
    with pytest.raises(ValueError, match="needs a stock Hugging Face backbone"):
        DecisionModel(DecisionConfig(text_config=text_config, decision_attention="prefix_bidir"))


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("fla") is None,
    reason="Qwen3.5's Gated DeltaNet layers need CUDA and flash-linear-attention",
)
def test_recurrent_layers_keep_state_apart_from_question(exact_float32):
    config_cls = getattr(transformers, "Qwen3_5TextConfig", None)
    if config_cls is None:
        pytest.skip(f"transformers {transformers.__version__} has no Qwen3_5TextConfig")
    text_config = config_cls(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                             num_attention_heads=2, num_key_value_heads=1,
                             layer_types=["linear_attention", "full_attention"])
    torch.manual_seed(0)
    model = DecisionModel(DecisionConfig(text_config=text_config, decision_attention="prefix_bidir"))
    model.model.set_attn_implementation("sdpa")
    model = model.float().to(DEVICE).eval()
    first = _hidden(model, STATE + QUESTIONS[0], prefix_end=[len(STATE)])
    second = _hidden(model, STATE + QUESTIONS[1], prefix_end=[len(STATE)])
    torch.testing.assert_close(first[:, : len(STATE)], second[:, : len(STATE)], **TOLERANCE)
