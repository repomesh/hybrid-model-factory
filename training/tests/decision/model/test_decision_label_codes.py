"""
Tests for the letter codes and token ids that a decision model's label head saves (decision_label_codes and
decision_label_token_ids), the prompts that label the options with them (OptionLabels in data/decision_prompt.py),
the checks of a tokenizer's token ids (check_code_token_ids and check_gemma4_control_tokens), and the label logits
rounded to bfloat16 (decision_label_logits).

Most tests use a tiny word-level tokenizer and a tiny random Llama, so they need no network access. The tests
against Strands Decider v2 read its codes and readout fixtures from a clone of strands-decider, and are skipped
unless HMF_STRANDS_DECIDER_DIR is set to it:

    HMF_STRANDS_DECIDER_DIR=path/to/strands-decider pytest tests/decision/model/test_decision_label_codes.py

The test of Gemma 4's own tokenizer also needs HMF_GEMMA4_TOKENIZER, a folder with a Gemma 4 tokenizer (e.g., a
downloaded google/gemma-4-E2B-it).
"""

import base64
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, LlamaConfig, PreTrainedTokenizerFast

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers hybrid and decision models
from hmf.data.decision_prompt import (
    GEMMA4_CONTROL_TOKEN_IDS,
    OptionLabels,
    check_code_token_ids,
    check_gemma4_control_tokens,
    letter_codes,
)
from hmf.data.decision_teachers import DecisionModelTeacher, DecisionTeacherPrompt
from hmf.eval.decision.metrics import apply_temperature
from hmf.eval.decision.predictor import DecisionPredictor, head_label_codes, head_label_token_ids
from hmf.model.hybrid_zoo.models.decision.configuration_decision import DecisionConfig
from hmf.model.hybrid_zoo.models.decision.modeling_decision import (
    DecisionModel,
    LabelHead,
    LabelPointerHead,
    masked_log_softmax,
)


LETTERS = [chr(ord("A") + i) for i in range(26)]
CONTROL_TOKENS = ["<bos>", "<|turn>", "<turn|>"]
STRANDS_DIR = os.environ.get("HMF_STRANDS_DECIDER_DIR")
GEMMA4_TOKENIZER = os.environ.get("HMF_GEMMA4_TOKENIZER")
needs_strands = pytest.mark.skipif(STRANDS_DIR is None, reason="set HMF_STRANDS_DECIDER_DIR to a strands-decider clone")


def _tiny_tokenizer() -> PreTrainedTokenizerFast:
    """A word-level tokenizer with the letters A to Z, the code AA, and a few control tokens, as special tokens."""
    words = ["[UNK]", "[PAD]", *[f"tok{i}" for i in range(30)], *LETTERS, "AA"]
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.add_special_tokens({"additional_special_tokens": CONTROL_TOKENS})
    return tokenizer


def _control_token_ids(tokenizer) -> dict:
    return {token: tokenizer.convert_tokens_to_ids(token) for token in CONTROL_TOKENS}


def _ids(tokenizer, codes) -> list:
    return [tokenizer.convert_tokens_to_ids(code) for code in codes]


def _strands_codes_module():
    """Strands Decider's core/codes.py, loaded on its own, which needs nothing but the standard library."""
    path = Path(STRANDS_DIR) / "src" / "strands_decider" / "core" / "codes.py"
    spec = importlib.util.spec_from_file_location("strands_decider_codes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strands_fixture(name: str) -> dict:
    return json.loads((Path(STRANDS_DIR) / "tests" / "fixtures" / "core" / name).read_text(encoding="utf-8"))


# Tests of the codes and token ids that the config saves


def test_config_takes_number_of_labels_from_codes():
    config = DecisionConfig(decision_head_type="label_trained", decision_label_codes=("B", "A", "C"))
    assert config.decision_label_codes == ["B", "A", "C"]
    assert config.decision_num_labels == 3
    assert config.decision_label_logits == "float32"


def test_config_without_codes_keeps_tokenizer_codes():
    config = DecisionConfig(decision_head_type="label", decision_num_labels=5)
    assert config.decision_label_codes is None and config.decision_num_labels == 5
    assert config.decision_label_logits == "float32"
    # A config saved before decision_label_codes and decision_label_logits existed loads with their defaults
    saved = config.to_dict()
    del saved["decision_label_codes"], saved["decision_label_logits"]
    loaded = DecisionConfig.from_dict(saved)
    assert loaded.decision_label_codes is None and loaded.decision_label_logits == "float32"


def test_config_checks_codes_and_logits():
    with pytest.raises(ValueError, match="there are 3 `decision_label_codes`"):
        DecisionConfig(decision_head_type="label", decision_num_labels=4, decision_label_codes=["A", "B", "C"])
    with pytest.raises(ValueError, match="distinct"):
        DecisionConfig(decision_head_type="label", decision_label_codes=["A", "B", "A"])
    with pytest.raises(ValueError, match="non-empty strings"):
        DecisionConfig(decision_head_type="label", decision_label_codes=["A", ""])
    with pytest.raises(ValueError, match="at least 2"):
        DecisionConfig(decision_head_type="label", decision_label_codes=["A"])
    with pytest.raises(ValueError, match="are for the label heads"):
        DecisionConfig(decision_label_codes=["A", "B"])
    with pytest.raises(ValueError, match="are for the label heads"):
        DecisionConfig(decision_label_logits="bfloat16")
    with pytest.raises(ValueError, match="decision_label_logits"):
        DecisionConfig(decision_head_type="label", decision_num_labels=2, decision_label_logits="float16")


def test_config_checks_token_ids():
    config = DecisionConfig(
        decision_head_type="label", decision_label_codes=["A", "B"], decision_label_token_ids=(7, 9)
    )
    assert config.decision_label_token_ids == [7, 9]
    assert DecisionConfig(decision_head_type="label", decision_label_codes=["A", "B"]).decision_label_token_ids is None
    with pytest.raises(ValueError, match="need `decision_label_codes`"):
        DecisionConfig(decision_head_type="label", decision_num_labels=2, decision_label_token_ids=[7, 9])
    with pytest.raises(ValueError, match="2 `decision_label_codes` but 3 `decision_label_token_ids`"):
        DecisionConfig(decision_head_type="label", decision_label_codes=["A", "B"], decision_label_token_ids=[7, 9, 11])
    with pytest.raises(ValueError, match="must be ints"):
        DecisionConfig(decision_head_type="label", decision_label_codes=["A", "B"], decision_label_token_ids=[7, "9"])
    with pytest.raises(ValueError, match="must be distinct"):
        DecisionConfig(decision_head_type="label", decision_label_codes=["A", "B"], decision_label_token_ids=[7, 7])


# Tests of option labels that come from the model's codes


def test_option_labels_use_model_codes():
    labels = OptionLabels("letters", _tiny_tokenizer(), codes=["B", "A", "C"])
    assert labels(2) == ["B", "A"] and labels(3) == ["B", "A", "C"]
    with pytest.raises(ValueError, match="more than the 3 letter codes"):
        labels(4)
    # The model's codes need no tokenizer, and a model without codes gets the tokenizer's
    assert OptionLabels("letters", codes=["B", "A"])(2) == ["B", "A"]
    assert OptionLabels("letters", _tiny_tokenizer())(27) == LETTERS + ["AA"]
    with pytest.raises(ValueError, match="cannot label options with numbers"):
        OptionLabels("numbers", codes=["A", "B"])


def test_option_labels_check_saved_token_ids():
    tokenizer = _tiny_tokenizer()
    assert OptionLabels("letters", tokenizer, codes=["B", "A"], token_ids=_ids(tokenizer, ["B", "A"]))(2) == ["B", "A"]
    with pytest.raises(ValueError, match="not the tokenizer the model was made with"):
        OptionLabels("letters", tokenizer, codes=["B", "A"], token_ids=_ids(tokenizer, ["A", "B"]))
    with pytest.raises(ValueError, match="needs one"):
        OptionLabels("letters", codes=["B", "A"], token_ids=[1, 2])
    with pytest.raises(ValueError, match="need the codes"):
        OptionLabels("letters", tokenizer, token_ids=[1, 2])


def test_option_labels_refuse_256th_option():
    codes = [f"c{i}" for i in range(255)]
    labels = OptionLabels("letters", codes=codes)
    assert labels(255) == codes
    with pytest.raises(ValueError, match="256 options, more than the 255 letter codes"):
        labels(256)


def test_teacher_prompt_labels_options_with_model_codes():
    prompt = DecisionTeacherPrompt("strands", option_labels="letters", label_codes=["C", "A", "B"])
    row = {"kind": "choice", "state": "tok1", "instructions": "tok2",
           "options": [["tok3", None], ["tok4", None], ["tok5", None]]}
    rendered = prompt.render(_tiny_tokenizer(), {**row, "options": [tuple(o) for o in row["options"]]})
    assert [rendered.text[start:end] for start, end in rendered.option_spans] == ["C. tok3", "A. tok4", "B. tok5"]


SAVED_CODES = ["C", "A", "B", "D"]


def _save_model(folder, token_ids) -> str:
    """A tiny random decision model saved in folder, whose trained label head saves SAVED_CODES with token_ids."""
    tokenizer = _tiny_tokenizer()
    text_config = LlamaConfig(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, pad_token_id=tokenizer.pad_token_id,
    )
    config = DecisionConfig(
        text_config=text_config, decision_head_type="label_trained", decision_label_codes=SAVED_CODES,
        decision_label_token_ids=token_ids, decision_label_logits="bfloat16",
    )
    torch.manual_seed(0)
    model = DecisionModel(config)
    model.decision_head.copy_rows(torch.randn(4, 16))
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return str(folder)


@pytest.fixture(scope="module")
def saved_model(tmp_path_factory):
    """A tiny random decision model that saves the codes C, A, B, and D with their token ids."""
    return _save_model(tmp_path_factory.mktemp("decision_model"), _ids(_tiny_tokenizer(), SAVED_CODES))


def test_saved_codes_reload(saved_model):
    config = DecisionConfig.from_pretrained(saved_model)
    assert config.decision_label_codes == ["C", "A", "B", "D"] and config.decision_num_labels == 4
    assert config.decision_label_logits == "bfloat16"
    assert head_label_codes(saved_model) == ["C", "A", "B", "D"]
    assert config.decision_label_token_ids == _ids(_tiny_tokenizer(), SAVED_CODES)
    assert head_label_token_ids(saved_model) == config.decision_label_token_ids


def test_predictor_asks_with_saved_codes(saved_model):
    predictor = DecisionPredictor(saved_model, device="cpu", dtype=torch.float32, calibration=None)
    tokenizer = AutoTokenizer.from_pretrained(saved_model)
    row = {"kind": "choice", "state": "tok1", "instructions": "tok2", "options": [("tok3", None), ("tok4", None)]}
    rendered = predictor.model.prompt.render(tokenizer, row)
    assert [rendered.text[start:end] for start, end in rendered.option_spans] == ["C. tok3", "A. tok4"]
    assert predictor.model.model.decision_head.bf16_logits
    probabilities = predictor.probabilities([row], calibrated=False)[0]
    assert len(probabilities) == 2 and abs(sum(probabilities) - 1) < 1e-6


def test_model_with_other_token_ids_refuses_its_tokenizer(tmp_path):
    # Token ids that the saved tokenizer does not give its codes, as a model saved with another tokenizer would have
    folder = _save_model(tmp_path, _ids(_tiny_tokenizer(), ["A", "B", "C", "D"]))
    with pytest.raises(ValueError, match="not the tokenizer the model was made with"):
        DecisionModelTeacher(folder, "cpu", option_labels="letters", dtype=torch.float32)


# Tests of the checks of a tokenizer's token ids


def test_code_check_passes_on_right_ids():
    tokenizer = _tiny_tokenizer()
    check_code_token_ids(tokenizer, ["A", "B", "AA"], _ids(tokenizer, ["A", "B", "AA"]))


def test_code_check_refuses_wrong_ids():
    tokenizer = _tiny_tokenizer()
    ids = _ids(tokenizer, ["A", "B"])
    with pytest.raises(ValueError, match=r"as \{'B': \[\d+\]\}, not as the single tokens"):
        check_code_token_ids(tokenizer, ["A", "B"], [ids[0], ids[0]])
    # A code the tokenizer splits into two tokens
    with pytest.raises(ValueError, match=r"as \{'A B': \[\d+, \d+\]\}"):
        check_code_token_ids(tokenizer, ["A", "A B"], ids)
    with pytest.raises(ValueError, match="2 label codes but 1 token ids"):
        check_code_token_ids(tokenizer, ["A", "B"], ids[:1])


def test_gemma4_control_check_passes_on_right_ids():
    tokenizer = _tiny_tokenizer()
    check_gemma4_control_tokens(tokenizer, control_token_ids=_control_token_ids(tokenizer))


def test_gemma4_control_check_refuses_wrong_ids():
    tokenizer = _tiny_tokenizer()
    with pytest.raises(ValueError, match="control tokens are not Gemma 4's"):
        check_gemma4_control_tokens(tokenizer, control_token_ids={**_control_token_ids(tokenizer), "<bos>": 999})
    with pytest.raises(ValueError, match="control tokens are not Gemma 4's"):
        check_gemma4_control_tokens(tokenizer)


def test_gemma4_control_check_refuses_plain_added_tokens():
    tokenizer = _tiny_tokenizer()
    tokenizer.add_tokens(["plain"])
    with pytest.raises(ValueError, match=r"request text could match, e\.g\., \['plain'\]"):
        check_gemma4_control_tokens(tokenizer, control_token_ids=_control_token_ids(tokenizer))


# Tests of label logits rounded to bfloat16


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.bfloat16().float()


def test_bf16_logits_round_inputs_and_product_before_cap():
    torch.manual_seed(0)
    head = LabelHead(32, 6, softcap=30.0, logits_dtype="bfloat16")
    head.copy_rows(torch.randn(6, 32) * 4)
    states = torch.randn(3, 32) * 2
    mask = torch.ones(3, 6, dtype=torch.bool)
    expected = _bf16(_bf16(states) @ _bf16(head.rows).T)
    torch.testing.assert_close(head(states, None, mask), 30.0 * torch.tanh(expected / 30.0), rtol=0, atol=0)
    # In float32, the same head gives other logits
    head.bf16_logits = False
    assert not torch.equal(head(states, None, mask), 30.0 * torch.tanh(expected / 30.0))


def test_decision_model_passes_logits_dtype_to_head():
    text_config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                              num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    for head_type in ("label", "label_trained", "label_pointer"):
        for dtype in ("float32", "bfloat16"):
            config = DecisionConfig(text_config=text_config, decision_head_type=head_type, decision_num_labels=4,
                                    decision_label_logits=dtype, decision_head_dim=8)
            head = DecisionModel(config).decision_head
            label = head.label if isinstance(head, LabelPointerHead) else head
            assert label.bf16_logits == (dtype == "bfloat16")


# Tests against Strands Decider v2's codes and readout fixtures


@needs_strands
def test_codes_and_control_ids_match_strands():
    strands = _strands_codes_module()
    assert GEMMA4_CONTROL_TOKEN_IDS == strands.CONTROL_TOKEN_IDS
    fixture = _strands_fixture("decision_config.json")
    assert fixture["codes"] == list(strands.CODES) and fixture["token_ids"] == list(strands.CODE_TOKEN_IDS)
    config = DecisionConfig(decision_head_type="label_trained", decision_label_codes=fixture["codes"],
                            decision_label_token_ids=fixture["token_ids"],
                            decision_label_softcap=fixture["final_logit_softcapping"],
                            decision_label_logits="bfloat16")
    assert config.decision_num_labels == 255 and config.decision_label_token_ids == list(strands.CODE_TOKEN_IDS)
    labels = OptionLabels("letters", codes=config.decision_label_codes)
    assert labels(255) == list(strands.CODES)
    with pytest.raises(ValueError, match="more than the 255 letter codes"):
        labels(256)


@needs_strands
@pytest.mark.skipif(GEMMA4_TOKENIZER is None, reason="set HMF_GEMMA4_TOKENIZER to a Gemma 4 tokenizer's folder")
def test_gemma4_tokenizer_gives_strands_codes():
    strands = _strands_codes_module()
    tokenizer = AutoTokenizer.from_pretrained(GEMMA4_TOKENIZER)
    assert letter_codes(tokenizer)[:255] == list(strands.CODES)
    check_code_token_ids(tokenizer, strands.CODES, strands.CODE_TOKEN_IDS)
    check_gemma4_control_tokens(tokenizer)
    labels = OptionLabels("letters", tokenizer, codes=strands.CODES, token_ids=strands.CODE_TOKEN_IDS)
    assert labels(255) == list(strands.CODES)


@needs_strands
def test_bf16_logits_match_strands_readout_goldens():
    goldens = _strands_fixture("readout_goldens.json")
    bits = np.frombuffer(base64.b64decode(goldens["weight_bf16"]), "<u2").astype(np.uint32) << 16
    weight = torch.from_numpy(bits.view(np.float32).reshape(goldens["shape"]).copy())
    num_codes, hidden_size = goldens["shape"]
    softcap = goldens["final_logit_softcapping"]
    raw = LabelHead(hidden_size, num_codes, logits_dtype="bfloat16")
    capped = LabelHead(hidden_size, num_codes, softcap=softcap, logits_dtype="bfloat16")
    raw.copy_rows(weight)
    capped.copy_rows(weight)
    for case in goldens["cases"]:
        states = torch.tensor([case["hidden"]], dtype=torch.float32)
        z = raw(states, None, torch.ones(1, num_codes, dtype=torch.bool))[0]
        assert z.tolist() == case["z"], case["name"]
        for k, want in case["probabilities"].items():
            mask = torch.ones(1, int(k), dtype=torch.bool)
            log_probs = masked_log_softmax(capped(states, None, mask), mask)[0].tolist()
            got = apply_temperature(log_probs, float(case["temperature"]))
            # Strands Decider divides by the temperature in float32 and HMF in float64, so at T = 0.05, where the
            # scores reach 600, float32's rounding of the scores moves the probabilities by up to about 2e-5 of
            # their value
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-7, err_msg=f"{case['name']}, k={k}")
