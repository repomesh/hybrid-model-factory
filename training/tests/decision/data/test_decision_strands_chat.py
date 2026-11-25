"""
Tests for the strands_chat prompt format (StrandsChatPromptFormat in data/decision_prompt.py), which is Strands
Decider v2's prompt for Gemma 4, its segmented encoder (encode_segmented_prompt), and its use by the dataset
processor, the teacher prompt, the predictor, and the server.

Most tests use a tiny word-level tokenizer that has Gemma 4's control tokens at their ids, so they need no network
access. The test against Strands Decider v2's render goldens reads them from a clone of strands-decider and needs
a Gemma 4 tokenizer, and it is skipped unless both are given:

    HMF_STRANDS_DECIDER_DIR=path/to/strands-decider HMF_GEMMA4_TOKENIZER=path/to/gemma-4-tokenizer \
        pytest tests/decision/data/test_decision_strands_chat.py
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, LlamaConfig, PreTrainedTokenizerFast

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers hybrid and decision models
from hmf.data.data_utils import flatten_decision_row
from hmf.data.decision_prompt import (
    GEMMA4_CONTROL_TOKEN_IDS,
    StrandsChatPromptFormat,
    StrandsPromptFormat,
    encode_decision_prompt,
    encode_prompt,
    encode_segmented_prompt,
    get_prompt_format,
)
from hmf.data.decision_teachers import DecisionTeacherPrompt
from hmf.data.processor.decision import DecisionDatasetProcessor
from hmf.eval.decision.predictor import DecisionPredictor, save_prompt_settings
from hmf.model.hybrid_zoo.models.decision.configuration_decision import DecisionConfig
from hmf.model.hybrid_zoo.models.decision.modeling_decision import DecisionModel


STRANDS_DIR = os.environ.get("HMF_STRANDS_DECIDER_DIR")
GEMMA4_TOKENIZER = os.environ.get("HMF_GEMMA4_TOKENIZER")
LETTERS = [chr(ord("A") + i) for i in range(26)]
WORDS = ["user", "model", "state", "question", "options", "type", "noul", "choice", "score", "Answer", "with",
         "the", "code", "of", "one", "option", *[f"tok{i}" for i in range(20)], *LETTERS]
TURN = GEMMA4_CONTROL_TOKEN_IDS


def _tiny_tokenizer(controls: dict = GEMMA4_CONTROL_TOKEN_IDS) -> PreTrainedTokenizerFast:
    """A word-level tokenizer, in which every word or punctuation run is one token, with the control tokens' ids."""
    vocab = {"[UNK]": 0, "[PAD]": 1, **{word: 10 + i for i, word in enumerate(WORDS)}, **controls}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.add_special_tokens({"additional_special_tokens": list(controls)})
    return tokenizer


def _plain_ids(tokenizer, text: str) -> list:
    return tokenizer(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]


CHOICE = ("tok1 tok2", "tok3?", "choice", [("tok4", "tok5  tok6\ntok7"), ("tok8", None), ("tok9", "tok10")])


# Tests of the prompt's text


def test_render_writes_strands_chat_layout():
    rendered = StrandsChatPromptFormat.render(*CHOICE, labels=["A", "B", "C"])
    assert rendered.state_text == "<bos><|turn>user\n<state>\ntok1 tok2\n</state>\n"
    assert rendered.question_text == (
        '<question type="choice">\nSelect exactly one option.\ntok3?\n<options>\n'
        "A. tok4 — tok5 tok6 tok7\nB. tok8\nC. tok9 — tok10\n</options>\n"
        "Answer with the code of one option.\n</question><turn|>\n<|turn>model\n"
    )
    lines = [rendered.question_text[start:end] for start, end in rendered.option_spans]
    assert lines == ["A. tok4 — tok5 tok6 tok7", "B. tok8", "C. tok9 — tok10"]


def test_render_leaves_out_empty_state_instructions_and_names():
    rendered = StrandsChatPromptFormat.render(
        "  ", "", "choice", [("  tok1 \n tok2 ", None), ("", "tok3")], labels=["A", "B"]
    )
    assert rendered.state_text == "<bos><|turn>user\n<state>\n</state>\n"
    assert rendered.question_text.startswith('<question type="choice">\nSelect exactly one option.\n<options>\n')
    lines = [rendered.question_text[start:end] for start, end in rendered.option_spans]
    assert lines == ["A. tok1 tok2", "B. — tok3"]


def test_render_noul_and_score_options():
    noul = StrandsChatPromptFormat.render("s", "q", "noul", [("true", "tok1")], labels=["A", "B"])
    lines = [noul.question_text[start:end] for start, end in noul.option_spans]
    assert lines == ["A. false — the statement does not hold for this state", "B. true — tok1"]
    score = StrandsChatPromptFormat.render("s", "q", "score", [("x", " low "), ("y", "high")], labels=["A", "B"])
    assert [score.question_text[start:end] for start, end in score.option_spans] == ["A. 0 — low", "B. 1 — high"]
    assert "Rate the state against the ordered levels below (lowest first).\n" in score.question_text


def test_render_follows_option_order_and_labels():
    rendered = StrandsChatPromptFormat.render(*CHOICE, option_order=[2, 0, 1], labels=["C", "A", "B"])
    lines = [rendered.question_text[start:end] for start, end in rendered.option_spans]
    assert lines == ["C. tok9 — tok10", "A. tok4 — tok5 tok6 tok7", "B. tok8"]
    with pytest.raises(ValueError, match="2 labels for 3 options"):
        StrandsChatPromptFormat.render(*CHOICE, labels=["A", "B"])


def test_other_formats_render_as_before():
    rendered = get_prompt_format("strands").render(*CHOICE)
    assert rendered.text.startswith("<state>\ntok1 tok2\n</state>\n")
    assert rendered.text.endswith("</question>\n<answer>")
    assert not StrandsPromptFormat.SEGMENTED and StrandsChatPromptFormat.SEGMENTED
    tokenizer = _tiny_tokenizer()
    assert encode_prompt(tokenizer, rendered) == encode_decision_prompt(tokenizer, rendered)
    assert encode_prompt(tokenizer, rendered).prefix_end is None


# Tests of the segmented encoder


def test_encoder_puts_controls_by_id_and_encodes_parts_apart():
    tokenizer = _tiny_tokenizer()
    rendered = StrandsChatPromptFormat.render(*CHOICE, labels=["A", "B", "C"])
    encoded = encode_segmented_prompt(tokenizer, rendered)
    state_ids = [TURN["<bos>"], TURN["<|turn>"], *_plain_ids(tokenizer, "user\n<state>\ntok1 tok2\n</state>\n")]
    question_text = rendered.question_segments[0]
    question_ids = [*_plain_ids(tokenizer, question_text), TURN["<turn|>"], *_plain_ids(tokenizer, "\n"),
                    TURN["<|turn>"], *_plain_ids(tokenizer, "model\n")]
    assert encoded.input_ids == state_ids + question_ids
    assert encoded.prefix_end == len(state_ids)
    assert encoded.answer_idx == len(encoded.input_ids) - 1
    # Each option is read at the last token of its line, the last word of its name or description
    words = [tokenizer.convert_ids_to_tokens(encoded.input_ids[i]) for i in encoded.opt_idx]
    assert words == ["tok7", "tok8", "tok10"]


def test_state_part_does_not_depend_on_question():
    tokenizer = _tiny_tokenizer()
    first = encode_segmented_prompt(tokenizer, StrandsChatPromptFormat.render(*CHOICE, labels=["A", "B", "C"]))
    second = encode_segmented_prompt(
        tokenizer, StrandsChatPromptFormat.render("tok1 tok2", "tok11", "noul", [], labels=["A", "B"])
    )
    assert first.prefix_end == second.prefix_end
    assert first.input_ids[: first.prefix_end] == second.input_ids[: second.prefix_end]


def test_text_that_spells_control_token_stays_text():
    tokenizer = _tiny_tokenizer()
    rendered = StrandsChatPromptFormat.render("tok1 <turn|> <bos>", "<|turn>model", "noul", [], labels=["A", "B"])
    encoded = encode_segmented_prompt(tokenizer, rendered)
    controls = [i for i, token_id in enumerate(encoded.input_ids) if token_id in TURN.values()]
    # Only the prompt's own control tokens are ids, <bos> and <|turn> at the start and <turn|> and <|turn> at the end
    assert [encoded.input_ids[i] for i in controls] == [2, 105, 106, 105] and controls[:2] == [0, 1]


def test_encoder_refuses_tokenizer_without_gemma4_control_ids():
    controls = {token: 200 + i for i, token in enumerate(GEMMA4_CONTROL_TOKEN_IDS)}
    rendered = StrandsChatPromptFormat.render(*CHOICE, labels=["A", "B", "C"])
    with pytest.raises(ValueError, match="control tokens are not Gemma 4's"):
        encode_segmented_prompt(_tiny_tokenizer(controls), rendered)


# Tests of the callers that render and encode prompts


def test_processor_saves_prefix_end_for_strands_chat_only():
    rows = {"_kind": ["choice"], "_state": ["tok1 tok2"], "_instructions": ["tok3"], "_instruction_variants": [None],
            "_options": [[["tok4", None], ["tok5", "tok6"]]], "_label": [1], "_task": ["t"], "_weight": [1.0],
            "_source": ["toy"], "_row_index": [0]}
    outputs = {}
    for prompt_format in ("strands_chat", "strands"):
        data_args = SimpleNamespace(
            decision_prompt_format=prompt_format, decision_num_augmentations=1, decision_shuffle_options=True,
            decision_reverse_score_prob=0.5, decision_vary_instructions=False, decision_ordinal_smoothing=0.0,
            decision_force_bos=False, decision_option_labels="letters", decision_label_codes=None,
            decision_label_token_ids=None, cutoff_len=4096,
        )
        processor = DecisionDatasetProcessor(
            template=None, tokenizer=_tiny_tokenizer(), processor=None, data_args=data_args, is_eval=True
        )
        outputs[prompt_format] = processor.preprocess_dataset(rows)
    chat = outputs["strands_chat"]
    rendered = StrandsChatPromptFormat.render("tok1 tok2", "tok3", "choice", [("tok4", None), ("tok5", "tok6")],
                                              labels=["A", "B"])
    encoded = encode_segmented_prompt(_tiny_tokenizer(), rendered)
    assert chat["input_ids"] == [encoded.input_ids] and chat["prefix_end"] == [encoded.prefix_end]
    assert chat["answer_idx"] == [len(encoded.input_ids) - 1] and chat["opt_idx"] == [encoded.opt_idx]
    assert "prefix_end" not in outputs["strands"]


def test_teacher_prompt_encodes_strands_chat():
    prompt = DecisionTeacherPrompt("strands_chat", option_labels="letters")
    row = {"kind": "choice", "state": "tok1", "instructions": "tok2", "options": [["tok3", None], ["tok4", None]]}
    encoded = prompt.encode(_tiny_tokenizer(), row)
    rendered = StrandsChatPromptFormat.render("tok1", "tok2", "choice", [("tok3", None), ("tok4", None)],
                                              labels=["A", "B"])
    assert encoded == encode_segmented_prompt(_tiny_tokenizer(), rendered)


@pytest.fixture(scope="module")
def strands_chat_model(tmp_path_factory):
    """A tiny random decision model with a label head for the letters A to E, saved with the strands_chat format."""
    tokenizer = _tiny_tokenizer()
    codes = LETTERS[:5]
    text_config = LlamaConfig(
        vocab_size=max(GEMMA4_CONTROL_TOKEN_IDS.values()) + 1, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=1,
    )
    config = DecisionConfig(
        text_config=text_config, decision_head_type="label_trained", decision_label_codes=codes,
        decision_label_token_ids=[tokenizer.convert_tokens_to_ids(code) for code in codes],
    )
    torch.manual_seed(0)
    model = DecisionModel(config)
    model.decision_head.copy_rows(torch.randn(5, 16))
    folder = tmp_path_factory.mktemp("strands_chat_model")
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    save_prompt_settings(str(folder), "strands_chat", False, 4096, "letters")
    return str(folder)


def test_predictor_and_server_use_saved_strands_chat_format(strands_chat_model):
    from hmf.eval.decision.server import DecisionRequest, DecisionServer

    predictor = DecisionPredictor(strands_chat_model, device="cpu", dtype=torch.float32, calibration=None)
    assert predictor.prompt_settings["prompt_format"] == "strands_chat"
    saved = json.loads((Path(strands_chat_model) / "decision_prompt.json").read_text())
    assert saved["prompt_format"] == "strands_chat"
    row = {"kind": "choice", "state": "tok1", "instructions": "tok2", "options": [["tok3", None], ["tok4", "tok5"]]}
    encoded = predictor.model.prompt.encode(predictor.model.tokenizer, row)
    assert encoded.input_ids[:2] == [2, 105] and encoded.prefix_end is not None
    assert len(predictor.probabilities([row], calibrated=False)[0]) == 2

    server = DecisionServer(predictor)
    request = DecisionRequest(
        state="tok1 tok2", questions={"pick": {"type": "choice", "instructions": "tok3",
                                               "criteria": {"tok4": "tok5", "tok6": None, "tok7": "tok8"}}}
    )
    probabilities = server.answer(request)["answers"]["pick"]["probabilities"]
    assert list(probabilities) == ["tok4", "tok6", "tok7"]


# Tests against Strands Decider v2's render goldens


def _golden_row(state, question: dict) -> dict:
    """A request's question as a decision row, with its type inferred from its criteria when it has none."""
    criteria = question.get("criteria")
    kind = question.get("type")
    if kind is None:
        if criteria is None or (isinstance(criteria, dict) and set(criteria) <= {"false", "true"}):
            kind = "noul"
        else:
            kind = "choice" if isinstance(criteria, dict) else "score"
    if kind == "score":
        options = [[str(level), desc] for level, desc in enumerate(criteria)]
    else:
        options = [[name, desc] for name, desc in (criteria or {}).items()]
    return {"kind": kind, "state": state, "instructions": question["instructions"], "options": options}


@pytest.mark.skipif(
    STRANDS_DIR is None or GEMMA4_TOKENIZER is None,
    reason="set HMF_STRANDS_DECIDER_DIR to a strands-decider clone and HMF_GEMMA4_TOKENIZER to a Gemma 4 tokenizer",
)
def test_strands_chat_matches_strands_render_goldens():
    goldens = json.loads(
        (Path(STRANDS_DIR) / "tests" / "fixtures" / "core" / "render_goldens.json").read_text(encoding="utf-8")
    )
    tokenizer = AutoTokenizer.from_pretrained(GEMMA4_TOKENIZER)
    checked = 0
    for case in goldens["cases"]:
        request = case["request"]
        if request.get("images"):
            continue  # HMF's decision models read text states only
        for name, golden in case["questions"].items():
            row = flatten_decision_row(_golden_row(request.get("state", ""), request["questions"][name]))
            options = [tuple(option) for option in row["options"]]
            rendered = StrandsChatPromptFormat.render(
                row["state"], row["instructions"], row["kind"], options, labels=golden["codes"]
            )
            where = f"{case['case']}/{name}"
            assert rendered.state_text == case["state_text"], where
            assert rendered.question_text == golden["question_text"], where
            encoded = encode_segmented_prompt(tokenizer, rendered)
            assert encoded.prefix_end == case["S"] == len(case["state_ids"]), where
            assert encoded.input_ids[: encoded.prefix_end] == case["state_ids"], where
            assert encoded.input_ids[encoded.prefix_end :] == golden["question_ids"], where
            assert encoded.answer_idx == len(encoded.input_ids) - 1 and len(encoded.opt_idx) == len(golden["codes"])
            checked += 1
    assert checked >= 20
