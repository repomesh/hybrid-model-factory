"""
Tests for the decision server's behavior with a converted Strands Decider v2 model (eval/decision/server.py): prompts
longer than the window refused with status 422 when the model's decision_prompt.json says too_long: refuse (or the
server's too_long option does), questions whose type is inferred from their criteria, requests with images refused,
and usage that counts the state once per request. Models without too_long keep shortening long states.

The model is a tiny random Gemma 4 decision model with prefix_bidir attention and a label head, saved as the
converter saves one, with a tiny word-level tokenizer that has Gemma 4's control-token ids. The tests run on the CPU.
"""

import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers decision models
from hmf.data.decision_prompt import GEMMA4_CONTROL_TOKEN_IDS
from hmf.eval.decision.predictor import DecisionPredictor, save_prompt_settings
from hmf.eval.decision.server import (
    DecisionRequest,
    DecisionServer,
    WindowError,
    create_app,
    input_tokens,
    question_row,
)
from hmf.model.hybrid_zoo.models.decision.configuration_decision import DecisionConfig
from hmf.model.hybrid_zoo.models.decision.modeling_decision import DecisionModel


LETTERS = [chr(ord("A") + i) for i in range(26)]
WORDS = ["user", "model", "state", "question", "options", "type", "choice", "noul", "score", "Answer", "with",
         "the", "code", "of", "one", "option", *[f"tok{i}" for i in range(40)], *LETTERS]
VOCAB = max(GEMMA4_CONTROL_TOKEN_IDS.values()) + 1
CODES = LETTERS[:5]
WINDOW = 120
QUESTIONS = {
    "yes_no": {"type": "noul", "instructions": "tok1 tok2", "criteria": {"true": "tok3"}},
    "pick": {"type": "choice", "instructions": "tok4", "criteria": {"tok5": "tok6", "tok7": None, "tok8": "tok9"}},
    "rate": {"type": "score", "instructions": "tok10", "criteria": ["tok11", "tok12", "tok13"]},
}
LONG_STATE = " ".join(f"tok{i % 30}" for i in range(300))


def _tokenizer() -> PreTrainedTokenizerFast:
    """A word-level tokenizer, in which every word or punctuation run is one token, with Gemma 4's control ids."""
    vocab = {"[UNK]": 0, "[PAD]": 1, **{word: 10 + i for i, word in enumerate(WORDS)}, **GEMMA4_CONTROL_TOKEN_IDS}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.add_special_tokens({"additional_special_tokens": list(GEMMA4_CONTROL_TOKEN_IDS)})
    return tokenizer


def _save_model(folder, too_long) -> str:
    """Saves a tiny random Gemma 4 decision model with prefix_bidir attention, and its prompt settings."""
    tokenizer = _tokenizer()
    text_config = Gemma4TextConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, global_head_dim=16,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"], sliding_window=4,
        num_kv_shared_layers=0, hidden_size_per_layer_input=4, vocab_size_per_layer_input=VOCAB,
        max_position_embeddings=1024, pad_token_id=1, bos_token_id=2, eos_token_id=1,
    )
    config = DecisionConfig(
        text_config=text_config, decision_head_type="label_trained", decision_label_codes=CODES,
        decision_label_token_ids=[tokenizer.convert_tokens_to_ids(code) for code in CODES],
        decision_label_logits="bfloat16", decision_attention="prefix_bidir",
    )
    torch.manual_seed(0)
    model = DecisionModel(config)
    model.decision_head.copy_rows(torch.randn(len(CODES), 32))
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    save_prompt_settings(str(folder), "strands_chat", False, WINDOW, "letters", too_long=too_long)
    return str(folder)


@pytest.fixture(scope="module")
def refusing_model(tmp_path_factory) -> str:
    """The model saved as the converter saves one, with too_long: refuse."""
    return _save_model(tmp_path_factory.mktemp("refusing"), too_long="refuse")


@pytest.fixture(scope="module")
def shortening_model(tmp_path_factory) -> str:
    """The same model, saved without too_long, as models trained in HMF are."""
    return _save_model(tmp_path_factory.mktemp("shortening"), too_long=None)


def _server(model_dir: str, **kwargs) -> DecisionServer:
    return DecisionServer(DecisionPredictor(model_dir, device="cpu", dtype=torch.float32, calibration=None), **kwargs)


# Tests of prompts longer than the window


def test_long_prompt_is_refused_when_model_says_so(refusing_model):
    server = _server(refusing_model)
    assert server.too_long == "refuse" and server.health()["too_long"] == "refuse"
    with pytest.raises(WindowError, match=r"question 'pick': prompt of \d+ tokens \(\d+ state \+ \d+ question\) "
                                          rf"exceeds the limit of {WINDOW} tokens"):
        server.answer(DecisionRequest(state=LONG_STATE, questions={"pick": QUESTIONS["pick"]}))
    assert set(server.answer(DecisionRequest(state="tok1", questions=QUESTIONS))["answers"]) == set(QUESTIONS)


def test_long_prompt_gets_422_and_is_not_shortened(refusing_model):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    server = _server(refusing_model)
    shortened = []
    shorten = server._shorten_state

    def recording_shorten(row):
        shortened.append(row)
        return shorten(row)

    server._shorten_state = recording_shorten
    body = {"state": LONG_STATE, "questions": QUESTIONS}
    response = TestClient(create_app(server)).post("/v1/systemone", json=body)
    assert response.status_code == 422 and f"exceeds the limit of {WINDOW} tokens" in response.json()["detail"]
    assert shortened == []


def test_too_long_option_overrides_model(refusing_model, shortening_model):
    shortened = _server(refusing_model, too_long="shorten")
    reply = shortened.answer(DecisionRequest(state=LONG_STATE, questions=QUESTIONS))
    assert set(reply["answers"]) == set(QUESTIONS)
    refused = _server(shortening_model, too_long="refuse")
    with pytest.raises(WindowError, match="exceeds the limit"):
        refused.answer(DecisionRequest(state=LONG_STATE, questions=QUESTIONS))
    with pytest.raises(ValueError, match="too_long must be one of"):
        _server(shortening_model, too_long="cut")
    with pytest.raises(ValueError, match="cannot go with too_long='shorten'"):
        _server(shortening_model, too_long="shorten", strict_window=True)


def test_model_without_too_long_still_shortens(shortening_model):
    server = _server(shortening_model)
    assert server.too_long == "shorten" and not server.strict_window
    question = DecisionRequest(state="", questions=QUESTIONS).questions["pick"]
    rendered, row = server._render(question_row(LONG_STATE, question))
    [encoded] = server._encode([rendered], [row])
    assert len(encoded.input_ids) <= WINDOW and encoded.prefix_end is not None
    reply = server.answer(DecisionRequest(state=LONG_STATE, questions=QUESTIONS))
    assert set(reply["answers"]) == set(QUESTIONS)


# Tests of the request schema


def test_missing_type_is_inferred_from_criteria():
    request = DecisionRequest(state="s", questions={
        "bare": {"instructions": "q"},
        "noul": {"instructions": "q", "criteria": {"true": "yes"}},
        "empty": {"instructions": "q", "criteria": {}},
        "choice": {"instructions": "q", "criteria": {"a": None, "b": "x"}},
        "score": {"instructions": "q", "criteria": ["low", "high"]},
        "given": {"type": "choice", "instructions": "q", "criteria": {"true": None, "false": None}},
    })
    kinds = {name: question.type for name, question in request.questions.items()}
    assert kinds == {"bare": "noul", "noul": "noul", "empty": "noul", "choice": "choice", "score": "score",
                     "given": "choice"}


def test_request_without_type_is_answered_and_bad_criteria_refused(refusing_model):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(create_app(_server(refusing_model)))
    questions = {name: {k: v for k, v in question.items() if k != "type"} for name, question in QUESTIONS.items()}
    reply = client.post("/v1/systemone", json={"state": "tok1", "questions": questions}).json()
    assert {name: answer["type"] for name, answer in reply["answers"].items()} == {
        "yes_no": "noul", "pick": "choice", "rate": "score"}
    response = client.post("/v1/systemone", json={"state": "s", "questions": {"q": {"instructions": "q",
                                                                                     "criteria": "text"}}})
    assert response.status_code == 422 and "cannot tell the question's type from its criteria" in response.text


def test_images_are_refused(refusing_model):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    server = _server(refusing_model)
    assert server.health()["inputs"] == ["text"]
    body = {"state": "tok1", "questions": {"q": QUESTIONS["pick"]}, "images": ["iVBORw0KGgo="]}
    response = TestClient(create_app(server)).post("/v1/systemone", json=body)
    assert response.status_code == 422 and "images are not supported" in response.text


# Tests of usage and of answers given together


def test_usage_counts_state_once(refusing_model):
    server = _server(refusing_model)
    request = DecisionRequest(state="tok1 tok2 tok3 tok4 tok5 tok6", questions=QUESTIONS)
    rendered, rows = zip(*(server._render(question_row(request.state, q)) for q in request.questions.values()))
    encoded = server._encode(list(rendered), list(rows))
    state_len = encoded[0].prefix_end
    assert all(e.prefix_end == state_len for e in encoded)
    expected = state_len + sum(len(e.input_ids) - state_len for e in encoded)
    assert server.answer(request)["usage"]["input_tokens"] == expected == input_tokens(encoded)
    assert expected < sum(len(e.input_ids) for e in encoded)


def test_answer_does_not_change_with_other_questions(refusing_model):
    server = _server(refusing_model)
    together = server.answer(DecisionRequest(state="tok1 tok2 tok3", questions=QUESTIONS))["answers"]
    for name, question in QUESTIONS.items():
        alone = server.answer(DecisionRequest(state="tok1 tok2 tok3", questions={name: question}))["answers"][name]
        assert json.dumps(alone, sort_keys=True) == json.dumps(together[name], sort_keys=True), name
