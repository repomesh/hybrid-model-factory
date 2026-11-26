"""
Tests for prefix_end, the length of each prompt's state part, which the strands_chat prompt format gives and
decision_attention: prefix_bidir reads, from the collator and the trainer to the decision-model teacher, the
predictor, and the server, and for the refusals of prefix_bidir models given prompts without it.

The end-to-end tests train, evaluate, and serve a tiny Gemma 4 decision model with prefix_bidir attention and a
label head, with a tiny word-level tokenizer that has Gemma 4's control tokens at their ids. They run on the CPU
(use_cpu in training and device "cpu" for the predictor), so they need no GPU, and their float32 comparisons are
exact up to the order of sums.
"""

import json
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset, load_from_disk
from safetensors.torch import load_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers hybrid and decision models
from hmf.data import DecisionDataCollator
from hmf.data.decision_prompt import GEMMA4_CONTROL_TOKEN_IDS
from hmf.data.decision_teachers import DecisionModelTeacher, batch_prefix_end
from hmf.eval.decision.metrics import apply_temperature
from hmf.eval.decision.predictor import DecisionPredictor, save_prompt_settings
from hmf.model.hybrid_zoo.models.decision.configuration_decision import DecisionConfig
from hmf.model.hybrid_zoo.models.decision.modeling_decision import DecisionModel
from hmf.train.decision import workflow
from hmf.train.decision.trainer import MODEL_INPUTS, model_inputs
from hmf.train.tuner import run_exp


LETTERS = [chr(ord("A") + i) for i in range(26)]
WORDS = ["user", "model", "state", "question", "options", "type", "choice", "Answer", "with", "the", "code", "of",
         "one", "option", *[f"tok{i}" for i in range(40)], *LETTERS]
VOCAB = max(GEMMA4_CONTROL_TOKEN_IDS.values()) + 1
CODES = LETTERS[:5]


def _tokenizer() -> PreTrainedTokenizerFast:
    """A word-level tokenizer, in which every word or punctuation run is one token, with Gemma 4's control ids."""
    vocab = {"[UNK]": 0, "[PAD]": 1, **{word: 10 + i for i, word in enumerate(WORDS)}, **GEMMA4_CONTROL_TOKEN_IDS}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.add_special_tokens({"additional_special_tokens": list(GEMMA4_CONTROL_TOKEN_IDS)})
    return tokenizer


def _row(i: int) -> dict:
    return {
        "kind": "choice",
        "state": " ".join(f"tok{(i + j) % 20}" for j in range(3 + i % 5)),
        "instructions": f"tok{20 + i % 7}",
        "options": [[f"tok{30 + k}", f"tok{35 + (i + k) % 5}" if k else None] for k in range(2 + i % 3)],
        "label": i % 2,
        "task": "toy",
    }


# Tests of the collator and the trainer's inputs


def _feature(length: int, prefix_end=None) -> dict:
    feature = {"input_ids": list(range(3, 3 + length)), "attention_mask": [1] * length, "opt_idx": [0, 1],
               "answer_idx": length - 1, "label": 0, "label_dist": [1.0, 0.0], "weight": 1.0, "kind": "choice"}
    if prefix_end is not None:
        feature["prefix_end"] = prefix_end
    return feature


def test_collator_stacks_prefix_end_when_rows_have_it():
    collator = DecisionDataCollator(tokenizer=SimpleNamespace(pad_token_id=0))
    batch = collator([_feature(5, prefix_end=3), _feature(7, prefix_end=2)])
    assert batch["prefix_end"].tolist() == [3, 2] and batch["prefix_end"].dtype == torch.long
    assert "prefix_end" not in collator([_feature(5), _feature(7)])
    with pytest.raises(ValueError, match="Some rows of the batch have prefix_end"):
        collator([_feature(5, prefix_end=3), _feature(7)])


def test_model_inputs_pass_prefix_end_only_when_batch_has_it():
    batch = {name: name for name in (*MODEL_INPUTS, "label", "kind_id")}
    assert set(model_inputs(batch)) == set(MODEL_INPUTS)
    assert set(model_inputs({**batch, "prefix_end": "p"})) == {*MODEL_INPUTS, "prefix_end"}


def test_batch_prefix_end_of_encoded_prompts():
    prompts = [SimpleNamespace(prefix_end=4), SimpleNamespace(prefix_end=2)]
    assert batch_prefix_end(prompts).tolist() == [4, 2]
    assert batch_prefix_end([SimpleNamespace(prefix_end=None)] * 2) is None
    with pytest.raises(ValueError, match="Some prompts of the batch have prefix_end"):
        batch_prefix_end([prompts[0], SimpleNamespace(prefix_end=None)])


# Tests of a tiny Gemma 4 decision model with prefix_bidir attention


@pytest.fixture(scope="module")
def prefix_bidir_model(tmp_path_factory) -> str:
    """A tiny random Gemma 4 decision model with prefix_bidir attention and a trained label head for A to E."""
    return _save_prefix_bidir_model(tmp_path_factory.mktemp("prefix_bidir_model"))


@pytest.fixture(scope="module")
def refusing_model(tmp_path_factory) -> str:
    """The same model saved as the Strands Decider v2 converter saves one, whose server refuses long prompts."""
    return _save_prefix_bidir_model(tmp_path_factory.mktemp("refusing_model"), too_long="refuse", max_len=8192)


def _save_prefix_bidir_model(folder, too_long=None, max_len: int = 4096) -> str:
    tokenizer = _tokenizer()
    text_config = Gemma4TextConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=5, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, global_head_dim=16,
        # The last two layers share the keys and values of the earlier sliding-window and full attention layers
        layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        sliding_window=4, num_kv_shared_layers=2, hidden_size_per_layer_input=4,
        vocab_size_per_layer_input=VOCAB, max_position_embeddings=512, pad_token_id=1, bos_token_id=2,
        eos_token_id=1,
    )
    config = DecisionConfig(
        text_config=text_config, decision_head_type="label_trained", decision_label_codes=CODES,
        decision_label_token_ids=[tokenizer.convert_tokens_to_ids(code) for code in CODES],
        decision_attention="prefix_bidir",
    )
    torch.manual_seed(0)
    model = DecisionModel(config)
    model.decision_head.copy_rows(torch.randn(len(CODES), 32))
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    save_prompt_settings(str(folder), "strands_chat", False, max_len, "letters", too_long=too_long)
    return str(folder)


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory) -> str:
    folder = tmp_path_factory.mktemp("data")
    (folder / "toy.jsonl").write_text("".join(json.dumps(_row(i)) + "\n" for i in range(24)))
    (folder / "dataset_info.json").write_text(
        json.dumps({"toy_decision": {"file_name": "toy.jsonl", "formatting": "decision"}})
    )
    return str(folder)


def _train_args(model_dir: str, data_dir: str, output_dir, **overrides) -> dict:
    args = {
        "model_name_or_path": model_dir, "stage": "decision", "do_train": True, "finetuning_type": "lora",
        "lora_target": "q_proj,v_proj", "lora_rank": 4, "lora_dropout": 0.0, "dataset": "toy_decision",
        "dataset_dir": data_dir, "cutoff_len": 512, "decision_prompt_format": "strands_chat",
        "decision_option_labels": "letters", "num_train_epochs": 1, "per_device_train_batch_size": 4,
        "learning_rate": 1e-2, "save_strategy": "no", "logging_steps": 1, "output_dir": str(output_dir),
        "overwrite_output_dir": True, "overwrite_cache": True, "report_to": "none", "use_cpu": True, "seed": 0,
    }
    return {**args, **overrides}


@pytest.fixture(scope="module")
def trained(prefix_bidir_model, dataset_dir, tmp_path_factory) -> dict:
    """
    A LoRA adapter trained on the toy rows from tokenized data. The first run tokenizes the rows to tokenized_path
    (and trains), and the second trains from the tokenized data, with gradient accumulation, gradient checkpointing
    on every batch, and an evaluation at the end.
    """
    root = tmp_path_factory.mktemp("trained")
    tokenized_path = str(root / "tokenized")
    run_exp(_train_args(prefix_bidir_model, dataset_dir, root / "first", tokenized_path=tokenized_path, val_size=0.25))
    output_dir = root / "output"
    run_exp(_train_args(
        prefix_bidir_model, dataset_dir, output_dir, tokenized_path=tokenized_path, do_eval=True,
        per_device_train_batch_size=2, gradient_accumulation_steps=2, decision_checkpoint_min_tokens=1,
    ))
    return {"tokenized_path": tokenized_path, "output_dir": str(output_dir)}


def test_training_from_tokenized_data_with_prefix_end(trained):
    tokenized = load_from_disk(trained["tokenized_path"])
    for split in tokenized.values():
        assert "prefix_end" in split.column_names
        assert all(0 < end < len(ids) for end, ids in zip(split["prefix_end"], split["input_ids"]))
    adapter = load_file(f"{trained['output_dir']}/adapter_model.safetensors")
    assert any(name.endswith("lora_B.weight") and tensor.abs().sum() > 0 for name, tensor in adapter.items())
    with open(f"{trained['output_dir']}/trainer_state.json") as f:
        log_history = json.load(f)["log_history"]
    losses = [entry["loss"] for entry in log_history if "loss" in entry]
    assert losses and all(torch.isfinite(torch.tensor(losses)))
    with open(f"{trained['output_dir']}/eval_results.json") as f:
        assert torch.isfinite(torch.tensor(json.load(f)["eval_loss"]))
    # A model trained from one without too_long saves the settings it always has
    with open(f"{trained['output_dir']}/decision_prompt.json") as f:
        assert json.load(f) == {"prompt_format": "strands_chat", "force_bos": False, "max_len": 512,
                                "option_labels": "letters"}


def _direct_log_probs(predictor, row) -> list:
    """A row's log-probabilities from the model's forward alone, with its prefix_end."""
    encoded = predictor.model.prompt.encode(predictor.model.tokenizer, row)
    with torch.no_grad():
        out = predictor.model.model(
            input_ids=torch.tensor([encoded.input_ids]),
            attention_mask=torch.ones(1, len(encoded.input_ids), dtype=torch.long),
            opt_idx=torch.tensor([encoded.opt_idx]),
            answer_idx=torch.tensor([encoded.answer_idx]),
            prefix_end=torch.tensor([encoded.prefix_end]),
        )
    return out.log_probs[0].tolist()


def test_predictor_and_server_answer_as_direct_forward(trained, prefix_bidir_model):
    from hmf.eval.decision.server import DecisionRequest, DecisionServer

    predictor = DecisionPredictor(prefix_bidir_model, trained["output_dir"], device="cpu", dtype=torch.float32,
                                  calibration=None)
    assert predictor.prompt_settings["prompt_format"] == "strands_chat"
    rows = [_row(i) for i in range(6)]
    expected = [_direct_log_probs(predictor, row) for row in rows]
    for got, want in zip(predictor.log_probs(rows), expected):
        torch.testing.assert_close(torch.tensor(got), torch.tensor(want), rtol=1e-5, atol=1e-5)

    server = DecisionServer(predictor)
    questions = {
        f"q{i}": {"type": "choice", "instructions": rows[i]["instructions"], "criteria": dict(rows[i]["options"])}
        for i in (1, 2, 3)
    }
    request = DecisionRequest(state=rows[1]["state"], questions=questions)
    answers = server.answer(request)["answers"]
    for i in (1, 2, 3):
        row = {**rows[i], "state": rows[1]["state"]}
        want = apply_temperature(_direct_log_probs(predictor, row), 1.0)
        got = list(answers[f"q{i}"]["probabilities"].values())
        # The server rounds its probabilities to 4 decimal places
        assert max(abs(g - w) for g, w in zip(got, want)) <= 5e-5


def test_answers_match_across_batch_sizes(trained, prefix_bidir_model):
    teacher = DecisionModelTeacher(prefix_bidir_model, "cpu", adapter_name_or_path=trained["output_dir"],
                                   prompt_format="strands_chat", option_labels="letters", dtype=torch.float32)
    rows = [_row(i) for i in range(10)]
    one_by_one = teacher.log_probs(rows, max_batch_tokens=1, pad_to_multiple_of=8)
    together = teacher.log_probs(rows, max_batch_tokens=1 << 20, pad_to_multiple_of=8)
    for a, b in zip(one_by_one, together):
        torch.testing.assert_close(torch.tensor(a), torch.tensor(b), rtol=1e-5, atol=1e-5)


# Tests of the refusals of prompts and data without prefix_end


def test_adapter_keeps_base_model_refusal_of_long_prompts(refusing_model, dataset_dir, tmp_path):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from hmf.eval.decision.server import DecisionServer, create_app

    output_dir = tmp_path / "output"
    run_exp(_train_args(refusing_model, dataset_dir, output_dir, max_steps=2))
    with open(output_dir / "decision_prompt.json") as f:
        # max_len is cutoff_len, the longest prompt trained on, rather than the base model's 8192
        assert json.load(f) == {"prompt_format": "strands_chat", "force_bos": False, "max_len": 512,
                                "option_labels": "letters", "too_long": "refuse"}
    server = DecisionServer(DecisionPredictor(refusing_model, str(output_dir), device="cpu", calibration=None))
    assert server.too_long == "refuse" and server.max_len == 512
    request = {"state": " ".join(f"tok{i % 20}" for i in range(600)), "questions": {"pick": {
        "type": "choice", "instructions": "tok20", "criteria": {"tok30": None, "tok31": "tok35"}}}}
    response = TestClient(create_app(server)).post("/v1/systemone", json=request)
    assert response.status_code == 422 and "exceeds the limit of 512 tokens" in response.json()["detail"]


def test_base_prompt_settings_come_from_last_adapter_else_model(tmp_path):
    model, first, last = tmp_path / "model", tmp_path / "first", tmp_path / "last"
    for folder in (model, first, last):
        folder.mkdir()
    save_prompt_settings(str(model), "strands_chat", False, 8192, "letters", too_long="refuse")
    args = SimpleNamespace(model_name_or_path=str(model), adapter_name_or_path=None)
    assert workflow._base_prompt_settings(args)["too_long"] == "refuse"
    # The last adapter has no settings, so the model's are used
    args.adapter_name_or_path = [str(first), str(last)]
    assert workflow._base_prompt_settings(args)["too_long"] == "refuse"
    save_prompt_settings(str(last), "strands_chat", False, 512, "letters", too_long="shorten")
    assert workflow._base_prompt_settings(args)["too_long"] == "shorten"


def test_prefix_bidir_model_refuses_other_prompt_formats(prefix_bidir_model, dataset_dir, tmp_path):
    with pytest.raises(ValueError, match="needs the strands_chat prompt format, not strands"):
        DecisionModelTeacher(prefix_bidir_model, "cpu", prompt_format="strands", option_labels="letters")
    with pytest.raises(ValueError, match="needs the strands_chat prompt format, not read_twice"):
        run_exp(_train_args(prefix_bidir_model, dataset_dir, tmp_path / "out", decision_prompt_format="read_twice"))


def test_prefix_bidir_model_refuses_data_without_prefix_end():
    model = SimpleNamespace(config=SimpleNamespace(decision_attention="prefix_bidir"))
    with_end = Dataset.from_dict({"input_ids": [[1, 2]], "prefix_end": [1]})
    without = Dataset.from_dict({"input_ids": [[1, 2]]})
    workflow._check_prefix_end(model, {"train_dataset": with_end, "eval_dataset": {"toy": with_end}})
    with pytest.raises(ValueError, match="the tokenized train_dataset has none"):
        workflow._check_prefix_end(model, {"train_dataset": without})
    with pytest.raises(ValueError, match="the tokenized toy has none"):
        workflow._check_prefix_end(model, {"train_dataset": with_end, "eval_dataset": {"toy": without}})
    # A model with other attention takes data with or without prefix_end, as Strands Decider's causal models do
    workflow._check_prefix_end(SimpleNamespace(config=SimpleNamespace(decision_attention="causal")),
                               {"train_dataset": without})
