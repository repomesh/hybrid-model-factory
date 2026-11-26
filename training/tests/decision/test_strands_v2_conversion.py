"""
Tests for converting a Strands Decider v2 checkpoint to an HMF decision model (scripts/strands_v2_to_hmf_decision.py),
on a tiny random checkpoint saved in v2's layout: a Gemma4ForConditionalGeneration (without vision or audio
encoders), a random readout of six codes in bfloat16, a decision_config.json, and a tiny word-level tokenizer with
Gemma 4's control-token ids and the codes as single tokens. The converted model's answers must equal those computed
directly from the tiny decoder's hidden state at each prompt's last token, under the prefix_bidir mask, with Strands
Decider's readout (z rounded to bfloat16, the cap of 30, the temperature, and a softmax over the question's codes).

The tests run on the CPU in float32 and need no network access. With HMF_STRANDS_DECIDER_DIR set to a clone of
strands-decider, the reference readout is also computed with Strands Decider's own functions (core/readout.py),
compiled from its source without importing its package.
"""

import __future__
import ast
import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import transformers
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModel, PreTrainedTokenizerFast

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers decision models
from hmf.data.decision_prompt import GEMMA4_CONTROL_TOKEN_IDS, StrandsChatPromptFormat, encode_segmented_prompt
from hmf.eval.decision.predictor import CALIBRATION_FILE, PROMPT_FILE, DecisionPredictor


TRAINING_DIR = Path(__file__).resolve().parents[2]
STRANDS_DIR = os.environ.get("HMF_STRANDS_DECIDER_DIR")
LETTERS = [chr(ord("A") + i) for i in range(26)]
WORDS = ["user", "model", "state", "question", "options", "type", "choice", "noul", "score", "Answer", "with",
         "the", "code", "of", "one", "option", *[f"tok{i}" for i in range(40)], *LETTERS]
CODES = LETTERS[:6]
VOCAB = max(GEMMA4_CONTROL_TOKEN_IDS.values()) + 1
HIDDEN = 32
SOFTCAP = 30.0
TEMPERATURE = 1.5456
MAX_LENGTH = 512


def _script(name: str):
    """A script of training/scripts, imported."""
    spec = importlib.util.spec_from_file_location(name, TRAINING_DIR / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tokenizer(controls: dict = GEMMA4_CONTROL_TOKEN_IDS) -> PreTrainedTokenizerFast:
    """A word-level tokenizer, in which every word or punctuation run is one token, with the control tokens' ids."""
    vocab = {"[UNK]": 0, "[PAD]": 1, **{word: 10 + i for i, word in enumerate(WORDS)}, **controls}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.add_special_tokens({"additional_special_tokens": list(controls)})
    return tokenizer


def _decision_config(tokenizer) -> dict:
    return {
        "interface": "strands-decider", "format_version": 1, "prompt": "strands-chat", "inputs": ["text", "image"],
        "codes": CODES, "token_ids": [tokenizer.convert_tokens_to_ids(code) for code in CODES],
        "temperature": TEMPERATURE, "final_logit_softcapping": SOFTCAP, "attention_mode": "prefix_bidir",
        "pooling": "last", "max_length_validated": MAX_LENGTH,
        "provenance": {"base_model": "a tiny random Gemma 4", "base_revision": None},
    }


@pytest.fixture(scope="module")
def v2_checkpoint(tmp_path_factory) -> Path:
    """A tiny random Strands Decider v2 checkpoint, in the layout of its releases."""
    folder = tmp_path_factory.mktemp("v2_checkpoint")
    text_config = dict(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=5, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, global_head_dim=16,
        # The last two layers share the keys and values of the earlier sliding-window and full attention layers
        layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        sliding_window=4, num_kv_shared_layers=2, hidden_size_per_layer_input=4, vocab_size_per_layer_input=VOCAB,
        final_logit_softcapping=SOFTCAP, max_position_embeddings=MAX_LENGTH, pad_token_id=1,
    )
    torch.manual_seed(0)
    config = transformers.Gemma4Config(text_config=text_config, vision_config=None, audio_config=None)
    transformers.Gemma4ForConditionalGeneration(config).save_pretrained(folder)
    tokenizer = _tokenizer()
    tokenizer.save_pretrained(folder)
    # Scales the rows so that some logits fall where a bfloat16 step is 0.125 and some past the cap
    weight = (torch.randn(len(CODES), HIDDEN) * torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])[:, None]).bfloat16()
    save_file({"weight": weight}, str(folder / "readout.safetensors"))
    (folder / "decision_config.json").write_text(json.dumps(_decision_config(tokenizer), indent=2))
    return folder


@pytest.fixture(scope="module")
def converted(v2_checkpoint, tmp_path_factory) -> str:
    output_dir = tmp_path_factory.mktemp("converted") / "model"
    _script("strands_v2_to_hmf_decision").convert(str(v2_checkpoint), str(output_dir), dtype="float32")
    return str(output_dir)


ROWS = [
    {"kind": "choice", "state": "tok1 tok2 tok3 tok4 tok5 tok6", "instructions": "tok7",
     "options": [["tok8", "tok9"], ["tok10", None], ["tok11", "tok12 tok13"]]},
    {"kind": "noul", "state": "", "instructions": "tok14 tok15", "options": [["true", "tok16"]]},
    {"kind": "score", "state": "tok17 tok18", "instructions": "",
     "options": [["0", "tok19"], ["1", "tok20"], ["2", "tok21"], ["3", "tok22"], ["4", "tok23"], ["5", "tok24"]]},
]


def _bf16(x: np.ndarray) -> np.ndarray:
    """x rounded to the nearest bfloat16 (ties to even), as float64."""
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).bfloat16().double().numpy()


def _readout_reference(weight: np.ndarray, hidden: np.ndarray, k: int) -> np.ndarray:
    """Strands Decider's readout, z = bf16(W bf16(h)) with the sum in float64, capped, divided by T, over k codes."""
    z = _bf16((_bf16(hidden) @ _bf16(weight).T).astype(np.float32))
    s = (np.tanh(z.astype(np.float32) / np.float32(SOFTCAP)) * np.float32(SOFTCAP) / np.float32(TEMPERATURE))[:k]
    e = np.exp(s - s.max())
    return e / e.sum()


def _strands_readout():
    """Strands Decider's readout_logits and code_probabilities (core/readout.py), compiled from its source."""
    path = Path(STRANDS_DIR) / "src" / "strands_decider" / "core" / "readout.py"
    if not path.is_file():
        pytest.skip(f"HMF_STRANDS_DECIDER_DIR has no {path.relative_to(STRANDS_DIR)}")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = ("round_to_bf16", "readout_logits", "code_probabilities")
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"np": np}
    # Compiles the functions as the file defines them, with their annotations left unevaluated
    module = ast.Module(body=nodes, type_ignores=[])
    code = compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag)
    exec(code, namespace)
    return namespace["readout_logits"], namespace["code_probabilities"]


def _hidden_states(v2_checkpoint: Path, rows) -> list:
    """The tiny decoder's final hidden state at each prompt's last token, under the prefix_bidir mask, as float64."""
    source = transformers.Gemma4ForConditionalGeneration.from_pretrained(v2_checkpoint, dtype=torch.float32).eval()
    decoder = source.model.language_model
    decoder.set_attn_implementation("sdpa")
    tokenizer = _tokenizer()
    states = []
    for row in rows:
        rendered = StrandsChatPromptFormat.render(row["state"], row["instructions"], row["kind"],
                                                  [tuple(o) for o in row["options"]], labels=CODES)
        encoded = encode_segmented_prompt(tokenizer, rendered)
        length, state_len = len(encoded.input_ids), encoded.prefix_end
        # Uses Strands Decider's mask of one prompt on every layer, as core/runtime.py's attention_mask builds it
        mask = torch.ones(length, length, dtype=torch.bool)
        mask[:state_len, state_len:] = False
        masks = {layer_type: mask[None, None] for layer_type in ("full_attention", "sliding_attention")}
        with torch.no_grad():
            out = decoder(input_ids=torch.tensor([encoded.input_ids]), attention_mask=masks, use_cache=False)
        states.append(out.last_hidden_state[0, -1].double().numpy())
    return states


def _num_options(row) -> int:
    return 2 if row["kind"] == "noul" else len(row["options"])


# Tests of the converted model


def test_converted_model_answers_as_strands_readout(v2_checkpoint, converted):
    predictor = DecisionPredictor(converted, device="cpu", dtype=torch.float32)
    assert predictor.prompt_settings == {"prompt_format": "strands_chat", "force_bos": False, "max_len": MAX_LENGTH,
                                         "option_labels": "letters"}
    assert predictor.temperature("choice") == TEMPERATURE
    weight = load_file(str(v2_checkpoint / "readout.safetensors"))["weight"].float().numpy()
    got = predictor.probabilities(ROWS)
    for row, hidden, probs in zip(ROWS, _hidden_states(v2_checkpoint, ROWS), got):
        want = _readout_reference(weight, hidden, _num_options(row))
        assert np.abs(np.array(probs) - want).max() < 1e-5, row["kind"]


@pytest.mark.skipif(STRANDS_DIR is None, reason="set HMF_STRANDS_DECIDER_DIR to a strands-decider clone")
def test_converted_model_answers_as_strands_readout_functions(v2_checkpoint, converted):
    readout_logits, code_probabilities = _strands_readout()
    predictor = DecisionPredictor(converted, device="cpu", dtype=torch.float32)
    weight = load_file(str(v2_checkpoint / "readout.safetensors"))["weight"].float().numpy()
    for row, hidden, probs in zip(ROWS, _hidden_states(v2_checkpoint, ROWS), predictor.probabilities(ROWS)):
        z = readout_logits(weight, hidden.astype(np.float32))
        want = code_probabilities(z[: _num_options(row)], SOFTCAP, TEMPERATURE)
        assert np.abs(np.array(probs) - want).max() < 1e-5, row["kind"]


def test_converted_files(v2_checkpoint, converted):
    config = json.loads((Path(converted) / "config.json").read_text())
    tokenizer = _tokenizer()
    assert config["decision_head_type"] == "label_trained" and config["decision_head_init"] == "rows_file"
    assert config["decision_attention"] == "prefix_bidir" and config["decision_label_logits"] == "bfloat16"
    assert config["decision_label_softcap"] == SOFTCAP
    assert config["decision_label_codes"] == CODES and config["decision_num_labels"] == len(CODES)
    assert config["decision_label_token_ids"] == [tokenizer.convert_tokens_to_ids(code) for code in CODES]
    # The rows are the readout's, exactly, and they train
    model = AutoModel.from_pretrained(converted, dtype=torch.float32)
    readout = load_file(str(v2_checkpoint / "readout.safetensors"))["weight"]
    assert model.decision_head.rows.dtype == torch.float32 and model.decision_head.rows.requires_grad
    assert torch.equal(model.decision_head.rows, readout.float())
    assert (Path(converted) / "tokenizer.json").read_bytes() == (v2_checkpoint / "tokenizer.json").read_bytes()
    calibration = json.loads((Path(converted) / CALIBRATION_FILE).read_text())
    assert calibration["temperature"] == TEMPERATURE and calibration["temperature_by_kind"] == {}
    assert calibration["ordinal_smoothing"] == 0.0 and calibration["method"] == "given"
    # The source names the checkpoint by its folder's name, not by its local path
    assert calibration["source"].endswith(f"checkpoint {v2_checkpoint.name}")
    prompt = json.loads((Path(converted) / PROMPT_FILE).read_text())
    assert prompt == {"prompt_format": "strands_chat", "force_bos": False, "max_len": MAX_LENGTH,
                      "option_labels": "letters", "too_long": "refuse"}


# Tests of the converter's refusals


def _broken_copy(v2_checkpoint: Path, folder: Path, without=(), config=None, tokenizer=None, readout=None) -> Path:
    """A copy of the checkpoint (its weights linked, not copied), with files left out or replaced."""
    folder.mkdir()
    for path in v2_checkpoint.iterdir():
        if path.name in without:
            continue
        if path.name == "model.safetensors":
            (folder / path.name).symlink_to(path)
        else:
            shutil.copy(path, folder / path.name)
    if config is not None:
        decision_config = json.loads((v2_checkpoint / "decision_config.json").read_text())
        (folder / "decision_config.json").write_text(json.dumps({**decision_config, **config}))
    if tokenizer is not None:
        tokenizer.save_pretrained(folder)
    if readout is not None:
        save_file({"weight": readout}, str(folder / "readout.safetensors"))
    return folder


@pytest.mark.parametrize("missing", ["readout.safetensors", "decision_config.json", "tokenizer.json"])
def test_converter_refuses_missing_files(v2_checkpoint, tmp_path, missing):
    folder = _broken_copy(v2_checkpoint, tmp_path / "checkpoint", without=[missing])
    with pytest.raises(ValueError, match=f"not a Strands Decider v2 checkpoint, as it has no {missing}"):
        _script("strands_v2_to_hmf_decision").convert(str(folder), str(tmp_path / "out"))


def test_converter_refuses_wrong_token_ids(v2_checkpoint, tmp_path):
    ids = json.loads((v2_checkpoint / "decision_config.json").read_text())["token_ids"]
    folder = _broken_copy(v2_checkpoint, tmp_path / "checkpoint", config={"token_ids": ids[1:] + ids[:1]})
    with pytest.raises(ValueError, match="not the tokenizer the model was made with"):
        _script("strands_v2_to_hmf_decision").convert(str(folder), str(tmp_path / "out"))


def test_converter_refuses_wrong_control_ids(v2_checkpoint, tmp_path):
    controls = {token: 200 + i for i, token in enumerate(GEMMA4_CONTROL_TOKEN_IDS)}
    folder = _broken_copy(v2_checkpoint, tmp_path / "checkpoint", tokenizer=_tokenizer(controls))
    with pytest.raises(ValueError, match="control tokens are not Gemma 4's"):
        _script("strands_v2_to_hmf_decision").convert(str(folder), str(tmp_path / "out"))


@pytest.mark.parametrize("change, message", [
    ({"attention_mode": "causal"}, "has attention_mode 'causal'"),
    ({"prompt": "strands"}, "has prompt 'strands'"),
    ({"format_version": 2}, "has format_version 2"),
    ({"final_logit_softcapping": 50.0}, "caps the logits at 50.0"),
    ({"codes": CODES[:5]}, "as many codes as token_ids"),
    ({"temperature": 0}, "not a positive one"),
])
def test_converter_refuses_other_decision_configs(v2_checkpoint, tmp_path, change, message):
    folder = _broken_copy(v2_checkpoint, tmp_path / "checkpoint", config=change)
    with pytest.raises(ValueError, match=message):
        _script("strands_v2_to_hmf_decision").convert(str(folder), str(tmp_path / "out"))


def test_converter_refuses_readout_of_wrong_shape(v2_checkpoint, tmp_path):
    folder = _broken_copy(v2_checkpoint, tmp_path / "checkpoint", readout=torch.zeros(len(CODES), HIDDEN + 1))
    with pytest.raises(ValueError, match="has the shape"):
        _script("strands_v2_to_hmf_decision").convert(str(folder), str(tmp_path / "out"))


def test_checkpoint_name_leaves_out_local_paths(tmp_path):
    checkpoint_name = _script("strands_v2_to_hmf_decision").checkpoint_name
    assert checkpoint_name("org/model-v2", "/cache/org/model-v2") == "org/model-v2"
    cached = tmp_path / "models--org--model-v2" / "snapshots" / "abc123"
    cached.mkdir(parents=True)
    assert checkpoint_name(str(cached), str(cached)) == "org/model-v2"
    folder = tmp_path / "model-v2"
    folder.mkdir()
    assert checkpoint_name(str(folder), str(folder)) == "model-v2"
    (folder / "README.md").write_text("# model-v2\n\nLoad it with `from_pretrained(\"org/model-v2\")`.\n")
    assert checkpoint_name(str(folder), str(folder)) == "org/model-v2"


def test_converter_refuses_existing_output(v2_checkpoint, tmp_path):
    with pytest.raises(ValueError, match="already exists"):
        _script("strands_v2_to_hmf_decision").convert(str(v2_checkpoint), str(tmp_path))



# Tests of the attention the converted model is loaded with


def _backbone_attention(decision_model) -> str:
    return decision_model.model.config._attn_implementation


def _training_model(model_dir: str, tmp_path, **overrides):
    """The converted model loaded for LoRA training, as the decision workflow loads it."""
    from hmf.hparams.parser import _parse_train_args
    from hmf.model import load_model, load_tokenizer

    args = {
        "model_name_or_path": model_dir, "stage": "decision", "do_train": True, "finetuning_type": "lora",
        "lora_target": "q_proj", "lora_rank": 4, "decision_prompt_format": "strands_chat",
        "decision_option_labels": "letters", "output_dir": str(tmp_path / "unused"), "report_to": "none",
        **overrides,
    }
    model_args, _, _, finetuning_args, _ = _parse_train_args(args)
    tokenizer = load_tokenizer(model_args)["tokenizer"]
    return load_model(tokenizer, model_args, finetuning_args, is_trainable=True).get_base_model()


def test_converted_model_loads_with_sdpa_and_takes_eager_when_asked(converted, tmp_path):
    from hmf.data.decision_teachers import DecisionModelTeacher

    # Loads with SDPA by default, whose batches the model pads to a multiple of 8 tokens
    # (see PREFIX_BIDIR_LENGTH_MULTIPLE)
    assert "decision_attn_implementation" not in json.loads((Path(converted) / "config.json").read_text())
    predictor = DecisionPredictor(converted, device="cpu", dtype=torch.float32)
    assert _backbone_attention(predictor.model.model) == "sdpa"
    assert _backbone_attention(_training_model(converted, tmp_path)) == "sdpa"
    # Asking for eager attention gives eager attention, with the same answers
    teacher = DecisionModelTeacher(converted, "cpu", prompt_format="strands_chat", option_labels="letters",
                                   dtype=torch.float32, attn_implementation="eager")
    assert _backbone_attention(teacher.model) == "eager"
    assert _backbone_attention(_training_model(converted, tmp_path, flash_attn="disabled")) == "eager"
    for sdpa, eager in zip(predictor.log_probs(ROWS), teacher.log_probs(ROWS)):
        torch.testing.assert_close(torch.tensor(sdpa), torch.tensor(eager), rtol=1e-4, atol=1e-4)
