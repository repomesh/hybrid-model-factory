"""
Converts a Strands Decider v2 checkpoint (e.g., StrandsAgents/strands-decider-E2B-gemma4-v2-2611) to an HMF decision
model, so that HMF can serve it with Strands Decider's answers, evaluate it, and train it further.

    python scripts/strands_v2_to_hmf_decision.py \\
        --checkpoint StrandsAgents/strands-decider-E2B-gemma4-v2-2611 \\
        --output_dir path/to/strands-decider-e2b-v2

The checkpoint is a local folder or a model on the Hugging Face Hub, which is downloaded without its
golden_vectors.jsonl. A v2 checkpoint is a folder with:

    model.safetensors       Gemma 4's own multimodal checkpoint, with the trained weights merged into its decoder
    readout.safetensors     the readout, a tensor weight of shape [255 codes, hidden size]
    decision_config.json    the prompt (strands-chat), the codes and their token ids, the temperature, the logit
                            cap, the attention (prefix_bidir), and the longest prompt it was validated on
    config.json, tokenizer files

The conversion checks decision_config.json field by field, and that the tokenizer gives Gemma 4's control-token ids
and encodes each code as its saved token id. Then it runs hmf decision-init on the checkpoint itself, which keeps
the Gemma 4 decoder (its vision and audio encoders are dropped, as HMF's decision models read text only), with a
label_trained head whose rows are the readout's (decision_head_init rows_file), the codes and their token ids,
logits rounded to bfloat16 before the cap of 30 as Strands Decider computes them, and prefix_bidir attention. The
head's rows stay trainable, as the readout was trained. Strands Decider v2 and the converted model therefore read
the same prompts (HMF's strands_chat format) with the same attention and the same readout.

Next to the model, the conversion writes decision_calibration.json, with the checkpoint's one temperature for every
kind and an ordinal smoothing of 0, and decision_prompt.json, with the strands_chat format, the letter codes, the
validated length as max_len, and too_long: refuse, since Strands Decider refuses longer prompts rather than
shortening them. Evaluation and serving use both files by default.
"""

import json
import os
import re
import shutil
from typing import Any, Dict, Optional

import fire
import torch
from safetensors.torch import load_file


DECISION_CONFIG_FILE = "decision_config.json"
READOUT_FILE = "readout.safetensors"
REQUIRED_FILES = (DECISION_CONFIG_FILE, READOUT_FILE, "config.json", "tokenizer.json")
# The values of decision_config.json that this script converts exactly
EXPECTED = {
    "interface": "strands-decider",
    "format_version": 1,
    "prompt": "strands-chat",
    "attention_mode": "prefix_bidir",
    "pooling": "last",
}
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _checkpoint_dir(checkpoint: str, revision: Optional[str]) -> str:
    """The checkpoint's folder, which is checkpoint itself if it is a local folder, else its download from the Hub."""
    if os.path.isdir(checkpoint):
        return checkpoint
    from huggingface_hub import snapshot_download

    # The golden vectors are only for checking a runtime against the official one
    return snapshot_download(checkpoint, revision=revision, ignore_patterns=["golden_vectors.jsonl"])


def _read_decision_config(checkpoint_dir: str) -> Dict[str, Any]:
    """The checkpoint's decision_config.json, after checking that it describes a model this script converts exactly."""
    missing = [name for name in REQUIRED_FILES if not os.path.isfile(os.path.join(checkpoint_dir, name))]
    if missing:
        raise ValueError(
            f"{checkpoint_dir} is not a Strands Decider v2 checkpoint, as it has no {', '.join(missing)}."
        )
    with open(os.path.join(checkpoint_dir, DECISION_CONFIG_FILE), encoding="utf-8") as f:
        config = json.load(f)
    for key, value in EXPECTED.items():
        if config.get(key) != value:
            raise ValueError(
                f"{DECISION_CONFIG_FILE} has {key} {config.get(key)!r}, and this script converts {value!r}."
            )
    if "text" not in config.get("inputs", []):
        raise ValueError(f"{DECISION_CONFIG_FILE} lists the inputs {config.get('inputs')}, without text.")
    codes, token_ids = config.get("codes"), config.get("token_ids")
    if not isinstance(codes, list) or not isinstance(token_ids, list) or len(codes) != len(token_ids) or not codes:
        raise ValueError(f"{DECISION_CONFIG_FILE} must list as many codes as token_ids.")
    if not float(config.get("temperature", 0)) > 0:
        raise ValueError(
            f"{DECISION_CONFIG_FILE} has the temperature {config.get('temperature')!r}, not a positive one."
        )
    if not isinstance(config.get("max_length_validated"), int) or config["max_length_validated"] <= 0:
        raise ValueError(f"{DECISION_CONFIG_FILE} has no max_length_validated.")
    return config


def _text_config(checkpoint_dir: str) -> Any:
    """The configuration of the checkpoint's decoder (its text_config, for a multimodal Gemma 4 checkpoint)."""
    from transformers import AutoConfig

    model_config = AutoConfig.from_pretrained(checkpoint_dir)
    return getattr(model_config, "text_config", None) or model_config


def _check_readout(checkpoint_dir: str, config: Dict[str, Any], text_config: Any) -> None:
    """Checks that the readout has one row per code, as wide as the decoder, and the logit cap the decoder has."""
    tensors = load_file(os.path.join(checkpoint_dir, READOUT_FILE))
    if set(tensors) != {"weight"}:
        raise ValueError(f"{READOUT_FILE} holds {sorted(tensors)}, and a readout holds only weight.")
    shape = tuple(tensors["weight"].shape)
    if shape != (len(config["codes"]), text_config.hidden_size):
        raise ValueError(
            f"{READOUT_FILE}'s weight has the shape {list(shape)}, and {len(config['codes'])} codes of a decoder of "
            f"hidden size {text_config.hidden_size} need [{len(config['codes'])}, {text_config.hidden_size}]."
        )
    softcap = getattr(text_config, "final_logit_softcapping", None)
    if config.get("final_logit_softcapping") != softcap:
        raise ValueError(
            f"{DECISION_CONFIG_FILE} caps the logits at {config.get('final_logit_softcapping')}, and the decoder's "
            f"config.json at {softcap}, so the converted head would not cap them as Strands Decider does."
        )


def _check_tokenizer(checkpoint_dir: str, config: Dict[str, Any]) -> None:
    """Checks that the tokenizer gives Gemma 4's control-token ids and encodes each code as its saved token id."""
    from transformers import AutoTokenizer

    from hmf.data.decision_prompt import check_code_token_ids, check_gemma4_control_tokens

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    check_gemma4_control_tokens(tokenizer)
    check_code_token_ids(tokenizer, config["codes"], config["token_ids"])


def checkpoint_name(checkpoint: str, checkpoint_dir: str) -> str:
    """
    Returns the checkpoint's name on the Hugging Face Hub, so that the files written do not record a local path. The
    name is the checkpoint as given when it is a Hub id, else the name in a Hugging Face cache folder
    (models--<org>--<name>), else <org>/<folder name> as the model card names it, else the folder's name.
    """
    if not os.path.isdir(checkpoint):
        return checkpoint
    for part in reversed(os.path.abspath(checkpoint_dir).split(os.sep)):
        if part.startswith("models--"):
            return part[len("models--"):].replace("--", "/", 1)
    folder = os.path.basename(os.path.abspath(checkpoint_dir).rstrip(os.sep))
    readme = os.path.join(checkpoint_dir, "README.md")
    if os.path.isfile(readme):
        with open(readme, encoding="utf-8") as f:
            match = re.search(rf"\b([A-Za-z0-9][\w.-]*/{re.escape(folder)})\b", f.read())
        if match:
            return match.group(1)
    return folder


def _write_calibration(folder: str, config: Dict[str, Any], checkpoint: str) -> str:
    """
    Writes the checkpoint's temperature as decision_calibration.json in folder, for every kind, with an ordinal
    smoothing of 0, since Strands Decider v2 computes a score's confidence without one (a server otherwise
    assumes 0.1), and with the checkpoint's name (see checkpoint_name) as its source. Returns the file written.
    """
    from hmf.eval.decision.predictor import CALIBRATION_FILE

    path = os.path.join(folder, CALIBRATION_FILE)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "temperature": float(config["temperature"]),
                "temperature_by_kind": {},
                "ordinal_smoothing": 0.0,
                "method": "given",
                "source": f"the temperature of the Strands Decider v2 checkpoint {checkpoint}",
            },
            f,
            indent=2,
        )
    return path


def convert(checkpoint: str, output_dir: str, revision: Optional[str] = None, dtype: str = "bfloat16") -> None:
    """
    Args:
        checkpoint: The Strands Decider v2 checkpoint, a local folder or a model on the Hugging Face Hub.
        output_dir: Where to write the decision model. Must not exist.
        revision: The revision of the checkpoint on the Hugging Face Hub. Defaults to None, which downloads its
            default branch.
        dtype: The dtype of the decision model's backbone, "bfloat16" (the checkpoint's), "float16", or "float32".
            The head is always stored in float32, which holds the readout's bfloat16 rows exactly. Defaults to
            "bfloat16".
    """
    from hmf.eval.decision.predictor import save_prompt_settings
    from hmf.priming.decision_init import DecisionInitConfig, init_decision_model

    if os.path.exists(output_dir):
        raise ValueError(f"{output_dir} already exists.")
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {list(DTYPES)}, got {dtype!r}.")
    checkpoint_dir = _checkpoint_dir(checkpoint, revision)
    config = _read_decision_config(checkpoint_dir)
    text_config = _text_config(checkpoint_dir)
    _check_readout(checkpoint_dir, config, text_config)
    _check_tokenizer(checkpoint_dir, config)

    init_decision_model(
        DecisionInitConfig(
            base_model_name_or_path=checkpoint_dir,
            output_dir=output_dir,
            dtype=DTYPES[dtype],
            decision_head_type="label_trained",
            decision_head_init="rows_file",
            decision_label_rows_file=os.path.join(checkpoint_dir, READOUT_FILE),
            decision_label_codes=list(config["codes"]),
            decision_label_token_ids=list(config["token_ids"]),
            decision_label_logits="bfloat16",
            decision_attention="prefix_bidir",
            seed=0,  # The rows come from the readout
        )
    )
    # Copies the checkpoint's own tokenizer.json byte for byte, so that prompts are tokenized as Strands Decider does
    shutil.copyfile(os.path.join(checkpoint_dir, "tokenizer.json"), os.path.join(output_dir, "tokenizer.json"))
    calibration = _write_calibration(output_dir, config, checkpoint_name(checkpoint, checkpoint_dir))
    max_len = config["max_length_validated"]
    prompt = save_prompt_settings(output_dir, "strands_chat", False, max_len, "letters", too_long="refuse")

    provenance = config.get("provenance") or {}
    print(f"Converted {checkpoint} (trained from {provenance.get('base_model', 'an unnamed base model')}).")
    print(f"  decision model: {output_dir}")
    print(f"  calibration:    {calibration} (temperature {float(config['temperature'])}, ordinal smoothing 0)")
    print(f"  prompt:         {prompt} (strands_chat, prompts up to {max_len} tokens)")
    if "image" in config.get("inputs", []):
        print("Note: the checkpoint also reads images, and the decision model reads text only.")
    print(
        "Configs that train or evaluate it must match the checkpoint's settings:\n"
        "  decision_prompt_format: strands_chat\n"
        "  decision_option_labels: letters\n"
        f"  cutoff_len: {max_len}\n"
        "  decision_ordinal_smoothing: 0.0"
    )


if __name__ == "__main__":
    fire.Fire(convert)
