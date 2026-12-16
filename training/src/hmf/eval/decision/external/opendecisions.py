"""
Runs OpenDecisions on an HMF decision model, reading the snapshot's items, saving the model's log-probabilities of
each item once, and writing the benchmark's prediction file at each temperature setting.

    python -m hmf.eval.decision.external.opendecisions path/to/decision-model --snapshot path/to/opendecisions \\
        --out path/to/output --adapter_name_or_path path/to/lora --max_len 32768

A snapshot of OpenDecisions is a folder that holds opendecisions.jsonl, whose items each have one question. An item
becomes a row as hmf decision-serve would build it (see common.py), with the item's family as its task. A row's label
is the index of the item's expected answer, which for a noul item is 1 for "yes", since the prompt shows false and
then true. A noul item's criteria, named true and false, become the descriptions of its two options. A choice item
keeps its options in the order of its criteria, which is the order of its labels, and a score item's levels are "0"
to "k-1".

A run writes logprobs.jsonl (see common.py) into out and, for each temperature setting, runs/<name>/predictions.jsonl,
with one line {"id", "probs"} per answered item. Each line's probabilities are keyed by the item's labels, which are
"yes" and "no" for a noul item, the option ids for a choice item, and "0" to "k-1" for a score item, and they sum to
1. A skipped item has no line, which the benchmark's scorer counts as wrong.
"""

import os
from typing import Any, Dict, List, Optional, Union

from ..data import read_rows
from ..predictor import AUTO, DecisionPredictor
from .common import (
    LOG_PROBS_FILE,
    TemperatureSetting,
    item_row,
    log_prob_records,
    option_keys,
    probabilities,
    write_jsonl,
)


ITEMS_FILE = "opendecisions.jsonl"
PREDICTIONS_FILE = "predictions.jsonl"
DEFAULT_TEMPERATURES = {"raw": "raw", "saved": "saved"}


def item_to_row(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Returns the decision row of an OpenDecisions item (see the module's docstring), and raises a ValueError for an item
    whose labels are not the row's option keys, since its predictions would then be keyed by names the scorer does
    not read.
    """
    row = item_row(
        item["id"],
        item.get("family") or item.get("tier"),
        item["state"],
        item["question"],
        item.get("expected"),
    )
    if "labels" in item and sorted(option_keys(row)) != sorted(item["labels"]):
        raise ValueError(f"{item['id']}: the labels {item['labels']} are not the options {option_keys(row)}.")
    return row


def load_rows(snapshot: str) -> List[Dict[str, Any]]:
    """Returns the decision rows of every item in the snapshot's opendecisions.jsonl, in file order."""
    return [item_to_row(item) for item in read_rows(os.path.join(snapshot, ITEMS_FILE))]


def save_log_probs(predictor: DecisionPredictor, snapshot: str, out: str) -> str:
    """Returns the path of logprobs.jsonl in out, written with the record of every item in the snapshot."""
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, LOG_PROBS_FILE)
    write_jsonl(path, log_prob_records(predictor, load_rows(snapshot)))
    return path


def write_predictions(out: str, name: str, temperature: TemperatureSetting) -> str:
    """
    Returns the path of runs/<name>/predictions.jsonl in out, written from the records in out's logprobs.jsonl at a
    temperature setting (see common.py), with one line per answered item.
    """
    records = read_rows(os.path.join(out, LOG_PROBS_FILE))
    folder = os.path.join(out, "runs", name)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, PREDICTIONS_FILE)
    lines = ({"id": r["id"], "probs": probabilities(r, temperature)} for r in records if "log_probs" in r)
    write_jsonl(path, lines)
    return path


def run(
    predictor: DecisionPredictor,
    snapshot: str,
    out: str,
    temperatures: Optional[Dict[str, TemperatureSetting]] = None,
) -> Dict[str, str]:
    """
    Returns the path of the prediction file of each temperature setting, by name, after saving the log-probabilities
    of every item in the snapshot and writing a prediction file for each setting.

    Args:
        predictor: The model, with its calibration if "saved" is among the settings.
        snapshot: The folder that holds opendecisions.jsonl.
        out: The folder to write to.
        temperatures: The temperature setting of each prediction file, by name (see common.py). Defaults to
            DEFAULT_TEMPERATURES, temperature 1 as raw and the model's calibration as saved.
    """
    save_log_probs(predictor, snapshot, out)
    temperatures = DEFAULT_TEMPERATURES if temperatures is None else temperatures
    return {name: write_predictions(out, name, setting) for name, setting in temperatures.items()}


def main(
    model_name_or_path: str,
    snapshot: str,
    out: str,
    adapter_name_or_path: Optional[str] = None,
    temperatures: Optional[Dict[str, TemperatureSetting]] = None,
    max_len: Union[int, None, str] = AUTO,
    calibration: Optional[str] = "auto",
    device: Optional[str] = None,
) -> None:
    """
    Runs OpenDecisions on a decision model and writes its prediction files.

    Args:
        model_name_or_path: The decision model.
        snapshot: The folder that holds opendecisions.jsonl.
        out: The folder to write to.
        adapter_name_or_path: The model's LoRA adapter. Defaults to None.
        temperatures: The temperature setting of each prediction file, by name (see common.py). Defaults to raw and
            saved.
        max_len: The longest prompt, in tokens, beyond which items are skipped. Defaults to "auto", the model's.
        calibration: The calibration that the saved setting applies, which is "auto" (the model's saved
            calibration, if any), the path of a calibration file, or None (temperature 1). Defaults to "auto".
        device: Where to run the model. Defaults to the first GPU if there is one, else the CPU.
    """
    predictor = DecisionPredictor(
        model_name_or_path, adapter_name_or_path, device=device, max_len=max_len, calibration=calibration
    )
    for name, path in run(predictor, snapshot, out, temperatures).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
