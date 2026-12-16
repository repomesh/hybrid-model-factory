"""
Holds the code that OpenDecisions and DecisionPivot share, namely turning an item into a decision row, saving the
log-probabilities of every row in one pass, and giving the probabilities of a saved row at a temperature setting.

An item becomes a row as hmf decision-serve turns a request into one, through DecisionRequest and question_row (see
server.py), so the predictor reads the same prompt that the server would. The row also holds the item's id, its task,
and, when the item has a gold answer, its label, which is the index of the gold option in the row's probabilities.

A log-probability pass writes one record per row to logprobs.jsonl, with the row's id, task, kind, option keys,
label, and the temperature that the model's saved calibration gives its kind (saved_temperature), and then either
log_probs, the row's log-probabilities over its options at temperature 1, or error, the reason the row was skipped.
Prediction files at any temperature setting are written from these records, with no model.

Option keys are the names that the benchmarks give a row's probabilities, in the order of the probabilities. For a
noul row, they are "no" and "yes", since the prompt always shows false and then true (see data/decision_prompt.py),
so that P(yes) is the probability at index 1. For a choice row, they are the option names, in the item's order, and
for a score row, they are the levels "0" to "k-1", lowest first.

A temperature setting is one of the following.

    - "raw": temperature 1 for every kind.
    - "saved": the model's calibration as the predictor applies it, which is the kind's own temperature, else the
      calibration's overall one, else 1 for a model without a calibration.
    - a number: that temperature for every kind.
    - a mapping from kind to temperature, which must give every kind that the rows have.
"""

import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from ....data.decision_prompt import NOUL_OPTION_NAMES
from ..metrics import apply_temperature, temperature_for
from ..predictor import DecisionPredictor
from ..server import DecisionRequest, question_row


LOG_PROBS_FILE = "logprobs.jsonl"
# Maps HMF's names for the two options of a noul question to the names that the benchmarks give them
NOUL_KEYS = {"false": "no", "true": "yes"}
# Temperature settings are "raw", "saved", one temperature, or one temperature per kind (see the module's docstring)
TemperatureSetting = Union[str, float, Dict[str, float]]


def sha256(path: str) -> str:
    """Returns the sha256 of a file, as a hex string."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path: str, records: Iterable[Dict[str, Any]], mode: str = "w") -> None:
    """Writes records to a JSON Lines file, one per line, or appends them with mode "a"."""
    with open(path, mode, encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def option_keys(row: Dict[str, Any]) -> List[str]:
    """Returns the names of a row's options as the benchmarks give them, in the order of the row's probabilities."""
    if row["kind"] == "noul":
        return [NOUL_KEYS[name] for name in NOUL_OPTION_NAMES]
    return [name for name, _ in row["options"]]


def item_row(item_id: str, task: str, state: Any, question: Dict[str, Any], gold: Any = None) -> Dict[str, Any]:
    """
    Returns the decision row of an item's question, as hmf decision-serve builds it, with the item's id, its task,
    and, when gold is given, its label, which is the index of the gold option in the row's probabilities. A noul
    question whose criteria are named yes and no, as DecisionPivot names them, has its criteria renamed to true and
    false first, since the server's noul schema accepts only those names.

    Args:
        item_id: The item's id.
        task: The task the row is counted under in HMF's own metrics.
        state: The item's state, as text or JSON.
        question: The item's question, as the request body holds it, with its type, instructions, and criteria.
        gold: The key of the correct option, or the index of the correct level, or None for an item without one.
    """
    if question.get("type") == "noul" and question.get("criteria"):
        names = {key: name for name, key in NOUL_KEYS.items()}
        question = {**question, "criteria": {names.get(k, k): v for k, v in question["criteria"].items()}}
    request = DecisionRequest(state=state, questions={"q": question})
    row = {**question_row(request.state, request.questions["q"]), "id": item_id, "task": task}
    if gold is not None:
        keys = option_keys(row)
        if str(gold) not in keys:
            raise ValueError(f"{item_id}: the gold answer {gold!r} is not one of the options {keys}.")
        row["label"] = keys.index(str(gold))
    return row


def log_prob_records(predictor: DecisionPredictor, rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Returns the log-probability record of each row (see the module's docstring), with the rows read in batches by
    the predictor. A row whose prompt is longer than the predictor's max_len is skipped, never shortened, and its
    record holds the reason under error.
    """
    records = []
    for row, log_probs in zip(rows, predictor.log_probs(rows)):
        record = {
            "id": row["id"],
            "task": row["task"],
            "kind": row["kind"],
            "keys": option_keys(row),
            "label": row.get("label"),
            "saved_temperature": predictor.temperature(row["kind"]),
        }
        if log_probs is None:
            length = len(predictor.model.prompt.encode(predictor.model.tokenizer, row).input_ids)
            record["error"] = f"prompt of {length} tokens exceeds the limit of {predictor.max_len} tokens"
        else:
            record["log_probs"] = log_probs
        records.append(record)
    return records


def temperature(setting: TemperatureSetting, record: Dict[str, Any]) -> float:
    """Returns the temperature that a setting (see the module's docstring) gives a record's kind."""
    if setting == "raw":
        return 1.0
    if setting == "saved":
        return float(record["saved_temperature"])
    if isinstance(setting, dict) and record["kind"] not in setting:
        raise ValueError(f"The temperatures {setting} give none for the kind {record['kind']!r}.")
    if isinstance(setting, str):
        raise ValueError(f"A temperature setting is raw, saved, a number, or one per kind, got {setting!r}.")
    return temperature_for(setting, record["kind"])


def probabilities(record: Dict[str, Any], setting: TemperatureSetting) -> Optional[Dict[str, float]]:
    """
    Returns a record's probabilities at a temperature setting, keyed by option and summing to 1, or None for a
    skipped row.
    """
    if "log_probs" not in record:
        return None
    probs = apply_temperature(record["log_probs"], temperature(setting, record))
    return dict(zip(record["keys"], probs))
