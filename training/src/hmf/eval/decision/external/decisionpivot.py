"""
Runs DecisionPivot on an HMF decision model, reading the items of the snapshot's tasks, saving the model's
log-probabilities of each item once, and writing the benchmark's answer files at each temperature setting.

    python -m hmf.eval.decision.external.decisionpivot path/to/decision-model --snapshot path/to/decisionpivot \\
        --out path/to/output --adapter_name_or_path path/to/lora --max_len 32768 --tasks xstest,policy_case

A snapshot of DecisionPivot is a folder that holds tasks/<task>/items.jsonl for each task, in which every item has
one question, under the key q. An item becomes a row as hmf decision-serve would build it (see common.py), with its
task folder's name as its task. A choice item keeps its options in the order of its criteria, which the file fixes
per item, and a yes/no question asked as a choice, with the options yes and no, stays a choice of two options, as a
server would answer it. A score item's levels are "0" to "k-1". A row's label is the index of the item's gold option,
and an item with only a soft label (gold is null) has no label.

A run writes logprobs.jsonl (see common.py) into out, with _items.json, which maps each task read to the sha256 of
its items file, and, for each temperature setting, a run folder runs/<name>/ with a copy of _items.json and one
answer file <task>.jsonl per task. An answer file has one line per item, which is {"id", "p"} with the probabilities by
option key for an answered item, or {"id", "error"} with the reason for a skipped one, so that the scorer counts the
item as wrong and still counts the task. DecisionPivot's scorer leaves out a task whose hash in _items.json differs
from the one its task.json declares, so answers made on items of another revision are never scored as current.
"""

import json
import os
import shutil
from typing import Dict, List, Optional, Sequence, Tuple, Union

from ..data import read_rows
from ..predictor import AUTO, DecisionPredictor
from .common import LOG_PROBS_FILE, TemperatureSetting, item_row, log_prob_records, probabilities, sha256, write_jsonl


ITEMS_HASH_FILE = "_items.json"
DEFAULT_TEMPERATURES = {"raw": "raw", "saved": "saved"}


def items_path(snapshot: str, task: str) -> str:
    """Returns the path of a task's items file in the snapshot."""
    return os.path.join(snapshot, "tasks", task, "items.jsonl")


def task_names(snapshot: str, tasks: Optional[Sequence[str]] = None) -> List[str]:
    """
    Returns the tasks to read, which are the given ones, else every task folder of the snapshot that has an items
    file, in sorted order, and raises a ValueError when a given task has no items file.
    """
    if tasks is None:
        folder = os.path.join(snapshot, "tasks")
        return sorted(task for task in os.listdir(folder) if os.path.isfile(items_path(snapshot, task)))
    missing = [task for task in tasks if not os.path.isfile(items_path(snapshot, task))]
    if missing:
        raise ValueError(f"The snapshot {snapshot} has no items file for the tasks {missing}.")
    return list(tasks)


def load_rows(snapshot: str, task: str) -> Tuple[List[Dict], str]:
    """Returns the decision rows of a task's items, in file order, and the sha256 of the items file they come from."""
    path = items_path(snapshot, task)
    rows = [item_row(item["id"], task, item["state"], item["questions"]["q"], item.get("gold"))
            for item in read_rows(path)]
    return rows, sha256(path)


def save_log_probs(
    predictor: DecisionPredictor, snapshot: str, out: str, tasks: Optional[Sequence[str]] = None
) -> str:
    """
    Returns the path of logprobs.jsonl in out, written with the record of every item of the tasks (all of the
    snapshot's by default), one task at a time, and writes _items.json in out with the sha256 of each items file read.
    """
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, LOG_PROBS_FILE)
    hashes = {}
    # Each task's records are appended as soon as they are ready, so the file is emptied first
    write_jsonl(path, [])
    for task in task_names(snapshot, tasks):
        rows, hashes[task] = load_rows(snapshot, task)
        write_jsonl(path, log_prob_records(predictor, rows), mode="a")
    with open(os.path.join(out, ITEMS_HASH_FILE), "w", encoding="utf-8") as f:
        json.dump(hashes, f, indent=1)
    return path


def write_predictions(out: str, name: str, temperature: TemperatureSetting) -> str:
    """
    Returns the path of the run folder runs/<name>/ in out, written from the records in out's logprobs.jsonl at a
    temperature setting (see common.py), with one answer file per task and a copy of out's _items.json.
    """
    by_task: Dict[str, List[Dict]] = {}
    for record in read_rows(os.path.join(out, LOG_PROBS_FILE)):
        probs = probabilities(record, temperature)
        line = {"id": record["id"], "error": record["error"]} if probs is None else {"id": record["id"], "p": probs}
        by_task.setdefault(record["task"], []).append(line)
    folder = os.path.join(out, "runs", name)
    os.makedirs(folder, exist_ok=True)
    for task, lines in by_task.items():
        write_jsonl(os.path.join(folder, f"{task}.jsonl"), lines)
    shutil.copyfile(os.path.join(out, ITEMS_HASH_FILE), os.path.join(folder, ITEMS_HASH_FILE))
    return folder


def run(
    predictor: DecisionPredictor,
    snapshot: str,
    out: str,
    temperatures: Optional[Dict[str, TemperatureSetting]] = None,
    tasks: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """
    Returns the run folder of each temperature setting, by name, after saving the log-probabilities of every item of
    the tasks and writing a run folder for each setting.

    Args:
        predictor: The model, with its calibration if "saved" is among the settings.
        snapshot: The folder that holds tasks/<task>/items.jsonl.
        out: The folder to write to.
        temperatures: The temperature setting of each run, by name (see common.py). Defaults to
            DEFAULT_TEMPERATURES, temperature 1 as raw and the model's calibration as saved.
        tasks: The tasks to run. Defaults to None, every task of the snapshot.
    """
    save_log_probs(predictor, snapshot, out, tasks)
    temperatures = DEFAULT_TEMPERATURES if temperatures is None else temperatures
    return {name: write_predictions(out, name, setting) for name, setting in temperatures.items()}


def main(
    model_name_or_path: str,
    snapshot: str,
    out: str,
    adapter_name_or_path: Optional[str] = None,
    tasks: Optional[Sequence[str]] = None,
    temperatures: Optional[Dict[str, TemperatureSetting]] = None,
    max_len: Union[int, None, str] = AUTO,
    calibration: Optional[str] = "auto",
    device: Optional[str] = None,
) -> None:
    """
    Runs DecisionPivot on a decision model and writes its answer files.

    Args:
        model_name_or_path: The decision model.
        snapshot: The folder that holds tasks/<task>/items.jsonl.
        out: The folder to write to.
        adapter_name_or_path: The model's LoRA adapter. Defaults to None.
        tasks: The tasks to run. Defaults to None, every task of the snapshot.
        temperatures: The temperature setting of each run, by name (see common.py). Defaults to raw and saved.
        max_len: The longest prompt, in tokens, beyond which items are skipped. Defaults to "auto", the model's.
        calibration: The calibration that the saved setting applies, which is "auto" (the model's saved
            calibration, if any), the path of a calibration file, or None (temperature 1). Defaults to "auto".
        device: Where to run the model. Defaults to the first GPU if there is one, else the CPU.
    """
    # Fire passes a single task on the command line as a string rather than a list
    tasks = [tasks] if isinstance(tasks, str) else tasks
    predictor = DecisionPredictor(
        model_name_or_path, adapter_name_or_path, device=device, max_len=max_len, calibration=calibration
    )
    for name, path in run(predictor, snapshot, out, temperatures, tasks).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
