"""
Tests for evaluation suites (hmf/eval/decision/suite.py) and the decision-eval and decision-serve commands,
with conftest.py's tiny model:

    - reading a suite file, with overrides, required keys, a file with nothing to run, and data by dataset name or
      path;
    - partial suites run only their sections, such as only benchmarks or only calibration;
    - a pair benchmark, scored whole and reported in the summary's table of pairs;
    - a full suite with JevBench, against a stand-in for JevBench's harness (same command line, asks the
      suite's server), which the suite starts and stops;
    - the JevBench section is checked before anything runs, including the checkout, its commit, the output
      folder, the port, and the reference runs;
    - OpenDecisions and DecisionPivot sections, against checkouts with hand-written items and stand-in scorers with
      the same command lines and outputs as theirs, which cover their files and main scores, the temperature
      setting, which moves the probabilities, but not the answers, the fallback to temperature 1 without a
      calibration, each section's max_len, and their checks before anything runs;
    - the commands, through HMF's launcher.
"""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from hmf.eval.decision.predictor import CALIBRATION_FILE
from hmf.eval.decision.suite import load_suite, resolve_data, run_suite


def _suite(tmp_path, trained, **sections) -> str:
    suite = {"model_name_or_path": trained["model_dir"], "adapter_name_or_path": trained["adapter_dir"],
             "output_dir": str(tmp_path / "reports"), **sections}
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(suite))
    return str(path)


def _no_saved_calibration(trained) -> None:
    path = Path(trained["adapter_dir"]) / CALIBRATION_FILE
    if path.exists():
        path.unlink()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# Reading a suite


def test_load_suite(tmp_path, trained):
    path = _suite(tmp_path, trained, benchmarks=[{"name": "toy", "data": trained["data"]}], max_len=4096)
    assert load_suite(path, ["max_len=512", "output_dir=elsewhere"])["max_len"] == 512

    with pytest.raises(ValueError, match="set model_name_or_path"):
        load_suite(path, ["model_name_or_path=null"])
    with pytest.raises(ValueError, match="nothing to run"):
        load_suite(_suite(tmp_path, trained))


def test_resolve_data(tmp_path):
    (tmp_path / "dataset_info.json").write_text(json.dumps({"toy": {"file_name": "folder/toy.jsonl"}}))
    assert resolve_data({"data": "a/b.jsonl"}) == "a/b.jsonl"
    assert resolve_data({"dataset": "toy"}, str(tmp_path)) == os.path.join(str(tmp_path), "folder/toy.jsonl")
    for entry in ({"data": "x", "dataset": "toy"}, {"name": "nothing"}):
        with pytest.raises(ValueError, match="either dataset"):
            resolve_data(entry, str(tmp_path))


# Partial suites


def test_only_benchmarks(tmp_path, trained):
    _no_saved_calibration(trained)
    path = _suite(tmp_path, trained, benchmarks=[{"name": "toy", "data": trained["data"], "split": "all", "limit": 0}])

    results = run_suite(path)

    reports = tmp_path / "reports"
    assert sorted(os.listdir(reports)) == ["summary.md", "toy.json"]  # no calibration, no JevBench
    assert results["calibration_used"] == "none (temperature 1)"
    assert results["benchmarks"]["toy"]["overall"]["n"] == 91 and results["benchmarks"]["toy"]["num_skipped"] == 0
    summary = (reports / "summary.md").read_text()
    assert "Calibration: none (temperature 1)" in summary and "| toy | 91 |" in summary


def test_only_calibration(tmp_path, trained):
    path = _suite(tmp_path, trained, calibration={"data": trained["data"], "split": "all", "limit": 0})

    results = run_suite(path)

    reports = tmp_path / "reports"
    assert sorted(os.listdir(reports)) == ["calibration.json", "summary.md"]
    saved = Path(trained["adapter_dir"]) / CALIBRATION_FILE
    assert json.loads((reports / "calibration.json").read_text()) == json.loads(saved.read_text())
    assert results["calibration"]["num_rows"] == 91
    assert "Calibration (nll) on 91 rows" in (reports / "summary.md").read_text()  # nll, the default method



def test_pair_benchmark_is_scored_whole_and_reported_as_pairs(tmp_path, trained):
    _no_saved_calibration(trained)
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text("".join(json.dumps(trained["row"](i)) + "\n" for i in range(20)))
    path = _suite(tmp_path, trained, benchmarks=[{"name": "toy_pairs", "data": str(pairs), "pairs": True}])

    results = run_suite(path)

    report = results["benchmarks"]["toy_pairs"]
    assert report["split"] == "all" and report["overall"]["n"] == 20 and report["pairs"]["pairs"] == 10
    summary = (tmp_path / "reports" / "summary.md").read_text()
    assert "| benchmark | pairs | pairs left out |" in summary and "| toy_pairs | 10 | 0 |" in summary


# JevBench


# A stand-in for JevBench's harness, with its command line. `run` asks the server each task (choice
# questions) and records whether the answer is the task's, and `summarize` counts the correct answers
FAKE_CLI = """
import argparse, json, urllib.request

def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run")
    for flag in ("--tasks", "--adapter", "--endpoint", "--key-env", "--model", "--run-label", "--cost-basis",
                 "--reserve-usd", "--results", "--raw-dir", "--ledger"):
        run.add_argument(flag)
    summarize = commands.add_parser("summarize")
    for flag in ("--tasks", "--results", "--ledger", "--public-export"):
        summarize.add_argument(flag)
    args = parser.parse_args()
    if args.command == "run":
        with open(args.results, "w") as out:
            for line in open(args.tasks):
                task = json.loads(line)
                body = json.dumps({"state": task["state"], "questions": {"decision": task["question"]}}).encode()
                request = urllib.request.Request(args.endpoint + "/v1/systemone", data=body,
                                                 headers={"Content-Type": "application/json"})
                answer = json.load(urllib.request.urlopen(request))["answers"]["decision"]
                correct = answer["choice"] == task["answer"]
                out.write(json.dumps({"task_id": task["id"], "ok": True, "correct": correct}) + "\\n")
        open(args.ledger, "w").close()
    else:
        records = [json.loads(line) for line in open(args.results)]
        json.dump({"n_correct": sum(r["correct"] for r in records), "n_attempted": len(records)},
                  open(args.public_export, "w"))

if __name__ == "__main__":
    main()
"""


@pytest.fixture
def fake_jevbench(tmp_path) -> dict:
    """A JevBench checkout (a git repository) with 6 public tasks and the stand-in harness."""
    root = tmp_path / "jevbench"
    (root / "datasets" / "public").mkdir(parents=True)
    (root / "jevbench").mkdir()
    (root / "jevbench" / "__init__.py").write_text("")
    (root / "jevbench" / "cli.py").write_text(FAKE_CLI)
    for part, offset in (("original", 0), ("easy", 2), ("hard", 4)):
        question = {"type": "choice", "instructions": "question ?", "criteria": {"refund": None, "ignore": None}}
        tasks = [{"id": f"t{offset + i}", "state": "state state", "answer": "refund", "question": question}
                 for i in range(2)]
        (root / "datasets" / "public" / f"{part}.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    git = ["git", "-C", str(root), "-c", "user.email=test@example.com", "-c", "user.name=test"]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "tasks"], check=True)
    commit = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    reference = tmp_path / "reference.jsonl"  # a reference run that answers every task correctly
    reference.write_text("".join(json.dumps({"task_id": f"t{i}", "correct": True}) + "\n" for i in range(6)))
    return {"dir": str(root), "commit": commit, "reference": str(reference)}


def test_full_suite_with_jevbench(tmp_path, trained, fake_jevbench):
    port = _free_port()
    path = _suite(
        tmp_path, trained,
        calibration={"data": trained["data"], "split": "calib", "limit": 0},
        benchmarks=[{"name": "toy", "data": trained["data"], "split": "test", "limit": 0}],
        jevbench={"dir": fake_jevbench["dir"], "commit": fake_jevbench["commit"], "max_len": 200, "port": port,
                  "compare": [{"name": "reference", "results": fake_jevbench["reference"]}]},
    )

    results = run_suite(path)

    reports = tmp_path / "reports"
    assert {"calibration.json", "toy.json", "summary.md", "jevbench"} <= set(os.listdir(reports))
    assert {"tasks.jsonl", "results.jsonl", "summary.json", "compare_reference.json"} <= set(
        os.listdir(reports / "jevbench")
    )
    assert results["jevbench"]["summary"]["n_attempted"] == 6 and results["jevbench"]["max_len"] == 200
    comparison = results["jevbench"]["comparisons"]["reference"]
    assert comparison["n"] == 6 and comparison["a_correct"] == 6
    summary = (reports / "summary.md").read_text()
    assert "JevBench (window 200)" in summary and "against reference" in summary
    # The server is stopped, so nothing accepts connections on its port anymore
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.parametrize("problem", ["no checkout", "other commit", "output inside", "port taken", "no reference"])
def test_jevbench_section_is_checked_first(tmp_path, trained, fake_jevbench, problem):
    jevbench = {"dir": fake_jevbench["dir"], "commit": fake_jevbench["commit"], "port": _free_port(),
                "compare": [{"name": "reference", "results": fake_jevbench["reference"]}]}
    overrides, message, holder = [], None, None
    if problem == "no checkout":
        jevbench["dir"], message = str(tmp_path / "missing"), "must be a JevBench checkout"
    elif problem == "other commit":
        jevbench["commit"], message = "0" * 40, "Check out that commit"
    elif problem == "output inside":
        overrides, message = [f"output_dir={fake_jevbench['dir']}/reports"], "outside the JevBench checkout"
    elif problem == "port taken":
        holder = socket.socket()
        holder.bind(("127.0.0.1", jevbench["port"]))
        holder.listen()
        message = "already listens"
    else:
        jevbench["compare"][0]["results"], message = str(tmp_path / "missing.jsonl"), "no results file"
    path = _suite(tmp_path, trained, jevbench=jevbench)
    try:
        with pytest.raises(ValueError, match=message):
            run_suite(path, *overrides)
    finally:
        if holder is not None:
            holder.close()
    assert not (tmp_path / "reports").exists()  # nothing ran


# OpenDecisions and DecisionPivot


FAKE_OD_SCORER = """
import json, os, sys

# A stand-in for OpenDecisions' scorer, in which intelligence is the share of items whose top option is the expected
# one, calibration the mean probability of the top option, and capability their mean, printed as the scorer prints them
here = os.path.dirname(os.path.abspath(__file__))
items = [json.loads(line) for line in open(os.path.join(here, "opendecisions.jsonl"))]
predictions = {p["id"]: p["probs"] for p in map(json.loads, open(sys.argv[1]))}
right, confidence = 0, []
for item in items:
    probs = predictions.get(item["id"])
    if probs is not None:
        top = max(probs, key=probs.get)
        right += top == str(item["expected"])
        confidence.append(probs[top])
intelligence = 100 * right / len(items)
calibration = 100 * sum(confidence) / len(confidence)
print(f"Capability {(intelligence + calibration) / 2:.1f}  (Intelligence {intelligence:.1f}, "
      f"Calibration {calibration:.1f});  {len(predictions)} of {len(items)} items predicted")
print("by family: ...")
"""

FAKE_DP_SCORER = """
import json, os, sys

# A stand-in for DecisionPivot's scorer, run from its checkout as score.py name=RUN --out DIR, in which each task's
# pair_accuracy is the share of its gold items whose top option is the gold one
name, run = sys.argv[1].split("=", 1)
out = sys.argv[sys.argv.index("--out") + 1]
tasks = []
for task in sorted(os.listdir("tasks")):
    items = [json.loads(line) for line in open(os.path.join("tasks", task, "items.jsonl"))]
    track = json.load(open(os.path.join("tasks", task, "task.json")))["track"]
    answers = {a["id"]: a.get("p") for a in map(json.loads, open(os.path.join(run, task + ".jsonl")))}
    gold = [item for item in items if item["gold"] is not None]
    right = sum(bool(answers.get(i["id"])) and max(answers[i["id"]], key=answers[i["id"]].get) == str(i["gold"])
                for i in gold)
    tasks.append({"task": task, "track": track, "pair_accuracy": right / len(gold)})
os.makedirs(out, exist_ok=True)
json.dump({name: tasks, name + "::layers": {}}, open(os.path.join(out, "scores.json"), "w"))
print("overall 0.0 over 0 layers")
"""

OD_SUITE_ITEMS = [
    {"id": f"od-{i}", "family": "routing", "state": "state " * (1 + i % 3),
     "question": {"type": "choice", "instructions": "question ?",
                  "criteria": {"refund": None, "ignore": "low", "escalate": "high"}},
     "labels": ["refund", "ignore", "escalate"], "expected": ("refund", "ignore", "escalate")[i % 3]}
    for i in range(6)
] + [
    {"id": "od-noul", "family": "routing", "state": "state answer",
     "question": {"type": "noul", "instructions": "question ?", "criteria": {"true": "high", "false": "low"}},
     "labels": ["no", "yes"], "expected": "yes"},
]


def _dp_item(task: str, i: int, state: str = "state state") -> dict:
    return {"id": f"{task}:{i}", "state": state,
            "questions": {"q": {"type": "choice", "instructions": "question ?",
                                "criteria": {"yes": "high", "no": "low"}}},
            "gold": ("yes", "no")[i % 2], "soft": None, "group": f"g{i // 2}"}


def _git_repository(root: Path) -> str:
    """Makes root a git repository with one commit of everything in it, and returns that commit."""
    git = ["git", "-C", str(root), "-c", "user.email=test@example.com", "-c", "user.name=test"]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "items"], check=True)
    return subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def fake_external(tmp_path) -> dict:
    """Checkouts of OpenDecisions and DecisionPivot (git repositories) with hand-written items and stand-in scorers."""
    od = tmp_path / "opendecisions"
    od.mkdir()
    (od / "opendecisions.jsonl").write_text("".join(json.dumps(item) + "\n" for item in OD_SUITE_ITEMS))
    (od / "score.py").write_text(FAKE_OD_SCORER)
    dp = tmp_path / "decisionpivot"
    tasks = {"policy": ("core", [_dp_item("policy", i) for i in range(4)]),
             "reference_set": ("reference", [_dp_item("reference_set", i) for i in range(2)]
                               + [_dp_item("reference_set", 2, "state " * 300)])}
    for task, (track, items) in tasks.items():
        (dp / "tasks" / task).mkdir(parents=True)
        (dp / "tasks" / task / "items.jsonl").write_text("".join(json.dumps(item) + "\n" for item in items))
        (dp / "tasks" / task / "task.json").write_text(json.dumps({"track": track}))
    (dp / "score.py").write_text(FAKE_DP_SCORER)
    return {"opendecisions": {"dir": str(od), "commit": _git_repository(od)},
            "decisionpivot": {"dir": str(dp), "commit": _git_repository(dp)}}


def test_suite_with_opendecisions_and_decisionpivot(tmp_path, trained, fake_external):
    path = _suite(
        tmp_path, trained,
        calibration={"data": trained["data"], "split": "calib", "limit": 0},
        opendecisions={**fake_external["opendecisions"], "max_len": None},
        decisionpivot={**fake_external["decisionpivot"], "max_len": None},
    )

    results = run_suite(path)

    reports = tmp_path / "reports"
    od, dp = reports / "opendecisions", reports / "decisionpivot"
    assert {"logprobs.jsonl", "runs", "score.txt", "score.json"} <= set(os.listdir(od))
    assert (od / "runs" / "suite" / "predictions.jsonl").is_file()
    assert {"logprobs.jsonl", "runs", "scores", "score.txt", "score.json"} <= set(os.listdir(dp))
    # The main scores are read from the scorers' own outputs
    first_line = (od / "score.txt").read_text().splitlines()[0]
    assert first_line.startswith(f"Capability {results['opendecisions']['capability']:.1f} ")
    assert results["opendecisions"]["items"] == results["opendecisions"]["predicted"] == len(OD_SUITE_ITEMS)
    scores = json.loads((dp / "scores" / "scores.json").read_text())["suite"]
    core = [task["pair_accuracy"] for task in scores if task["track"] == "core"]
    assert results["decisionpivot"]["core_pair_accuracy"] == pytest.approx(100 * sum(core) / len(core))
    assert (results["decisionpivot"]["core_tasks"], results["decisionpivot"]["tasks"]) == (1, 2)
    assert results["opendecisions"]["temperature"] == results["decisionpivot"]["temperature"] == "saved"
    assert json.loads((od / "score.json").read_text()) == results["opendecisions"]
    summary = (reports / "summary.md").read_text()
    assert "OpenDecisions (temperature saved, window no limit): capability" in summary
    assert "DecisionPivot (temperature saved, window no limit): mean core pair accuracy" in summary


def test_temperature_moves_the_probabilities_but_not_the_answers(tmp_path, trained, fake_external):
    reports = {}
    for name, temperature in (("raw", "raw"), ("hot", 3.0), ("by_kind", {"choice": 0.5, "noul": 2.0, "score": 1.0})):
        path = _suite(tmp_path, trained, output_dir=str(tmp_path / name),
                      opendecisions={**fake_external["opendecisions"], "temperature": temperature},
                      decisionpivot={**fake_external["decisionpivot"], "temperature": temperature})
        reports[name] = run_suite(path)
    raw, hot, by_kind = (reports[name]["opendecisions"] for name in ("raw", "hot", "by_kind"))
    assert raw["intelligence"] == hot["intelligence"] == by_kind["intelligence"]
    assert hot["calibration"] < raw["calibration"]  # a higher temperature makes the top option less likely
    assert (raw["temperature"], hot["temperature"]) == ("raw", "3.0")
    assert json.loads(by_kind["temperature"]) == {"choice": 0.5, "noul": 2.0, "score": 1.0}
    pair_accuracy = {reports[name]["decisionpivot"]["core_pair_accuracy"] for name in reports}
    assert len(pair_accuracy) == 1


def test_saved_temperature_without_a_calibration_is_temperature_1(tmp_path, trained, fake_external):
    _no_saved_calibration(trained)
    saved = run_suite(_suite(tmp_path, trained, output_dir=str(tmp_path / "saved"),
                             opendecisions=fake_external["opendecisions"]))["opendecisions"]
    raw = run_suite(_suite(tmp_path, trained, output_dir=str(tmp_path / "raw"),
                           opendecisions={**fake_external["opendecisions"], "temperature": "raw"}))["opendecisions"]
    assert saved["temperature"] == "saved (none found, so 1)"
    def without_temperature(report):
        return {key: value for key, value in report.items() if key != "temperature"}

    assert without_temperature(saved) == without_temperature(raw)
    assert "temperature saved (none found, so 1)" in (tmp_path / "saved" / "summary.md").read_text()


def test_each_section_has_its_own_max_len(tmp_path, trained, fake_external):
    path = _suite(tmp_path, trained, max_len=4096, decisionpivot={**fake_external["decisionpivot"], "max_len": 64})
    results = run_suite(path)
    report = results["decisionpivot"]
    assert (report["max_len"], report["skipped"]) == (64, 1)  # the item of 300 words is skipped, not shortened
    answers = (tmp_path / "reports" / "decisionpivot" / "runs" / "suite" / "reference_set.jsonl").read_text()
    assert sum("error" in json.loads(line) for line in answers.splitlines()) == 1
    assert "1 items skipped as too long" in (tmp_path / "reports" / "summary.md").read_text()

    path = _suite(tmp_path, trained, max_len=4096, output_dir=str(tmp_path / "unlimited"),
                  decisionpivot={**fake_external["decisionpivot"], "max_len": None})
    assert run_suite(path)["decisionpivot"]["skipped"] == 0


@pytest.mark.parametrize(
    "problem", ["no checkout", "no scorer", "other commit", "output inside", "bad temperature", "kind missing",
                "unknown task"],
)
def test_external_sections_are_checked_first(tmp_path, trained, fake_external, problem):
    section = "decisionpivot" if problem == "unknown task" else "opendecisions"
    settings, overrides = dict(fake_external[section]), []
    if problem == "no checkout":
        settings["dir"], message = str(tmp_path / "missing"), "must be a checkout of OpenDecisions"
    elif problem == "no scorer":
        os.remove(os.path.join(settings["dir"], "score.py"))
        message = "has no score.py"
    elif problem == "other commit":
        settings["commit"], message = "0" * 40, "Check out that commit"
    elif problem == "output inside":
        overrides, message = [f"output_dir={settings['dir']}/reports"], "outside the OpenDecisions checkout"
    elif problem == "bad temperature":
        settings["temperature"], message = "hot", "temperature must be saved, raw"
    elif problem == "kind missing":
        settings["temperature"], message = {"choice": 0.5}, "temperature must be saved, raw"
    else:
        settings["tasks"], message = ["policy", "missing_task"], "no items file for the tasks"
    path = _suite(tmp_path, trained, **{section: settings})
    with pytest.raises(ValueError, match=message):
        run_suite(path, *overrides)
    assert not (tmp_path / "reports").exists()  # nothing ran


# The commands


def _launch(*argv: str) -> subprocess.CompletedProcess:
    code = f"import sys; sys.argv = {['hmf', *argv]!r}; from hmf.launcher import launch; launch()"
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_decision_eval_command(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps({"task_id": "t0", "correct": True}) + "\n")
    b.write_text(json.dumps({"task_id": "t0", "correct": False}) + "\n")
    result = _launch("decision-eval", "compare", str(a), str(b))
    assert result.returncode == 0, result.stderr
    assert "exact McNemar p = 1.0000" in result.stdout


def test_decision_serve_command_refuses_other_hosts(trained):
    result = _launch("decision-serve", trained["model_dir"], "--host", "0.0.0.0")
    assert result.returncode != 0 and "Refusing to listen on 0.0.0.0" in result.stderr


def test_calibration_with_a_gate(tmp_path, trained):
    gate = {"rule": "accuracy", "target": 0.0, "min_count": 1}
    path = _suite(tmp_path, trained, calibration={"data": trained["data"], "split": "calib", "limit": 0, "gate": gate},
                  benchmarks=[{"name": "toy", "data": trained["data"], "split": "test", "limit": 0}])

    results = run_suite(path)

    assert set(results["calibration"]["gate"]["thresholds"]) == {"noul", "choice", "score"}
    assert results["benchmarks"]["toy"]["gate"]["overall"]["rows"] == results["benchmarks"]["toy"]["overall"]["n"]
    summary = (tmp_path / "reports" / "summary.md").read_text()
    assert "Gate (accuracy 0.0), thresholds by kind" in summary and "| toy | " in summary.split("taken by the gate")[1]


def test_gate_settings_are_checked_first(tmp_path, trained):
    path = _suite(tmp_path, trained, calibration={"data": trained["data"], "gate": {"rule": "x", "target": 1}})
    with pytest.raises(ValueError, match="Unknown gate rule"):
        run_suite(path)
    assert not (tmp_path / "reports").exists()  # before anything ran
