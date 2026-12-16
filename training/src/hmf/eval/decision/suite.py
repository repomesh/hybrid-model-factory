"""
Evaluation suites, which run calibration, a list of benchmarks, JevBench, OpenDecisions, and DecisionPivot from one
YAML file with one command, writing every result to one folder.

    hmf decision-eval run examples/decision/eval/strands_v19.yaml model_name_or_path=... \\
        adapter_name_or_path=... output_dir=reports/my-model

Values on the command line (key=value, e.g. jevbench.max_len=3072) override the file. A suite file has:

    model_name_or_path: the decision model (required)
    adapter_name_or_path: its LoRA adapter (the training output_dir), if any
    output_dir: where the reports go (required)
    max_len, prompt_format, force_bos, option_labels, ordinal_smoothing, seed, dataset_dir: as for calibrate and
    evaluate
    cuda_graphs: whether the model answers through CUDA graphs (see graphs.py), false by default
    compile_hyper_connections: whether the backbone's hyper-connections (Qwen4's) are compiled, false by default
    model_settings: settings set in the backbone's config when the model loads, as a mapping or a YAML file's path
        (see predictor.py's load_model_settings), such as the speed settings in examples/decision/settings/
    calibration: {dataset or data, split, limit, method, gate}: fitted first, and used by everything after;
        gate, optional, holds the gate settings (rule, target, params, take_options, min_count,
        use_weights; see gate.py), and the benchmarks then report what the gate takes
    benchmarks: [{name, dataset or data, split, limit, pairs}, ...]: each evaluated in turn; pairs: true for a
        pair file (see evaluate.py), which is scored whole
    jevbench: {dir, commit, max_len, port, compare: [{name, results, run}, ...]}: JevBench on a server the
        run starts and stops
    opendecisions: {dir, commit, max_len, temperature}: OpenDecisions from a checkout of it, scored with its own
        score.py
    decisionpivot: {dir, commit, max_len, temperature, tasks}: DecisionPivot from a checkout of it, on every task
        or the given ones, scored with its own score.py

Every section is optional, and the run does only what the file has (at least one of calibration,
benchmarks, jevbench, opendecisions and decisionpivot). A data file is a dataset name of
data/dataset_info.json (dataset) or a path (data). Without a calibration section, everything uses the
model's saved calibration if it has one, else temperature 1.

OpenDecisions and DecisionPivot are answered by the suite's model, with no server, from the items of the checkout's
current revision (see external/). Their temperature is "saved" by default, which is the calibration everything else
uses, namely the one the suite fits, else the model's saved one, else temperature 1, which the run then names in its
log and in the summary. It may instead be "raw" (temperature 1), a number for every kind, or one per kind (choice,
noul, score). Their max_len, the longest prompt answered, is the suite's by default. Longer items are skipped, never
shortened, and the scorers count them as wrong. The summary reports OpenDecisions' capability, with its intelligence
and calibration as its scorer prints them, and DecisionPivot's mean pair accuracy over its core tasks, from its
scorer's scores.json.

Into output_dir, the run writes calibration.json (a copy of the calibration saved in the adapter's
folder), <name>.json for each benchmark (as evaluate writes it), jevbench/ (JevBench's results and
summary, and compare_<name>.json for each comparison), opendecisions/ and decisionpivot/ (the saved
log-probabilities, the prediction files, the scorer's output, and score.json with the main score), and summary.md (a
table of every result), and it prints the table.
"""

import contextlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

from ...data.decision_prompt import DECISION_KINDS
from ...extras import logging
from .calibrate import calibrate
from .evaluate import evaluate
from .external import decisionpivot, opendecisions
from .external.common import LOG_PROBS_FILE
from .gate import check_gate_settings
from .jevbench import compare, load_results
from .predictor import AUTO, DecisionPredictor, calibration_path, load_calibration, load_model_settings


logger = logging.get_logger(__name__)


EXTERNAL = ("opendecisions", "decisionpivot")
SECTIONS = ("calibration", "benchmarks", "jevbench", *EXTERNAL)
EXTERNAL_NAMES = {"opendecisions": "OpenDecisions", "decisionpivot": "DecisionPivot"}
# The file or folder whose presence shows that a checkout is the benchmark's
EXTERNAL_ITEMS = {"opendecisions": opendecisions.ITEMS_FILE, "decisionpivot": "tasks"}
RUN_NAME = "suite"  # the run's name in the benchmarks' run folders and in DecisionPivot's scores.json
# The first line of OpenDecisions' scorer, e.g., "Capability 70.0  (Intelligence 60.0, Calibration 80.0);  2352 of
# 2352 items predicted"
OD_SCORE_LINE = re.compile(
    r"Capability (?P<capability>[\d.]+)\s+\(Intelligence (?P<intelligence>[\d.]+), "
    r"Calibration (?P<calibration>[\d.]+)\);\s+(?P<predicted>\d+) of (?P<items>\d+) items predicted"
)
JEVBENCH_PARTS = ("original", "easy", "hard")  # the public tasks, in the order JevBench lists them


def load_suite(path: str, overrides: Sequence[str] = ()) -> Dict[str, Any]:
    """A suite file, with key=value overrides, checked."""
    from omegaconf import OmegaConf

    suite = OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(list(overrides)))
    suite = OmegaConf.to_container(suite, resolve=True)
    for key in ("model_name_or_path", "output_dir"):
        if not suite.get(key):
            raise ValueError(f"{path}: set {key} (in the file, or {key}=... on the command line).")
    if not any(suite.get(section) for section in SECTIONS):
        raise ValueError(
            f"{path}: nothing to run: add a calibration, benchmarks, jevbench, opendecisions or decisionpivot section."
        )
    return suite


def resolve_data(entry: Dict[str, Any], dataset_dir: str = "data") -> str:
    """The data file of a section, given by its dataset (a name in dataset_info.json) or its data (a path)."""
    if ("dataset" in entry) == ("data" in entry):
        raise ValueError(f"Give either dataset (a name in {dataset_dir}/dataset_info.json) or data (a path): {entry}")
    if "data" in entry:
        return entry["data"]
    from ...data.parser import get_dataset_list

    [attr] = get_dataset_list([entry["dataset"]], dataset_dir)
    return os.path.join(dataset_dir, attr.dataset_name)


def _port_is_free(port: int) -> bool:
    """Whether nothing accepts connections on 127.0.0.1:port (a port a server just closed is free)."""
    with socket.socket() as probe:
        probe.settimeout(2)
        return probe.connect_ex(("127.0.0.1", port)) != 0


def _check_commit(benchmark: str, section: str, directory: str, commit: Optional[str]) -> None:
    """Checks that a benchmark's checkout is at the commit its section names, if it names one."""
    if not commit:
        return
    head = subprocess.run(
        ["git", "-C", directory, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != commit:
        raise ValueError(
            f"The {benchmark} checkout {directory} is at {head}, not at {section}.commit {commit}. Check out that "
            f"commit (git -C {directory} checkout {commit}), or change {section}.commit."
        )


def _check_jevbench(jevbench: Dict[str, Any], output_dir: str) -> None:
    """Checks the JevBench section's checkout, commit, output folder, and port before anything runs."""
    directory = jevbench.get("dir")
    if not directory or not os.path.isdir(os.path.join(directory, "datasets", "public")):
        raise ValueError(f"jevbench.dir must be a JevBench checkout (with datasets/public/), got {directory!r}.")
    _check_commit("JevBench", "jevbench", directory, jevbench.get("commit"))
    if os.path.abspath(output_dir).startswith(os.path.abspath(directory) + os.sep):
        raise ValueError("output_dir must be outside the JevBench checkout (JevBench refuses to write into it).")
    for reference in jevbench.get("compare") or []:
        if not os.path.isfile(str(reference.get("results"))):
            raise ValueError(f"jevbench.compare {reference.get('name')!r}: no results file at {reference.get('results')!r}.")
    port = int(jevbench.get("port", 8099))
    if not _port_is_free(port):
        raise ValueError(f"Something already listens on 127.0.0.1:{port}: stop it, or set jevbench.port.")


def run_jevbench(jevbench: Dict[str, Any], predictor: DecisionPredictor, output_dir: str) -> Dict[str, Any]:
    """
    JevBench's public tasks against the model. It starts a server on 127.0.0.1, runs JevBench's harness from
    its checkout (nothing installed), and stops the server, also if the harness fails.

    Returns:
        JevBench's summary, and the comparison with each reference run.
    """
    import uvicorn

    from .server import DecisionServer, create_app

    directory, port = jevbench["dir"], int(jevbench.get("port", 8099))
    folder = os.path.join(output_dir, "jevbench")
    os.makedirs(folder, exist_ok=True)
    tasks = os.path.join(folder, "tasks.jsonl")
    with open(tasks, "w", encoding="utf-8") as out:
        for part in JEVBENCH_PARTS:
            with open(os.path.join(directory, "datasets", "public", f"{part}.jsonl"), encoding="utf-8") as f:
                out.write(f.read())

    server = DecisionServer(predictor, max_len=jevbench.get("max_len"))
    config = uvicorn.Config(create_app(server), host="127.0.0.1", port=port, log_level="warning")
    http = uvicorn.Server(config)
    thread = threading.Thread(target=http.run, daemon=True)
    thread.start()
    env = {**os.environ, "PYTHONPATH": directory}
    results, ledger, summary = (
        os.path.join(folder, name) for name in ("results.jsonl", "ledger.jsonl", "summary.json")
    )
    try:
        for _ in range(600):
            if http.started or not thread.is_alive():
                break
            time.sleep(0.1)
        if not http.started:
            raise RuntimeError(f"The server did not start on 127.0.0.1:{port}.")
        for name in (results, ledger):  # JevBench refuses to append to an earlier run's files
            if os.path.exists(name):
                os.remove(name)
        shutil.rmtree(os.path.join(folder, "raw"), ignore_errors=True)
        subprocess.run(
            [sys.executable, "-m", "jevbench.cli", "run", "--tasks", tasks, "--adapter", "typesafe",
             "--endpoint", f"http://127.0.0.1:{port}", "--key-env", "", "--model", server.model_name,
             "--run-label", server.model_name, "--cost-basis", "no_billable_account_public_endpoint",
             "--reserve-usd", "0", "--results", results, "--raw-dir", os.path.join(folder, "raw"),
             "--ledger", ledger],
            env=env, check=True,
        )
    finally:
        http.should_exit = True
        thread.join(timeout=30)
    subprocess.run(
        [sys.executable, "-m", "jevbench.cli", "summarize", "--tasks", tasks, "--results", results,
         "--ledger", ledger, "--public-export", summary],
        env=env, check=True,
    )
    with open(summary, encoding="utf-8") as f:
        report: Dict[str, Any] = {"summary": json.load(f), "max_len": server.max_len, "comparisons": {}}

    ours = load_results(results)
    for reference in jevbench.get("compare") or []:
        result = compare(load_results(reference["results"], reference.get("run")), ours)
        with open(os.path.join(folder, f"compare_{reference['name']}.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        report["comparisons"][reference["name"]] = result
    return report


def _check_temperature(section: str, setting: Any) -> None:
    """Checks an external benchmark's temperature setting (see the module's docstring)."""
    if setting in ("saved", "raw"):
        return
    if isinstance(setting, (int, float)) and not isinstance(setting, bool) and setting > 0:
        return
    if (
        isinstance(setting, dict)
        and set(setting) == set(DECISION_KINDS)
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in setting.values())
    ):
        return
    raise ValueError(
        f"{section}.temperature must be saved, raw, a positive number, or a positive number for each of "
        f"{', '.join(DECISION_KINDS)}, got {setting!r}."
    )


def _check_external(section: str, external: Dict[str, Any], output_dir: str) -> None:
    """Checks an OpenDecisions or DecisionPivot section's checkout, commit, output folder, temperature, and tasks."""
    benchmark, directory = EXTERNAL_NAMES[section], external.get("dir")
    items = EXTERNAL_ITEMS[section]
    if not directory or not os.path.exists(os.path.join(directory, items)):
        raise ValueError(f"{section}.dir must be a checkout of {benchmark} (with {items}), got {directory!r}.")
    if not os.path.isfile(os.path.join(directory, "score.py")):
        raise ValueError(f"The {benchmark} checkout {directory} has no score.py to score the run with.")
    _check_commit(benchmark, section, directory, external.get("commit"))
    if os.path.abspath(output_dir).startswith(os.path.abspath(directory) + os.sep):
        raise ValueError(f"output_dir must be outside the {benchmark} checkout, so that nothing is written into it.")
    _check_temperature(section, external.get("temperature", "saved"))
    if section == "decisionpivot":
        decisionpivot.task_names(directory, external.get("tasks"))  # raises for a task the checkout does not have


@contextlib.contextmanager
def _prompt_limit(predictor: DecisionPredictor, max_len: Optional[int]):
    """Lets the predictor answer prompts of up to max_len tokens (None for no limit), then restores its own limit."""
    before = predictor.max_len, predictor.model.max_len
    predictor.max_len = predictor.model.max_len = max_len
    try:
        yield
    finally:
        predictor.max_len, predictor.model.max_len = before


def _temperature_name(benchmark: str, setting: Any, predictor: DecisionPredictor) -> str:
    """The temperature a run is scored at, as the summary names it, with a warning when saved falls back to 1."""
    if setting == "saved" and predictor.calibration is None:
        logger.warning_rank0(f"The model has no calibration, so {benchmark} is scored at temperature 1.")
        return "saved (none found, so 1)"
    return setting if isinstance(setting, str) else json.dumps(setting)


def _score(command: List[str], log_path: str, benchmark: str, cwd: Optional[str] = None) -> str:
    """Runs a benchmark's scorer, writes its output to log_path, and returns it, or raises if the scorer failed."""
    result = subprocess.run(command, capture_output=True, text=True, cwd=cwd)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError(
            f"{benchmark}'s score.py exited with code {result.returncode}. Its output is in {log_path}."
        )
    return result.stdout


def run_external(
    section: str, external: Dict[str, Any], predictor: DecisionPredictor, output_dir: str
) -> Dict[str, Any]:
    """
    OpenDecisions or DecisionPivot on the model, at the section's temperature and max_len, scored with the
    checkout's score.py in a separate process.

    Returns:
        The main score (see the module's docstring), the temperature and max_len it was answered at, and how many items
        were skipped as too long.
    """
    benchmark, directory = EXTERNAL_NAMES[section], external["dir"]
    folder = os.path.join(output_dir, section)
    setting = external.get("temperature", "saved")
    max_len = external["max_len"] if "max_len" in external else predictor.max_len
    with _prompt_limit(predictor, max_len):
        if section == "opendecisions":
            run = opendecisions.run(predictor, directory, folder, {RUN_NAME: setting})[RUN_NAME]
        else:
            run = decisionpivot.run(predictor, directory, folder, {RUN_NAME: setting}, external.get("tasks"))[RUN_NAME]
    with open(os.path.join(folder, LOG_PROBS_FILE), encoding="utf-8") as f:
        skipped = sum("error" in json.loads(line) for line in f if line.strip())
    report: Dict[str, Any] = {
        "temperature": _temperature_name(benchmark, setting, predictor), "max_len": max_len, "skipped": skipped,
    }
    log_path = os.path.join(folder, "score.txt")
    if section == "opendecisions":
        output = _score([sys.executable, "-I", os.path.join(directory, "score.py"), run], log_path, benchmark)
        match = OD_SCORE_LINE.search(output)
        if match is None:
            raise RuntimeError(f"OpenDecisions' score.py printed no capability line. Its output is in {log_path}.")
        report.update({k: float(v) for k, v in match.groupdict().items() if k not in ("predicted", "items")})
        report.update({k: int(match[k]) for k in ("predicted", "items")})
    else:
        scores = os.path.join(folder, "scores")
        command = [
            sys.executable, "-I", "score.py", f"{RUN_NAME}={os.path.abspath(run)}", "--out", os.path.abspath(scores)
        ]
        _score(command, log_path, benchmark, cwd=directory)
        with open(os.path.join(scores, "scores.json"), encoding="utf-8") as f:
            tasks = json.load(f)[RUN_NAME]
        core = [task for task in tasks if task.get("track") == "core"]
        report.update({
            "core_pair_accuracy": 100 * sum(task["pair_accuracy"] for task in core) / len(core) if core else None,
            "core_tasks": len(core),
            "tasks": len(tasks),
        })
    with open(os.path.join(folder, "score.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def _summary_table(results: Dict[str, Any]) -> str:
    """The results as a Markdown table."""
    lines = []
    calibration = results.get("calibration")
    if calibration:
        by_kind = ", ".join(f"{k} {v:.3f}" for k, v in calibration["temperature_by_kind"].items())
        lines += [
            f"Calibration ({calibration.get('method', 'strands_decider')}) on {calibration['num_rows']:,} rows: "
            f"overall temperature {calibration['temperature']:.3f}; "
            f"by kind {by_kind or 'none'}; ECE {calibration['before']['ece']:.3f} before, "
            f"{calibration['after']['ece']:.3f} after.",
            "",
        ]
        gate = calibration.get("gate")
        if gate:
            target = "" if gate["target"] is None else f" {gate['target']}"
            fitted = ", ".join(
                f"{kind} {'none' if gate['thresholds'][kind] is None else format(gate['thresholds'][kind], '.4f')} "
                f"({b['share']:.1%} taken)" for kind, b in gate["fitted"].items()
            )
            lines += [f"Gate ({gate['rule']}{target}), thresholds by kind: {fitted}.", ""]
    else:
        lines += [f"Calibration: {results['calibration_used']}.", ""]
    if results.get("benchmarks"):
        lines += [
            "| benchmark | rows | skipped | accuracy | ECE | NLL | by task |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, report in results["benchmarks"].items():
            o = report["overall"]
            tasks = ", ".join(f"{t} {b['accuracy']:.3f}" for t, b in report["by_task"].items())
            lines.append(
                f"| {name} | {o['n']:,} | {report['num_skipped']} | {o['accuracy']:.3f} | {o['ece']:.3f} | "
                f"{o['nll']:.3f} | {tasks} |"
            )
        lines.append("")
        paired = {name: report["pairs"] for name, report in results["benchmarks"].items() if report.get("pairs")}
        if paired:
            lines += [
                "| benchmark | pairs | pairs left out | same answer | both right | accuracy of first / second |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            for name, p in paired.items():
                if not p["pairs"]:
                    lines.append(f"| {name} | 0 | {p['num_pairs_skipped']} | - | - | - |")
                    continue
                lines.append(
                    f"| {name} | {p['pairs']:,} | {p['num_pairs_skipped']} | {p['same_answer']:.3f} | "
                    f"{p['both_right']:.3f} | {p['acc_first']:.3f} / {p['acc_second']:.3f} |"
                )
            lines.append("")
        gated = {name: report["gate"] for name, report in results["benchmarks"].items() if report.get("gate")}
        if gated:
            lines += ["| benchmark | taken by the gate | accuracy of the taken answers |", "| --- | --- | --- |"]
            for name, g in gated.items():
                accuracy = "-" if g["overall"]["accuracy"] is None else f"{g['overall']['accuracy']:.3f}"
                lines.append(f"| {name} | {g['overall']['taken']:,} of {g['overall']['rows']:,} "
                             f"({g['overall']['share']:.1%}) | {accuracy} |")
            lines.append("")
    jevbench = results.get("jevbench")
    if jevbench:
        s = jevbench["summary"]
        lines.append(
            f"JevBench (window {jevbench['max_len']}): {s.get('n_correct')} of {s.get('n_attempted')} tasks correct."
        )
        for name, c in jevbench["comparisons"].items():
            net = c["b_correct"] - c["a_correct"]
            lines.append(
                f"- against {name}: {c['a_correct']} for {name}, {c['b_correct']} here (net {net:+d}); "
                f"{len(c['a_only'])} tasks only {name} answers, {len(c['b_only'])} only this model; "
                f"McNemar p = {c['p']:.4f}"
            )
    od, dp = results.get("opendecisions"), results.get("decisionpivot")
    window = lambda report: "no limit" if report["max_len"] is None else report["max_len"]  # noqa: E731
    if od:
        lines.append(
            f"OpenDecisions (temperature {od['temperature']}, window {window(od)}): capability {od['capability']:.1f} "
            f"(intelligence {od['intelligence']:.1f}, calibration {od['calibration']:.1f}); {od['predicted']:,} of "
            f"{od['items']:,} items predicted."
        )
    if dp:
        main_score = "no core task" if dp["core_pair_accuracy"] is None else (
            f"mean core pair accuracy {dp['core_pair_accuracy']:.2f} over {dp['core_tasks']} core tasks"
        )
        lines.append(
            f"DecisionPivot (temperature {dp['temperature']}, window {window(dp)}): {main_score}, of "
            f"{dp['tasks']} tasks; {dp['skipped']:,} items skipped as too long."
        )
    return "\n".join(lines)


def run_suite(path: str, *overrides: str) -> Dict[str, Any]:
    """
    Runs an evaluation suite (see the module's docstring).

    Args:
        path: The suite file.
        overrides: key=value overrides of the file.

    Returns:
        Every result, which is the calibration, each benchmark's report, and JevBench's, OpenDecisions', and
        DecisionPivot's.
    """
    suite = load_suite(path, overrides)
    model, adapter, output_dir = suite["model_name_or_path"], suite.get("adapter_name_or_path"), suite["output_dir"]
    dataset_dir = suite.get("dataset_dir", "data")
    # Settings the suite leaves out come from the model's decision_prompt.json, else the defaults (see predictor.py)
    options = {key: suite.get(key, AUTO) for key in ("prompt_format", "force_bos", "max_len", "option_labels")}
    jevbench = suite.get("jevbench")
    # Every check before the first model is loaded
    calibration_data = resolve_data(suite["calibration"], dataset_dir) if suite.get("calibration") else None
    if calibration_data is not None and suite["calibration"].get("gate") is not None:
        check_gate_settings(suite["calibration"]["gate"])
    benchmarks = {b["name"]: (b, resolve_data(b, dataset_dir)) for b in suite.get("benchmarks") or []}
    if jevbench:
        _check_jevbench(jevbench, output_dir)
    external = {section: suite[section] for section in EXTERNAL if suite.get(section)}
    for section, settings in external.items():
        _check_external(section, settings, output_dir)
    model_settings = load_model_settings(suite.get("model_settings"))
    os.makedirs(output_dir, exist_ok=True)

    results: Dict[str, Any] = {}
    seed = suite.get("seed", 0)
    # The model is loaded once, for calibration, the benchmarks, JevBench, OpenDecisions, and DecisionPivot
    predictor = DecisionPredictor(model, adapter, calibration=None, cuda_graphs=suite.get("cuda_graphs", False),
                                  compile_hyper_connections=suite.get("compile_hyper_connections", False),
                                  model_settings=model_settings, **options)
    saved = calibration_path(model, adapter)
    if calibration_data is not None:
        section = suite["calibration"]
        results["calibration"] = calibrate(
            model, calibration_data, adapter, split=section.get("split", "calib"), limit=section.get("limit", 4000),
            seed=seed, ordinal_smoothing=suite.get("ordinal_smoothing", 0.1), method=section.get("method", "nll"),
            gate=section.get("gate"), predictor=predictor,
        )
        shutil.copy(saved, os.path.join(output_dir, "calibration.json"))
    # From here on, the model answers at its calibration, either the one just fitted or the one it had
    predictor.calibration = load_calibration(saved)
    results["calibration_used"] = saved if predictor.calibration is not None else "none (temperature 1)"
    results["benchmarks"] = {}
    for name, (section, data) in benchmarks.items():
        results["benchmarks"][name] = evaluate(
            model, data, adapter, split=section.get("split"), limit=section.get("limit"), seed=seed,
            out=os.path.join(output_dir, f"{name}.json"), predictor=predictor, pairs=section.get("pairs", False),
        )
    if jevbench:
        results["jevbench"] = run_jevbench(jevbench, predictor, output_dir)
    for section, settings in external.items():
        results[section] = run_external(section, settings, predictor, output_dir)

    table = _summary_table(results)
    with open(os.path.join(output_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# {os.path.basename(adapter or model)}\n\n{table}\n")
    print(f"\n{table}\n\nWritten to {output_dir}")
    return results
