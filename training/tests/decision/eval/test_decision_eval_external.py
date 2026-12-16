"""
Tests for the OpenDecisions and DecisionPivot converters and prediction writers (hmf/eval/decision/external/), with
conftest.py's tiny model and hand-written items in each benchmark's format, on the CPU:

    - rows from items of each type and benchmark, with choice options in the item's order, noul criteria as the
      descriptions of false and true with yes at index 1, score levels named "0" upward, JSON states rendered as the
      server renders them, DecisionPivot's yes/no questions kept as choices of two options, and soft items without a
      label.
    - prediction files, with OpenDecisions' probabilities keyed by the item's labels and summing to 1, DecisionPivot's
      p lines, error lines for skipped rows, and _items.json, and one file per temperature setting, all written from
      the same saved log-probabilities.
    - server answers (DecisionServer.answer) and prediction files for the same items, which agree on the top option
      and on every probability, at temperature 1 and at the model's calibration.
"""

import json

import pytest

from hmf.eval.decision.external import decisionpivot, opendecisions
from hmf.eval.decision.external.common import LOG_PROBS_FILE, item_row, sha256
from hmf.eval.decision.metrics import apply_temperature
from hmf.eval.decision.predictor import DecisionPredictor
from hmf.eval.decision.server import DecisionRequest, DecisionServer, question_row


LONG_STATE = "state " * 300

OD_ITEMS = [
    {"id": "od-choice", "family": "routing", "tier": "easy", "state": "state state",
     "question": {"type": "choice", "instructions": "question ?",
                  "criteria": {"ignore": "low", "refund": None, "escalate": "high"}},
     "labels": ["ignore", "refund", "escalate"], "expected": "refund"},
    {"id": "od-noul", "family": "routing", "tier": "easy", "state": {"answer": "refund", "options": ["low", "high"]},
     "question": {"type": "noul", "instructions": "question ?", "criteria": {"true": "high", "false": "low"}},
     "labels": ["no", "yes"], "expected": "yes"},
    {"id": "od-score", "family": "rating", "tier": "hard", "state": "state answer",
     "question": {"type": "score", "instructions": "question ?", "criteria": ["low", "low", "high"]},
     "labels": ["0", "1", "2"], "expected": 2},
]

DP_ITEMS = {
    "policy": [
        {"id": "policy:1", "state": {"answer": "refund"},
         "questions": {"q": {"type": "choice", "instructions": "question ?",
                             "criteria": {"escalate": "high", "refund": "low", "ignore": "low"}}},
         "gold": "refund", "soft": None, "group": "g1"},
        {"id": "policy:2", "state": "state options",
         "questions": {"q": {"type": "choice", "instructions": "question ?",
                             "criteria": {"no": "low", "yes": "high"}}},
         "gold": "yes", "soft": None, "group": "g1"},
        {"id": "policy:3", "state": LONG_STATE,
         "questions": {"q": {"type": "choice", "instructions": "question ?",
                             "criteria": {"yes": "high", "no": "low"}}},
         "gold": "no", "soft": None, "group": None},
    ],
    "rerank": [
        {"id": "rerank:1", "state": "state answer",
         "questions": {"q": {"type": "score", "instructions": "question ?",
                             "criteria": ["low", "low", "high", "high"]}},
         "gold": 2, "soft": None, "group": "query1"},
    ],
    "boundary": [
        {"id": "boundary:1", "state": "state",
         "questions": {"q": {"type": "choice", "instructions": "question ?",
                             "criteria": {"yes": "high", "no": "low"}}},
         "gold": None, "soft": {"yes": 0.7, "no": 0.3}, "group": None},
    ],
}

# DecisionPivot's schema allows noul questions with the keys yes and no, though none of its tasks has one
DP_NOUL_ITEM = {"id": "claims:1", "state": "state",
                "questions": {"q": {"type": "noul", "instructions": "question ?",
                                    "criteria": {"yes": "high", "no": "low"}}},
                "gold": "yes", "soft": None, "group": None}

CALIBRATION = {"temperature": 1.5, "temperature_by_kind": {"choice": 0.7}, "method": "nll"}


def _write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item) + "\n" for item in items))


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.fixture
def snapshots(tmp_path):
    """Returns an OpenDecisions and a DecisionPivot snapshot of the hand-written items, and an output folder."""
    _write_jsonl(tmp_path / "od" / "opendecisions.jsonl", OD_ITEMS)
    for task, items in DP_ITEMS.items():
        _write_jsonl(tmp_path / "dp" / "tasks" / task / "items.jsonl", items)
    return {"od": str(tmp_path / "od"), "dp": tmp_path / "dp", "out": tmp_path / "out"}


def _predictor(trained, tmp_path, calibrated=False, max_len=200):
    calibration = None
    if calibrated:
        calibration = str(tmp_path / "calibration.json")
        with open(calibration, "w", encoding="utf-8") as f:
            json.dump(CALIBRATION, f)
    return DecisionPredictor(
        trained["model_dir"], trained["adapter_dir"], device="cpu", calibration=calibration, max_len=max_len
    )


def _dp_row(item, task):
    return item_row(item["id"], task, item["state"], item["questions"]["q"], item["gold"])


# Items become rows as the server builds them


def test_choice_options_keep_item_order_and_label_is_gold_index():
    od = opendecisions.item_to_row(OD_ITEMS[0])
    assert od["kind"] == "choice" and od["options"] == [["ignore", "low"], ["refund", None], ["escalate", "high"]]
    assert od["label"] == 1 and od["id"] == "od-choice" and od["task"] == "routing"

    dp = _dp_row(DP_ITEMS["policy"][0], "policy")
    assert [name for name, _ in dp["options"]] == ["escalate", "refund", "ignore"]
    assert dp["label"] == 1 and dp["id"] == "policy:1" and dp["task"] == "policy"


def test_noul_criteria_become_descriptions_and_yes_is_index_one():
    row = opendecisions.item_to_row(OD_ITEMS[1])
    assert row["kind"] == "noul" and dict(row["options"]) == {"true": "high", "false": "low"}
    assert row["label"] == 1

    # DecisionPivot's yes and no keys are renamed to true and false, since the server's noul schema accepts only those
    row = _dp_row(DP_NOUL_ITEM, "claims")
    assert row["kind"] == "noul" and dict(row["options"]) == {"true": "high", "false": "low"}
    assert row["label"] == 1


def test_score_levels_become_level_names():
    row = opendecisions.item_to_row(OD_ITEMS[2])
    assert row["kind"] == "score" and row["options"] == [["0", "low"], ["1", "low"], ["2", "high"]]
    assert row["label"] == 2

    row = _dp_row(DP_ITEMS["rerank"][0], "rerank")
    assert [name for name, _ in row["options"]] == ["0", "1", "2", "3"] and row["label"] == 2


def test_json_state_renders_as_in_server(trained, tmp_path):
    server = DecisionServer(_predictor(trained, tmp_path))
    item = OD_ITEMS[1]
    row = opendecisions.item_to_row(item)
    assert row["state"] == item["state"]

    request = DecisionRequest(state=item["state"], questions={"q": item["question"]})
    rendered, flat = server._render(question_row(request.state, request.questions["q"]))
    [encoded] = server._encode([rendered], [flat])
    assert json.dumps(item["state"], indent=2) in rendered.text
    assert server.prompt.encode(server.tokenizer, row).input_ids == encoded.input_ids


def test_decisionpivot_yes_no_question_stays_two_option_choice():
    row = _dp_row(DP_ITEMS["policy"][1], "policy")
    assert row["kind"] == "choice" and row["options"] == [["no", "low"], ["yes", "high"]] and row["label"] == 1

    row = _dp_row(DP_ITEMS["policy"][2], "policy")
    assert row["options"] == [["yes", "high"], ["no", "low"]] and row["label"] == 1


def test_soft_item_has_no_label():
    row = _dp_row(DP_ITEMS["boundary"][0], "boundary")
    assert row["kind"] == "choice" and "label" not in row


def test_items_whose_labels_or_gold_are_not_options_are_refused():
    with pytest.raises(ValueError, match="labels"):
        opendecisions.item_to_row({**OD_ITEMS[0], "labels": ["ignore", "refund", "wait"]})
    with pytest.raises(ValueError, match="gold answer"):
        _dp_row({**DP_ITEMS["policy"][0], "gold": "wait"}, "policy")


# Prediction files are written from the saved log-probabilities


def test_opendecisions_predictions_are_keyed_by_labels_and_sum_to_one(trained, tmp_path, snapshots):
    paths = opendecisions.run(_predictor(trained, tmp_path), snapshots["od"], str(snapshots["out"]), {"raw": "raw"})

    path = snapshots["out"] / "runs" / "raw" / "predictions.jsonl"
    lines = {line["id"]: line["probs"] for line in _read_jsonl(path)}
    assert paths == {"raw": str(path)}
    assert set(lines) == {item["id"] for item in OD_ITEMS}
    for item in OD_ITEMS:
        assert set(lines[item["id"]]) == set(item["labels"])
        assert sum(lines[item["id"]].values()) == pytest.approx(1, abs=1e-9)
    assert set(lines["od-noul"]) == {"yes", "no"}

    records = {r["id"]: r for r in _read_jsonl(snapshots["out"] / LOG_PROBS_FILE)}
    assert lines["od-noul"]["yes"] == pytest.approx(apply_temperature(records["od-noul"]["log_probs"], 1.0)[1])


def test_decisionpivot_runs_have_p_lines_error_lines_and_items_hashes(trained, tmp_path, snapshots):
    paths = decisionpivot.run(_predictor(trained, tmp_path), str(snapshots["dp"]), str(snapshots["out"]),
                              {"raw": "raw"})
    folder = snapshots["out"] / "runs" / "raw"
    assert paths == {"raw": str(folder)}

    policy = {line["id"]: line for line in _read_jsonl(folder / "policy.jsonl")}
    assert set(policy["policy:1"]) == {"id", "p"} and list(policy["policy:1"]["p"]) == ["escalate", "refund", "ignore"]
    assert list(policy["policy:2"]["p"]) == ["no", "yes"]
    assert sum(policy["policy:2"]["p"].values()) == pytest.approx(1, abs=1e-9)
    assert set(policy["policy:3"]) == {"id", "error"}
    assert policy["policy:3"]["error"].startswith("prompt of ")
    assert policy["policy:3"]["error"].endswith(" tokens exceeds the limit of 200 tokens")

    [rerank] = _read_jsonl(folder / "rerank.jsonl")
    assert list(rerank["p"]) == ["0", "1", "2", "3"]
    [boundary] = _read_jsonl(folder / "boundary.jsonl")
    assert list(boundary["p"]) == ["yes", "no"]

    hashes = {task: sha256(str(snapshots["dp"] / "tasks" / task / "items.jsonl")) for task in DP_ITEMS}
    assert json.loads((folder / "_items.json").read_text()) == hashes
    assert json.loads((snapshots["out"] / "_items.json").read_text()) == hashes


def test_decisionpivot_task_subset_reads_only_its_tasks(trained, tmp_path, snapshots):
    decisionpivot.run(_predictor(trained, tmp_path), str(snapshots["dp"]), str(snapshots["out"]), {"raw": "raw"},
                      tasks=["rerank"])

    folder = snapshots["out"] / "runs" / "raw"
    assert sorted(path.name for path in folder.iterdir()) == ["_items.json", "rerank.jsonl"]
    assert list(json.loads((folder / "_items.json").read_text())) == ["rerank"]
    with pytest.raises(ValueError, match="no items file"):
        decisionpivot.task_names(str(snapshots["dp"]), ["rerank", "missing"])


def test_each_temperature_setting_writes_own_file_from_same_log_probs(trained, tmp_path, snapshots):
    given = {"noul": 2.0, "choice": 0.5, "score": 3.0}
    temperatures = {"raw": "raw", "saved": "saved", "given": given}
    predictor = _predictor(trained, tmp_path, calibrated=True)
    od_out, dp_out = snapshots["out"] / "od", snapshots["out"] / "dp"
    opendecisions.run(predictor, snapshots["od"], str(od_out), temperatures)
    decisionpivot.run(predictor, str(snapshots["dp"]), str(dp_out), temperatures)
    # Another temperature is written from the saved log-probabilities alone, with no model
    temperatures["again"] = 0.8
    opendecisions.write_predictions(str(od_out), "again", 0.8)
    decisionpivot.write_predictions(str(dp_out), "again", 0.8)

    saved = {"noul": 1.5, "choice": 0.7, "score": 1.5}
    expected = {"raw": dict.fromkeys(saved, 1.0), "saved": saved, "given": given, "again": dict.fromkeys(saved, 0.8)}
    for out, files in ((od_out, ["predictions.jsonl"]), (dp_out, [f"{task}.jsonl" for task in DP_ITEMS])):
        records = {r["id"]: r for r in _read_jsonl(out / LOG_PROBS_FILE)}
        written = {}
        for name in temperatures:
            lines = [line for file in files for line in _read_jsonl(out / "runs" / name / file)]
            written[name] = {line["id"]: line.get("probs", line.get("p")) for line in lines if "error" not in line}
            for item_id, probs in written[name].items():
                record = records[item_id]
                want = apply_temperature(record["log_probs"], expected[name][record["kind"]])
                assert list(probs) == record["keys"] and list(probs.values()) == pytest.approx(want, abs=1e-12)
        assert len({json.dumps(probs, sort_keys=True) for probs in written.values()}) == len(temperatures)


def test_incomplete_or_unknown_temperature_settings_are_refused(trained, tmp_path, snapshots):
    opendecisions.save_log_probs(_predictor(trained, tmp_path), snapshots["od"], str(snapshots["out"]))
    with pytest.raises(ValueError, match="give none for the kind"):
        opendecisions.write_predictions(str(snapshots["out"]), "partial", {"choice": 0.5})
    with pytest.raises(ValueError, match="raw, saved"):
        opendecisions.write_predictions(str(snapshots["out"]), "unknown", "calibrated")


# Server answers agree with the prediction files


@pytest.mark.parametrize("raw", [True, False])
def test_server_and_prediction_files_agree(trained, tmp_path, snapshots, raw):
    predictor = _predictor(trained, tmp_path, calibrated=True)
    server = DecisionServer(predictor, raw=raw)
    name = "raw" if raw else "saved"
    opendecisions.run(predictor, snapshots["od"], str(snapshots["out"] / "od"), {name: name})
    decisionpivot.run(predictor, str(snapshots["dp"]), str(snapshots["out"] / "dp"), {name: name},
                      tasks=["policy", "rerank"])

    questions = {item["id"]: (item["state"], item["question"]) for item in OD_ITEMS}
    questions.update({item["id"]: (item["state"], item["questions"]["q"]) for task in ("policy", "rerank")
                      for item in DP_ITEMS[task]})
    lines = _read_jsonl(snapshots["out"] / "od" / "runs" / name / "predictions.jsonl")
    for task in ("policy", "rerank"):
        lines += _read_jsonl(snapshots["out"] / "dp" / "runs" / name / f"{task}.jsonl")
    answered = [line for line in lines if "error" not in line]
    # The predictor skips the long item rather than shorten it, so it has an error line
    assert len(answered) == len(questions) - 1

    for line in answered:
        probs = line.get("probs", line.get("p"))
        state, question = questions[line["id"]]
        answer = server.answer(DecisionRequest(state=state, questions={"q": question}))["answers"]["q"]
        if answer["type"] == "noul":
            assert answer["noul"] == pytest.approx(probs["yes"], abs=1e-4)
            assert (answer["noul"] >= 0.5) == (probs["yes"] >= probs["no"])
        else:
            assert list(answer["probabilities"]) == list(probs)
            assert list(answer["probabilities"].values()) == pytest.approx(list(probs.values()), abs=1e-4)
            top = max(answer["probabilities"], key=answer["probabilities"].get)
            assert top == max(probs, key=probs.get)
