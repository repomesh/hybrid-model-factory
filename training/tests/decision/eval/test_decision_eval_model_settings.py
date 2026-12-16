"""
Tests for model settings (load_model_settings in hmf/eval/decision/predictor.py), which are set in a decision model's
backbone config when the model loads, with conftest.py's tiny model:

    - the settings from a mapping, YAML text, or a YAML file, and refusals of what is not a mapping of names;
    - the predictor builds its model from the changed config, without changing the saved checkpoint, and with an
      adapter too, and a setting that the model reads applies while it is built;
    - a suite's model_settings reach its model, and wrong settings fail before the model loads.
"""

import json
from pathlib import Path

import pytest
import yaml

from hmf.eval.decision.predictor import DecisionPredictor, load_model_settings
from hmf.eval.decision.suite import run_suite


# Settings that no model reads, so that they change no answer
SETTINGS = {"unread_flag": True, "unread_mapping": {"max_pairs": 8192}}


def _text_config(predictor: DecisionPredictor):
    return predictor.model.model.config.text_config


def test_settings_from_a_mapping_yaml_text_or_a_file(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(SETTINGS))
    assert load_model_settings(SETTINGS) == SETTINGS
    assert load_model_settings("{unread_flag: true, unread_mapping: {max_pairs: 8192}}") == SETTINGS
    assert load_model_settings(str(path)) == SETTINGS
    assert load_model_settings(None) == load_model_settings("") == {}


@pytest.mark.parametrize("settings", ["[1, 2]", "just text", {1: True}])
def test_settings_that_are_not_a_mapping_of_names_are_refused(settings):
    with pytest.raises(ValueError, match="must be a mapping from setting name to value"):
        load_model_settings(settings)


@pytest.mark.parametrize("with_adapter", [False, True])
def test_predictor_builds_its_model_from_the_changed_config(trained, with_adapter):
    adapter = trained["adapter_dir"] if with_adapter else None
    saved = json.loads((Path(trained["model_dir"]) / "config.json").read_text())
    predictor = DecisionPredictor(trained["model_dir"], adapter, calibration=None, model_settings=SETTINGS)
    text_config = _text_config(predictor)
    assert text_config.unread_flag is True and text_config.unread_mapping == {"max_pairs": 8192}
    # The settings change only the loaded model, so the saved config and a model loaded without them are as before
    assert json.loads((Path(trained["model_dir"]) / "config.json").read_text()) == saved
    plain = DecisionPredictor(trained["model_dir"], adapter, calibration=None)
    assert not hasattr(_text_config(plain), "unread_flag")
    rows = [trained["row"](i) for i in range(6)]
    assert predictor.log_probs(rows) == plain.log_probs(rows)


def test_setting_that_the_model_reads_applies_when_it_is_built(trained):
    # A real setting is read while the model is built, so a model without NF4 experts refuses this one
    with pytest.raises(ValueError, match="needs NF4 experts"):
        DecisionPredictor(trained["model_dir"], calibration=None, model_settings={"experts_nf4_fused": True})


def test_suite_passes_its_model_settings_to_its_model(tmp_path, trained, monkeypatch):
    seen = []
    original = DecisionPredictor.__init__

    def init(self, *args, **kwargs):
        seen.append(kwargs.get("model_settings"))
        original(self, *args, **kwargs)

    monkeypatch.setattr(DecisionPredictor, "__init__", init)
    path = tmp_path / "suite.yaml"
    suite = {"model_name_or_path": trained["model_dir"], "adapter_name_or_path": trained["adapter_dir"],
             "output_dir": str(tmp_path / "reports"), "model_settings": SETTINGS,
             "benchmarks": [{"name": "toy", "data": trained["data"], "split": "test", "limit": 0}]}
    path.write_text(yaml.safe_dump(suite))
    run_suite(str(path))
    assert seen == [SETTINGS]

    wrong = tmp_path / "wrong.yaml"
    wrong.write_text(yaml.safe_dump({**suite, "model_settings": [1, 2], "output_dir": str(tmp_path / "other")}))
    with pytest.raises(ValueError, match="must be a mapping"):
        run_suite(str(wrong))
    assert not (tmp_path / "other").exists() and len(seen) == 1  # refused before the model loaded
