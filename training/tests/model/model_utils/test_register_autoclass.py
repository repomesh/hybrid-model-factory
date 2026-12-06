"""
Tests for register_autoclass, which registers the classes that a checkpoint's auto_map lists, so that saving copies
the files of the checkpoint's own code. A class of transformers itself is not registered, since saving cannot copy
its files: a tokenizer that transformers loads with its own class must save as usual, even when the checkpoint's
auto_map names a tokenizer of the checkpoint's code, as Qwen4's does.
"""

from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from hmf.model.model_utils.misc import register_autoclass


class CheckpointTokenizer(PreTrainedTokenizerFast):
    """A tokenizer class defined outside transformers, as a checkpoint's own code would be."""


def _tokenizer(cls):
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = cls(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.init_kwargs["auto_map"] = {"AutoTokenizer": ["tokenization_checkpoint.CheckpointTokenizer", None]}
    return tokenizer


@pytest.fixture
def restore_auto_class():
    """Undoes the registration, which sets _auto_class on the class itself."""
    classes = (PreTrainedTokenizerFast, CheckpointTokenizer)
    saved = {cls: cls.__dict__["_auto_class"] for cls in classes if "_auto_class" in cls.__dict__}
    yield
    for cls in classes:
        if cls in saved:
            cls._auto_class = saved[cls]
        elif "_auto_class" in cls.__dict__:
            delattr(cls, "_auto_class")


def test_transformers_tokenizer_in_auto_map_is_not_registered_and_saves(tmp_path, restore_auto_class):
    tokenizer = _tokenizer(PreTrainedTokenizerFast)
    register_autoclass(PretrainedConfig(), SimpleNamespace(), tokenizer)
    assert tokenizer._auto_class is None
    tokenizer.save_pretrained(tmp_path)
    assert not any(path.suffix == ".py" for path in tmp_path.iterdir())


def test_checkpoint_tokenizer_in_auto_map_is_registered(restore_auto_class):
    tokenizer = _tokenizer(CheckpointTokenizer)
    register_autoclass(PretrainedConfig(), SimpleNamespace(), tokenizer)
    assert tokenizer._auto_class == "AutoTokenizer"
