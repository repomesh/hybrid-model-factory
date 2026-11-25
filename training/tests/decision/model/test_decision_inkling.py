"""
Tests for converting Inkling 2 Mini (model type inkling2_loop, transformers 5.24 and later) into a decision model with
hmf decision-init. The tests use a tiny random model and a tiny word-level tokenizer, and the model has a vision
tower, since the published checkpoint has one. The checkpoint loads only with its multimodal class (see
MULTIMODAL_CLASSES in priming/decision_init.py), and its text decoder runs its middle layers several times with shared
weights, with eager attention only. An untrained label head must answer as the source model does with its next-token
logits of the options' letters.
"""

import pytest
import torch
import transformers
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers hybrid and decision models
from hmf.data.decision_teachers import DecisionTeacherPrompt
from hmf.model.hybrid_zoo.models.decision.configuration_decision import DecisionConfig
from hmf.priming.decision_init import DecisionInitConfig, init_decision_model


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
LETTERS = [chr(ord("A") + i) for i in range(26)]

pytestmark = pytest.mark.skipif(
    not hasattr(transformers, "Inkling2LoopForConditionalGeneration"),
    reason=f"transformers {transformers.__version__} has no Inkling 2 Mini",
)


def _tiny_inkling():
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig

    text = dict(
        vocab_size=128, unpadded_vocab_size=120, hidden_size=64, num_hidden_layers=6, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=16,
        sliding_window_size=8, d_rel=4, rel_extent=16, moe_intermediate_size=32, n_routed_experts=4,
        num_experts_per_tok=2, n_layers_per_attn_res_block=2, loop_layer_index_start=2, loop_layer_index_end=4,
        loop_num_passes=2, loop_gate_rank=4, max_position_embeddings=256, eos_token_id=1,
    )
    vision = dict(
        num_hidden_layers=1, hidden_size=32, num_attention_heads=2, intermediate_size=64, text_hidden_size=64
    )
    config = Inkling2LoopConfig(text_config=text, vision_config=vision)
    return transformers.Inkling2LoopForConditionalGeneration(config)


def _tiny_tokenizer() -> PreTrainedTokenizerFast:
    words = ["[UNK]", "[PAD]", *[f"tok{i}" for i in range(30)], *LETTERS]
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")


@pytest.fixture(scope="module")
def source_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("inkling")
    torch.manual_seed(SEED)
    _tiny_inkling().save_pretrained(root / "source")
    _tiny_tokenizer().save_pretrained(root / "source")
    return root


@pytest.fixture(scope="module", params=["pointer", "label_trained"])
def converted(request, source_dir) -> dict:
    output_dir = str(source_dir / request.param)
    init_decision_model(
        DecisionInitConfig(
            base_model_name_or_path=str(source_dir / "source"), output_dir=output_dir, dtype=torch.float32,
            decision_head_type=request.param, decision_head_dim=16, seed=SEED,
        )
    )
    return {"head_type": request.param, "source_dir": str(source_dir / "source"), "output_dir": output_dir}


ROW = {"kind": "choice", "state": "tok1 tok2 tok3 tok4", "instructions": "tok5 tok6",
       "options": [["tok7", "tok8"], ["tok9", None], ["tok10", "tok11"]]}


def _inputs(encoded) -> dict:
    return {
        "input_ids": torch.tensor([encoded.input_ids], device=DEVICE),
        "attention_mask": torch.ones(1, len(encoded.input_ids), dtype=torch.long, device=DEVICE),
        "opt_idx": torch.tensor([encoded.opt_idx], device=DEVICE),
        "answer_idx": torch.tensor([encoded.answer_idx], device=DEVICE),
    }


def test_backbone_is_text_decoder_without_vision_tower(converted):
    config = DecisionConfig.from_pretrained(converted["output_dir"])
    assert config.text_config.model_type == "inkling2_loop_text"
    assert config.decision_head_type == converted["head_type"]
    assert getattr(config.text_config, "quantization_config", None) is None
    model = AutoModel.from_pretrained(converted["output_dir"], dtype=torch.float32)
    source = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(converted["source_dir"],
                                                                              dtype=torch.float32)
    source_weights = source.model.language_model.state_dict()
    weights = model.model.state_dict()
    assert set(weights) == set(source_weights)
    assert all(torch.equal(weights[key], source_weights[key]) for key in weights)
    assert not any("vision" in name for name, _ in model.named_parameters())


def test_decision_model_runs_forward_and_backward(converted):
    model = AutoModel.from_pretrained(converted["output_dir"], dtype=torch.float32).to(DEVICE).train()
    tokenizer = AutoTokenizer.from_pretrained(converted["output_dir"])
    labels = "letters" if converted["head_type"] != "pointer" else "numbers"
    encoded = DecisionTeacherPrompt("strands", option_labels=labels).encode(tokenizer, ROW)
    out = model(**_inputs(encoded))
    assert out.log_probs.shape == (1, 3) and torch.isfinite(out.log_probs).all()
    out.log_probs[0, 0].backward()
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in model.model.parameters())


def test_untrained_label_head_answers_as_source_model(converted):
    if converted["head_type"] == "pointer":
        pytest.skip("the pointer head starts at random")
    tokenizer = AutoTokenizer.from_pretrained(converted["output_dir"])
    prompt = DecisionTeacherPrompt("strands", option_labels="letters")
    encoded = prompt.encode(tokenizer, ROW)
    letter_ids = [tokenizer.convert_tokens_to_ids(letter) for letter in prompt.labels(tokenizer, 3)]

    source = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(converted["source_dir"],
                                                                              dtype=torch.float32).to(DEVICE).eval()
    model = AutoModel.from_pretrained(converted["output_dir"], dtype=torch.float32).to(DEVICE).eval()
    with torch.no_grad():
        logits = source(input_ids=torch.tensor([encoded.input_ids], device=DEVICE)).logits[0, encoded.answer_idx]
        expected = torch.softmax(logits[letter_ids].float(), dim=-1)
        got = model(**_inputs(encoded)).log_probs[0].exp()
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)


def test_lora_on_every_linear_layer_trains_attention(converted):
    import torch.nn.functional as F

    from hmf.hparams.parser import _parse_train_args
    from hmf.model import load_model, load_tokenizer

    model_args, _, _, finetuning_args, _ = _parse_train_args({
        "model_name_or_path": converted["output_dir"], "stage": "decision", "do_train": True,
        "finetuning_type": "lora", "lora_rank": 4, "lora_target": "all",
        "disable_gradient_checkpointing": True, "output_dir": "unused", "report_to": "none",
    })
    tokenizer = load_tokenizer(model_args)["tokenizer"]
    model = load_model(tokenizer, model_args, finetuning_args, is_trainable=True).to(DEVICE).train()
    lora = [name for name, param in model.named_parameters() if "lora_A" in name and param.requires_grad]
    # The attention's query, key-value, and output projections are each a module named linear
    assert any("self_attn.q_proj.linear" in name for name in lora) and any("o_proj.linear" in name for name in lora)
    labels = "letters" if converted["head_type"] != "pointer" else "numbers"
    encoded = DecisionTeacherPrompt("strands", option_labels=labels).encode(tokenizer, ROW)
    before = {name: param.detach().clone() for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(2):
        F.nll_loss(model(**_inputs(encoded)).log_probs, torch.tensor([0], device=DEVICE)).backward()
        optimizer.step()
        optimizer.zero_grad()
    assert any(not torch.equal(param, before[name]) for name, param in model.named_parameters() if "lora_B" in name)
