"""
Tests for converting MiniCPM5's mixture of experts (model type minicpm5_moe, transformers 5.25 and later) into a
decision model with hmf decision-init. The tests use a tiny random model and a tiny word-level tokenizer that knows
the words of the strands prompt format. The model has MiniCPM5's parts: a dense MLP in its first layer and mixtures of
experts after it, each with a shared expert and a router that chooses experts by sigmoid scores plus a per-expert bias
(e_score_correction_bias, given random values here so that it changes the choice), and gated attention, whose query
and gate come from one projection (q_gate_proj).

In causal attention, the decision model answers as the source model does. In bidirectional attention
(decision_attention), every real token attends to every real token of its prompt, with SDPA and, on a GPU with flash
attention installed, with flash attention.
"""

import pytest
import torch
import transformers
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers hybrid and decision models
from hmf.data.decision_prompt import StrandsPromptFormat
from hmf.data.decision_teachers import DecisionTeacherPrompt
from hmf.model.hybrid_zoo.models.decision.configuration_decision import DecisionConfig
from hmf.priming.decision_init import DecisionInitConfig, init_decision_model


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
LETTERS = [chr(ord("A") + i) for i in range(26)]

pytestmark = pytest.mark.skipif(
    not hasattr(transformers, "MiniCPM5MoeForCausalLM"),
    reason=f"transformers {transformers.__version__} has no MiniCPM5 mixture of experts",
)

ROW = {"kind": "choice", "state": "tok1 tok2 tok3 tok4 tok5 tok6 tok7 tok8", "instructions": "tok5 tok6",
       "options": [["tok7", "tok8"], ["tok9", None], ["tok10", "tok11"]]}
SHORT_ROW = {**ROW, "state": "tok1 tok2 tok3"}


def _tiny_minicpm5_moe():
    from transformers.models.minicpm5_moe.configuration_minicpm5_moe import MiniCPM5MoeConfig

    # A dense first layer and two mixture-of-experts layers, as in the published checkpoint's 1 and 27
    config = MiniCPM5MoeConfig(
        vocab_size=128, hidden_size=64, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, moe_intermediate_size=16, n_routed_experts=8, num_experts_per_tok=4,
        n_shared_experts=1, max_position_embeddings=256, bos_token_id=None, eos_token_id=1, pad_token_id=1,
    )
    model = transformers.MiniCPM5MoeForCausalLM(config)
    generator = torch.Generator().manual_seed(SEED)
    for module in model.modules():
        if hasattr(module, "e_score_correction_bias"):
            bias = module.e_score_correction_bias
            bias.copy_(torch.randn(bias.shape, generator=generator))
    return model


def _template_words() -> list:
    """The words of the test rows' prompts in the strands format, with numbered and lettered options."""
    split = pre_tokenizers.Whitespace()
    words = []
    for labels in (None, LETTERS[:3]):
        for row in (ROW, SHORT_ROW):
            options = [tuple(option) for option in row["options"]]
            state, question, _ = StrandsPromptFormat.blocks(row["state"], row["instructions"], row["kind"], options,
                                                            labels=labels)
            text = state + question + StrandsPromptFormat.ANSWER_MARKER
            words += [piece for piece, _ in split.pre_tokenize_str(text)]
    return words


def _tiny_tokenizer() -> PreTrainedTokenizerFast:
    words = list(dict.fromkeys(["[UNK]", "[PAD]", *[f"tok{i}" for i in range(30)], *LETTERS, *_template_words()]))
    assert len(words) <= 128
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")


@pytest.fixture(scope="module")
def source_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("minicpm5_moe")
    torch.manual_seed(SEED)
    _tiny_minicpm5_moe().save_pretrained(root / "source")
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


def _encoded(converted, row=ROW):
    tokenizer = AutoTokenizer.from_pretrained(converted["output_dir"])
    labels = "letters" if converted["head_type"] != "pointer" else "numbers"
    return DecisionTeacherPrompt("strands", option_labels=labels).encode(tokenizer, row)


def _inputs(encoded) -> dict:
    return {
        "input_ids": torch.tensor([encoded.input_ids], device=DEVICE),
        "attention_mask": torch.ones(1, len(encoded.input_ids), dtype=torch.long, device=DEVICE),
        "opt_idx": torch.tensor([encoded.opt_idx], device=DEVICE),
        "answer_idx": torch.tensor([encoded.answer_idx], device=DEVICE),
    }


def _load(converted, attention="causal", attn_implementation="sdpa"):
    """The converted model, with its attention setting."""
    config = DecisionConfig.from_pretrained(converted["output_dir"])
    config.decision_attention = attention
    dtype = torch.bfloat16 if attn_implementation.startswith("flash") else torch.float32
    model = AutoModel.from_pretrained(converted["output_dir"], config=config, dtype=dtype,
                                      attn_implementation=attn_implementation)
    return model.to(DEVICE).eval()


def test_prompt_is_known_to_the_tokenizer(converted):
    tokenizer = AutoTokenizer.from_pretrained(converted["output_dir"])
    assert tokenizer.unk_token_id not in _encoded(converted).input_ids


def test_backbone_is_the_source_model_without_its_head(converted):
    config = DecisionConfig.from_pretrained(converted["output_dir"])
    assert config.text_config.model_type == "minicpm5_moe"
    assert config.decision_head_type == converted["head_type"]
    assert config.text_config.mlp_layer_types == ["dense", "sparse", "sparse"]
    model = AutoModel.from_pretrained(converted["output_dir"], dtype=torch.float32)
    source = transformers.MiniCPM5MoeForCausalLM.from_pretrained(converted["source_dir"], dtype=torch.float32)
    source_weights = source.model.state_dict()
    weights = model.model.state_dict()
    # The routers' biases are buffers, which the state dicts include
    assert any(key.endswith("e_score_correction_bias") for key in weights)
    assert set(weights) == set(source_weights)
    assert all(torch.equal(weights[key], source_weights[key]) for key in weights)


def test_decision_model_runs_forward_and_backward(converted):
    model = AutoModel.from_pretrained(converted["output_dir"], dtype=torch.float32).to(DEVICE).train()
    out = model(**_inputs(_encoded(converted)))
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

    source = transformers.MiniCPM5MoeForCausalLM.from_pretrained(converted["source_dir"],
                                                                 dtype=torch.float32).to(DEVICE).eval()
    model = AutoModel.from_pretrained(converted["output_dir"], dtype=torch.float32).to(DEVICE).eval()
    with torch.no_grad():
        logits = source(input_ids=torch.tensor([encoded.input_ids], device=DEVICE)).logits[0, encoded.answer_idx]
        expected = torch.softmax(logits[letter_ids].float(), dim=-1)
        got = model(**_inputs(encoded)).log_probs[0].exp()
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)


def test_saved_and_reloaded_model_answers_the_same(converted, tmp_path):
    model = AutoModel.from_pretrained(converted["output_dir"], dtype=torch.float32).to(DEVICE).eval()
    encoded = _encoded(converted)
    model.save_pretrained(tmp_path / "saved")
    reloaded = AutoModel.from_pretrained(tmp_path / "saved", dtype=torch.float32).to(DEVICE).eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(**_inputs(encoded)).log_probs, model(**_inputs(encoded)).log_probs,
                                   rtol=0, atol=0)


def test_lora_on_every_linear_layer_trains_attention_and_the_dense_and_shared_mlps(converted):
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
    for module in ("self_attn.q_gate_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                   "layers.0.mlp.gate_proj", "mlp.shared_experts.down_proj"):
        assert any(module in name for name in lora), module
    # The router is not a linear layer, and the routed experts are stacked tensors, so neither gets an adapter
    assert not any("mlp.gate." in name or "mlp.experts" in name for name in lora)
    encoded = _encoded(converted)
    before = {name: param.detach().clone() for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(2):
        F.nll_loss(model(**_inputs(encoded)).log_probs, torch.tensor([0], device=DEVICE)).backward()
        optimizer.step()
        optimizer.zero_grad()
    assert any(not torch.equal(param, before[name]) for name, param in model.named_parameters() if "lora_B" in name)


def _changed_late_token(converted):
    """The prompt's token ids, and the same ids with a token in the second half of the prompt changed."""
    ids = torch.tensor([_encoded(converted).input_ids], device=DEVICE)
    changed = ids.clone()
    position = ids.shape[1] * 3 // 4
    changed[0, position] = (changed[0, position] + 1) % 128
    return ids, changed, position


@pytest.mark.parametrize("attention", ["causal", "bidirectional"])
def test_earlier_tokens_see_later_ones_only_in_bidirectional_attention(converted, attention):
    model = _load(converted, attention)
    ids, changed, position = _changed_late_token(converted)
    mask = torch.ones_like(ids)

    def hidden(input_ids):
        if attention == "bidirectional":
            return model._bidirectional_backbone(input_ids, mask, None).last_hidden_state[0, :position]
        return model.model(input_ids=input_ids, attention_mask=mask).last_hidden_state[0, :position]

    with torch.no_grad():
        moved = (hidden(changed) - hidden(ids)).abs().amax()
    if attention == "bidirectional":
        assert moved > 1e-4
    else:
        assert moved < 1e-6


def _padded_batch(converted, rows) -> dict:
    length = max(len(e.input_ids) for e in rows)
    return {
        "input_ids": torch.tensor([e.input_ids + [1] * (length - len(e.input_ids)) for e in rows], device=DEVICE),
        "attention_mask": torch.tensor([[1] * len(e.input_ids) + [0] * (length - len(e.input_ids)) for e in rows],
                                       device=DEVICE),
        "opt_idx": torch.tensor([e.opt_idx for e in rows], device=DEVICE),
        "answer_idx": torch.tensor([e.answer_idx for e in rows], device=DEVICE),
    }


def test_padded_batch_answers_as_each_prompt_alone(converted):
    model = _load(converted, "bidirectional")
    rows = [_encoded(converted), _encoded(converted, SHORT_ROW)]
    with torch.no_grad():
        together = model(**_padded_batch(converted, rows)).log_probs
        alone = torch.cat([model(**_inputs(e)).log_probs for e in rows])
    # Padding that leaked into the answers would move them by far more than this. TF32, which containers can force on
    # for float32 matrix multiplies (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE), moves them a little
    torch.testing.assert_close(together, alone, rtol=1e-3, atol=1e-3)


def _flash_attention_available() -> bool:
    from transformers.utils import is_flash_attn_2_available

    return torch.cuda.is_available() and is_flash_attn_2_available()


@pytest.mark.skipif(not _flash_attention_available(), reason="needs a GPU and flash attention 2")
def test_bidirectional_flash_attention_answers_as_sdpa(converted):
    rows = [_encoded(converted), _encoded(converted, SHORT_ROW)]
    batch = _padded_batch(converted, rows)
    with torch.no_grad():
        flash = _load(converted, "bidirectional", "flash_attention_2")(**batch).log_probs.float()
        sdpa = _load(converted, "bidirectional").to(torch.bfloat16)(**batch).log_probs.float()
        causal = _load(converted, "causal", "flash_attention_2")(**batch).log_probs.float()
    torch.testing.assert_close(flash, sdpa, rtol=2e-2, atol=2e-2)
    assert not torch.allclose(flash, causal, atol=1e-3)


def test_gradient_checkpointing_gives_the_same_gradients(converted):
    import torch.nn.functional as F

    encoded = _encoded(converted)
    grads = []
    for checkpointing in (False, True):
        model = _load(converted, "bidirectional").train()
        model.config.text_config.use_cache = False
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        torch.manual_seed(SEED)  # the same dropout in both runs
        F.nll_loss(model(**_inputs(encoded)).log_probs, torch.tensor([0], device=DEVICE)).backward()
        grads.append({name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        torch.testing.assert_close(grads[1][name], grads[0][name], rtol=1e-4, atol=1e-6, msg=name)


def _moe_decision_model(**text_overrides):
    """A tiny MiniCPM5 decision model built directly, with random router biases, for the router tests."""
    from transformers.models.minicpm5_moe.configuration_minicpm5_moe import MiniCPM5MoeConfig

    from hmf.model.hybrid_zoo.models.decision.modeling_decision import DecisionModel

    text = dict(vocab_size=128, hidden_size=64, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, moe_intermediate_size=16, n_routed_experts=8,
                num_experts_per_tok=4, n_shared_experts=1, max_position_embeddings=256, bos_token_id=None,
                eos_token_id=1, pad_token_id=1)
    names = ("moe_topk_renormalize", "moe_topk_norm_k")
    ours = {key: text_overrides.pop(key) for key in names if key in text_overrides}
    text_config = MiniCPM5MoeConfig(**{**text, **text_overrides})
    for key, value in ours.items():  # HMF's settings, which the strict config class does not declare
        setattr(text_config, key, value)
    torch.manual_seed(SEED)
    model = DecisionModel(DecisionConfig(text_config=text_config, decision_head_dim=16)).eval()
    generator = torch.Generator().manual_seed(SEED)
    for router in _routers(model):
        router.e_score_correction_bias.copy_(torch.randn(router.e_score_correction_bias.shape, generator=generator))
    return model


def _routers(model) -> list:
    return [m for m in model.model.modules() if type(m).__name__.endswith("TopkRouter")]


def _router_batch() -> dict:
    generator = torch.Generator().manual_seed(SEED)
    return {
        "input_ids": torch.randint(2, 30, (2, 12), generator=generator),
        "attention_mask": torch.ones(2, 12, dtype=torch.long),
        "opt_idx": torch.tensor([[4, 6, 8], [4, 6, 8]]),
        "answer_idx": torch.tensor([11, 11]),
    }


def _hidden(model) -> torch.Tensor:
    return torch.randn(5, model.config.text_config.hidden_size, generator=torch.Generator().manual_seed(SEED))


@pytest.mark.parametrize("groups", [{}, {"n_group": 2, "topk_group": 1}])
def test_keeping_topk_weights_at_the_trained_k_changes_nothing(groups):
    plain = _moe_decision_model(**groups)
    kept = _moe_decision_model(moe_topk_renormalize=False, moe_topk_norm_k=4, **groups)
    kept.load_state_dict(plain.state_dict())
    # All three outputs match transformers' router: the logits, the weights and the indices
    hidden = _hidden(plain)
    for expected, got in zip(_routers(plain), _routers(kept)):
        assert all(torch.equal(g, e) for g, e in zip(got(hidden), expected(hidden)))
    with torch.no_grad():
        torch.testing.assert_close(kept(**_router_batch()).log_probs, plain(**_router_batch()).log_probs,
                                   rtol=0, atol=0)


def test_fewer_active_experts_keep_their_weights_at_the_trained_k():
    model = _moe_decision_model(num_experts_per_tok=2, moe_topk_renormalize=False, moe_topk_norm_k=4)
    router = _routers(model)[0]
    hidden = _hidden(model)
    logits, weights, indices = router(hidden)
    scores = (hidden @ router.weight.T).sigmoid()
    # The experts are chosen by score plus bias, and weighted by score alone, among the top four
    top4 = torch.topk(scores + router.e_score_correction_bias, 4, dim=-1)[1]
    assert torch.equal(indices, top4[:, :2])
    expected = scores.gather(1, top4[:, :2]) / scores.gather(1, top4).sum(dim=-1, keepdim=True)
    torch.testing.assert_close(weights, expected * router.routed_scaling_factor)
    # So the two kept experts weigh less than the scale, which a renormalized pair would reach
    assert (weights.sum(dim=-1) < router.routed_scaling_factor).all() and weights.dtype == torch.float32
    torch.testing.assert_close(logits, hidden @ router.weight.T)


def test_transformers_renormalizes_fewer_active_experts_by_default():
    model = _moe_decision_model(num_experts_per_tok=2)
    _, weights, _ = _routers(model)[0](_hidden(model))
    router = _routers(model)[0]
    torch.testing.assert_close(weights.sum(dim=-1), torch.full((5,), router.routed_scaling_factor))


def test_a_sigmoid_router_needs_the_trained_number_of_experts():
    with pytest.raises(ValueError, match="needs moe_topk_norm_k"):
        _moe_decision_model(num_experts_per_tok=2, moe_topk_renormalize=False)


def test_keeping_topk_weights_survives_saving_and_loading(tmp_path):
    model = _moe_decision_model(num_experts_per_tok=2, moe_topk_renormalize=False, moe_topk_norm_k=4)
    model.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path).eval()
    assert len(_routers(loaded)) == 2 and all(router.norm_k == 4 for router in _routers(loaded))
    with torch.no_grad():
        torch.testing.assert_close(loaded(**_router_batch()).log_probs, model(**_router_batch()).log_probs)
