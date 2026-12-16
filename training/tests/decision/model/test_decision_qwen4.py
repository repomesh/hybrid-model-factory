"""
Tests for converting Qwen4's mixture of experts (model type qwen4_moe, transformers 5.26 and later) into a decision
model with hmf decision-init, and for its bidirectional attention. The tests use a tiny random model and a tiny
word-level tokenizer that knows the words of the strands prompt format. The model has a vision encoder and a
multi-token prediction weight, since the published checkpoint has both, and loads only with its multimodal class
(see MULTIMODAL_CLASSES in priming/decision_init.py). Its text decoder has Qwen4's new parts: indexed attention,
which attends to the tokens a small indexer selects (with a budget smaller than the test prompt, so that the
selection is not the whole prompt), several residual streams mixed by hyper-connections, and a hashed n-gram
embedding added at one Gated DeltaNet layer. Its indexed attention layer is followed by a Gated DeltaNet layer, so
that the last token, which a label head reads, depends on how the earlier tokens attend.

In causal attention, the decision model answers as the source model does. In bidirectional attention
(decision_attention), the indexed attention layers select from the whole prompt (decision_indexed_attention "sparse")
or attend to all of it ("dense"), which are the same for prompts within the indexer's budget (see
models/decision/indexed_attention.py).
"""

import pytest
import torch
import transformers
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast

import hmf.model.hybrid_zoo.models.model_register  # noqa: F401  # Registers hybrid and decision models
from hmf.data.decision_prompt import StrandsPromptFormat
from hmf.data.decision_teachers import DecisionTeacherPrompt
from hmf.model.hybrid_zoo.models.decision.configuration_decision import DecisionConfig
from hmf.model.hybrid_zoo.models.decision.indexed_attention import (
    bidirectional_compression_indices,
    is_indexer,
    prompt_key_mask,
)
from hmf.priming.decision_init import DecisionInitConfig, init_decision_model


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
LETTERS = [chr(ord("A") + i) for i in range(26)]

pytestmark = pytest.mark.skipif(
    not hasattr(transformers, "Qwen4MoeForConditionalGeneration"),
    reason=f"transformers {transformers.__version__} has no Qwen4",
)

ROW = {"kind": "choice", "state": "tok1 tok2 tok3 tok4 tok5 tok6 tok7 tok8 tok9 tok10", "instructions": "tok5 tok6",
       "options": [["tok7", "tok8"], ["tok9", None], ["tok10", "tok11"]]}
SHORT_ROW = {**ROW, "state": "tok1 tok2 tok3"}


def _tiny_qwen4():
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    # Gated DeltaNet layers around one indexed attention layer, the n-gram embedding at the second layer
    # (one-indexed, as in the published checkpoint), and partial rotary embeddings in three sections
    text = dict(
        vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
        head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=8, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
        shared_expert_intermediate_size=16, hc_count=2, hc_lowrank=8, ple_layer_ids=[2], ple_embed_dim=32,
        heads_per_ngram=2, ngram_vocab_size_base=101, split_ngram_parts=1, indexer_n_heads=2,
        indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=2,
        layer_types=["linear_attention", "linear_attention", "indexed_attention", "linear_attention"],
        output_gate_type="sigmoid", eos_token_id=1, max_position_embeddings=256,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
    )
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    config = Qwen4MoeConfig(text_config=text, vision_config=vision)
    return transformers.Qwen4MoeForConditionalGeneration(config)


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


def _add_mtp_weight(source) -> None:
    """Adds a multi-token prediction weight to the saved checkpoint, as the published one has."""
    path = source / "model.safetensors"
    weights = load_file(path)
    weights["mtp.fc.weight"] = torch.randn(64, 128)
    save_file(weights, path, metadata={"format": "pt"})


@pytest.fixture(scope="module")
def source_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen4")
    torch.manual_seed(SEED)
    _tiny_qwen4().save_pretrained(root / "source")
    _add_mtp_weight(root / "source")
    _tiny_tokenizer().save_pretrained(root / "source")
    return root


def _convert(source_dir, name: str, head_type: str, **kwargs) -> str:
    output_dir = str(source_dir / name)
    init_decision_model(
        DecisionInitConfig(
            base_model_name_or_path=str(source_dir / "source"), output_dir=output_dir, dtype=torch.float32,
            decision_head_type=head_type, decision_head_dim=16, seed=SEED, **kwargs,
        )
    )
    return output_dir


@pytest.fixture(scope="module", params=["pointer", "label_trained"])
def converted(request, source_dir) -> dict:
    output_dir = _convert(source_dir, request.param, request.param)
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


def _load(converted, attention="causal", mode="sparse", budget=None):
    """The converted model, with its attention settings and optionally another indexer budget."""
    config = DecisionConfig.from_pretrained(converted["output_dir"])
    config.decision_attention = attention
    config.decision_indexed_attention = mode
    if budget is not None:
        config.text_config.indexer_budget = budget
    return AutoModel.from_pretrained(converted["output_dir"], config=config, dtype=torch.float32).to(DEVICE).eval()


def test_prompt_is_longer_than_the_indexer_budget_and_known_to_the_tokenizer(converted):
    tokenizer = AutoTokenizer.from_pretrained(converted["output_dir"])
    encoded = _encoded(converted)
    config = DecisionConfig.from_pretrained(converted["output_dir"]).text_config
    assert len(encoded.input_ids) > 2 * config.indexer_budget
    assert tokenizer.unk_token_id not in encoded.input_ids


def test_backbone_is_text_decoder_without_vision_encoder(converted):
    # The source checkpoint holds a multi-token prediction weight (source_dir), which the conversion leaves behind
    config = DecisionConfig.from_pretrained(converted["output_dir"])
    assert config.text_config.model_type == "qwen4_moe_text"
    assert config.decision_head_type == converted["head_type"]
    assert "indexed_attention" in config.text_config.layer_types and config.text_config.ple_layer_ids == [2]
    model = AutoModel.from_pretrained(converted["output_dir"], dtype=torch.float32)
    source = transformers.Qwen4MoeForConditionalGeneration.from_pretrained(converted["source_dir"],
                                                                          dtype=torch.float32)
    source_weights = source.model.language_model.state_dict()
    weights = model.model.state_dict()
    assert set(weights) == set(source_weights)
    assert all(torch.equal(weights[key], source_weights[key]) for key in weights)
    names = [name for name, _ in model.named_parameters()]
    assert not any("visual" in name or "vision" in name for name in names)
    assert any("ple_embedding.ngram_embedding" in name for name in names)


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

    source = transformers.Qwen4MoeForConditionalGeneration.from_pretrained(converted["source_dir"],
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


def test_lora_on_every_linear_layer_trains_attention_and_gated_deltanet(converted):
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
    assert any("self_attn.q_proj" in name for name in lora) and any("self_attn.o_proj" in name for name in lora)
    assert any("linear_attn.in_proj_qkv" in name for name in lora)
    # The indexer's projection gets no gradient through the top-k choice, so it has no adapter
    assert not any("index_qk_proj" in name for name in lora)
    encoded = _encoded(converted)
    before = {name: param.detach().clone() for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(2):
        F.nll_loss(model(**_inputs(encoded)).log_probs, torch.tensor([0], device=DEVICE)).backward()
        optimizer.step()
        optimizer.zero_grad()
    assert any(not torch.equal(param, before[name]) for name, param in model.named_parameters() if "lora_B" in name)


def test_sparse_and_dense_bidirectional_attention_agree_within_the_budget(converted):
    encoded = _encoded(converted)
    budget = 2 * len(encoded.input_ids)  # a multiple of the compression ratio, larger than the prompt
    with torch.no_grad():
        sparse = _load(converted, "bidirectional", "sparse", budget)(**_inputs(encoded)).log_probs
        dense = _load(converted, "bidirectional", "dense", budget)(**_inputs(encoded)).log_probs
        causal = _load(converted, "causal", budget=budget)(**_inputs(encoded)).log_probs
    torch.testing.assert_close(sparse, dense, rtol=0, atol=0)
    assert not torch.allclose(sparse, causal)


def test_sparse_bidirectional_attention_selects_within_a_smaller_budget(converted):
    encoded = _encoded(converted)
    with torch.no_grad():
        sparse = _load(converted, "bidirectional", "sparse")(**_inputs(encoded)).log_probs
        dense = _load(converted, "bidirectional", "dense")(**_inputs(encoded)).log_probs
    assert torch.isfinite(sparse).all() and not torch.allclose(sparse, dense)


def _changed_late_token(converted):
    """The prompt's token ids, the same ids with a late token changed, its position, and the attention mask."""
    ids = torch.tensor([_encoded(converted).input_ids], device=DEVICE)
    position = ids.shape[1] - 3
    changed = ids.clone()
    changed[0, position] = (changed[0, position] + 1) % 30 + 2
    return ids, changed, position, torch.ones_like(ids)


@pytest.mark.parametrize("mode", ["sparse", "dense"])
def test_a_late_token_reaches_earlier_positions_in_bidirectional_attention(converted, mode):
    # Sparse attention does not promise that a given early position selects the changed token's group, so the
    # test asks only that some earlier position sees the change
    ids, changed, position, mask = _changed_late_token(converted)
    model = _load(converted, "bidirectional", mode)
    with torch.no_grad():
        before = model._bidirectional_backbone(ids, mask, None).last_hidden_state[0, :position]
        after = model._bidirectional_backbone(changed, mask, None).last_hidden_state[0, :position]
    assert not torch.allclose(before, after)


def test_a_late_token_reaches_no_earlier_position_in_causal_attention(converted):
    ids, changed, position, mask = _changed_late_token(converted)
    model = _load(converted, "causal")
    with torch.no_grad():
        before = model.model(input_ids=ids, attention_mask=mask).last_hidden_state[0, :position]
        after = model.model(input_ids=changed, attention_mask=mask).last_hidden_state[0, :position]
    torch.testing.assert_close(after, before, rtol=0, atol=1e-6)


@pytest.mark.parametrize("mode", ["sparse", "dense"])
def test_padded_batch_answers_as_each_prompt_alone(converted, mode):
    model = _load(converted, "bidirectional", mode)
    rows = [_encoded(converted), _encoded(converted, SHORT_ROW)]
    length = max(len(e.input_ids) for e in rows)
    batch = {
        "input_ids": torch.tensor([e.input_ids + [1] * (length - len(e.input_ids)) for e in rows], device=DEVICE),
        "attention_mask": torch.tensor([[1] * len(e.input_ids) + [0] * (length - len(e.input_ids)) for e in rows],
                                       device=DEVICE),
        "opt_idx": torch.tensor([e.opt_idx for e in rows], device=DEVICE),
        "answer_idx": torch.tensor([e.answer_idx for e in rows], device=DEVICE),
    }
    with torch.no_grad():
        together = model(**batch).log_probs
        alone = torch.cat([model(**_inputs(e)).log_probs for e in rows])
    # Padding that leaked into the answers would move them by far more than this. TF32, which containers can force on
    # for float32 matrix multiplies (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE), moves them by up to 2e-4
    torch.testing.assert_close(together, alone, rtol=1e-3, atol=1e-3)


def test_gradient_checkpointing_recomputes_the_bidirectional_selection(converted):
    import torch.nn.functional as F

    encoded = _encoded(converted)
    grads, calls = [], []
    for checkpointing in (False, True):
        model = _load(converted, "bidirectional", "sparse").train()
        model.config.text_config.use_cache = False
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        indexers = [module for module in model.modules() if is_indexer(module)]
        count = [0]
        for indexer in indexers:
            indexer.register_forward_hook(lambda *_: count.__setitem__(0, count[0] + 1))
        torch.manual_seed(SEED)  # the same dropout in both runs (checkpointing replays the random state)
        F.nll_loss(model(**_inputs(encoded)).log_probs, torch.tensor([0], device=DEVICE)).backward()
        grads.append({name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None})
        calls.append(count[0] / len(indexers))
    # Checkpointing runs each indexer a second time in the backward pass
    assert calls == [1, 2]
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        torch.testing.assert_close(grads[1][name], grads[0][name], rtol=1e-4, atol=1e-6, msg=name)


def _attentions(model) -> list:
    """The indexed attention layers of a model: the modules with an indexer."""
    return [m for m in model.modules() if isinstance(getattr(m, "indexer", None), torch.nn.Module)
            and is_indexer(m.indexer)]


def _without_short_path(model):
    """The model with its attention layers' short-prompt path removed, so that every batch runs the indexers."""
    for attention in _attentions(model):
        del attention.forward
    return model


def _count_indexer_runs(model) -> list:
    """A counter of how often an indexer really scores, which its projection does and a skipped indexer does not."""
    count = [0]
    for attention in _attentions(model):
        attention.indexer.index_qk_proj.register_forward_hook(lambda *_: count.__setitem__(0, count[0] + 1))
    return count


def _padded_batch(rows) -> dict:
    length = max(len(e.input_ids) for e in rows)
    return {
        "input_ids": torch.tensor([e.input_ids + [1] * (length - len(e.input_ids)) for e in rows], device=DEVICE),
        "attention_mask": torch.tensor([[1] * len(e.input_ids) + [0] * (length - len(e.input_ids)) for e in rows],
                                       device=DEVICE),
        "opt_idx": torch.tensor([e.opt_idx for e in rows], device=DEVICE),
        "answer_idx": torch.tensor([e.answer_idx for e in rows], device=DEVICE),
    }


@pytest.mark.parametrize("attention, mode, installed", [("causal", "sparse", False), ("bidirectional", "sparse", True),
                                                        ("bidirectional", "dense", True)])
def test_only_bidirectional_attention_gets_the_short_prompt_path(converted, attention, mode, installed):
    model = _load(converted, attention, mode)
    attentions = _attentions(model)
    assert attentions and all(("forward" in vars(a)) == installed for a in attentions)


def test_a_causal_model_runs_its_indexers_on_short_prompts(converted):
    encoded = _encoded(converted)
    model = _load(converted, "causal", budget=2 * len(encoded.input_ids))
    runs = _count_indexer_runs(model)
    with torch.no_grad():
        model(**_inputs(encoded))
    assert runs[0] == len(_attentions(model))


@pytest.mark.parametrize("mode", ["sparse", "dense"])
@pytest.mark.parametrize("padded", [False, True])
def test_within_the_budget_the_short_path_answers_exactly_as_the_indexers_do(converted, mode, padded):
    rows = [_encoded(converted), _encoded(converted, SHORT_ROW)]
    batch = _padded_batch(rows) if padded else _inputs(rows[0])
    budget = 2 * len(rows[0].input_ids)  # a multiple of the compression ratio, larger than both prompts
    short = _load(converted, "bidirectional", mode, budget)
    full = _without_short_path(_load(converted, "bidirectional", mode, budget))
    short_runs, full_runs = _count_indexer_runs(short), _count_indexer_runs(full)
    with torch.no_grad():
        got, expected = short(**batch).log_probs, full(**batch).log_probs
    # The same mask and the same attention computation, so the answers are bitwise equal
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert short_runs[0] == 0 and full_runs[0] == len(_attentions(full))


def test_beyond_the_budget_the_indexers_run_and_the_answers_are_unchanged(converted):
    encoded = _encoded(converted)
    short, full = _load(converted, "bidirectional", "sparse"), _without_short_path(_load(converted, "bidirectional"))
    assert len(encoded.input_ids) > short.config.text_config.indexer_budget
    runs = _count_indexer_runs(short)
    with torch.no_grad():
        got, expected = short(**_inputs(encoded)).log_probs, full(**_inputs(encoded)).log_probs
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert runs[0] == len(_attentions(short))


@pytest.mark.parametrize("over", [0, 1])
def test_the_indexers_are_skipped_up_to_exactly_the_budget(converted, over):
    budget = 16
    model = _load(converted, "bidirectional", "sparse", budget)
    reference = _without_short_path(_load(converted, "bidirectional", "sparse", budget))
    runs = _count_indexer_runs(model)
    generator = torch.Generator().manual_seed(SEED)
    ids = torch.randint(2, 30, (2, budget + over), generator=generator).to(DEVICE)
    mask = torch.ones_like(ids)
    mask[1, -3:] = 0  # the second prompt is padded
    with torch.no_grad():
        got = model._bidirectional_backbone(ids, mask, None).last_hidden_state
        expected = reference._bidirectional_backbone(ids, mask, None).last_hidden_state
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert runs[0] == (0 if over == 0 else len(_attentions(model)))


def test_the_short_path_restores_the_backbone_after_each_call_even_when_it_fails(converted):
    import sys

    encoded = _encoded(converted)
    model = _load(converted, "bidirectional", "sparse", 2 * len(encoded.input_ids))
    attention = _attentions(model)[0]
    module = sys.modules[type(attention).__module__]
    builder, indexer_forward = module.build_attention_mask_from_topk, vars(attention.indexer)["forward"]
    with torch.no_grad():
        model(**_inputs(encoded))
    assert module.build_attention_mask_from_topk is builder and vars(attention.indexer)["forward"] is indexer_forward

    def fail(*_):
        raise RuntimeError("the attention failed")

    hook = attention.o_proj.register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match="the attention failed"), torch.no_grad():
        model(**_inputs(encoded))
    hook.remove()
    assert module.build_attention_mask_from_topk is builder and vars(attention.indexer)["forward"] is indexer_forward


def test_gradient_checkpointing_with_the_short_path_gives_the_indexers_gradients(converted):
    import torch.nn.functional as F

    encoded = _encoded(converted)
    budget = 2 * len(encoded.input_ids)
    grads = []
    for short, checkpointing in ((False, False), (True, False), (True, True)):
        model = _load(converted, "bidirectional", "sparse", budget).train()
        if not short:
            _without_short_path(model)
        model.config.text_config.use_cache = False
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        torch.manual_seed(SEED)  # the same dropout in every run (checkpointing replays the random state)
        F.nll_loss(model(**_inputs(encoded)).log_probs, torch.tensor([0], device=DEVICE)).backward()
        grads.append({name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None})
    for other in grads[1:]:
        assert other.keys() == grads[0].keys()
        for name in grads[0]:
            torch.testing.assert_close(other[name], grads[0][name], rtol=1e-4, atol=1e-6, msg=name)


def test_the_short_prompt_mask_shows_every_query_its_prompt_and_no_padding():
    # Cumulative counts of valid tokens for a prompt of 5 tokens and one of 3 tokens padded to 5
    counts = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 3, 3]])
    mask = prompt_key_mask(counts, batch=2, length=5)
    assert mask.shape == (2, 1, 5, 5) and mask.dtype == torch.bool and mask.is_contiguous()
    assert mask[0].all()
    # Every query of the padded prompt, its padding queries included, sees its 3 tokens and not the padding
    assert mask[1, 0, :, :3].all() and not mask[1, 0, :, 3:].any()
    # Counts shared by the batch, as a backbone gives them when nothing is padded
    assert prompt_key_mask(torch.arange(6), batch=3, length=5).all()


def test_the_short_prompt_mask_refuses_packed_sequences():
    with pytest.raises(ValueError, match="packed sequences"):
        prompt_key_mask(torch.tensor([[0, 1, 3, 4]]), batch=1, length=3)


def test_decision_init_saves_the_indexed_attention_mode(source_dir):
    output_dir = _convert(source_dir, "bidirectional_dense", "pointer", decision_attention="bidirectional",
                          decision_indexed_attention="dense")
    config = DecisionConfig.from_pretrained(output_dir)
    assert (config.decision_attention, config.decision_indexed_attention) == ("bidirectional", "dense")
    # Each indexer's forward is replaced on the instance (the class's own forward is already wrapped by a
    # decorator), and a causal model's indexers keep the class's forward
    for path, replaced in ((output_dir, True), (_convert(source_dir, "causal_pointer", "pointer"), False)):
        model = AutoModel.from_pretrained(path, dtype=torch.float32).to(DEVICE).eval()
        indexers = [module for module in model.modules() if is_indexer(module)]
        assert indexers and all(("forward" in vars(indexer)) == replaced for indexer in indexers)


def test_unsupported_indexed_attention_settings_are_refused(converted):
    config = DecisionConfig.from_pretrained(converted["output_dir"])
    with pytest.raises(ValueError, match="decision_indexed_attention"):
        DecisionConfig(text_config=config.text_config.to_dict(), decision_indexed_attention="block")
    with pytest.raises(ValueError, match="indexed attention"):
        _load(converted, "prefix_bidir")
    model = _load(converted, "bidirectional")
    model.model.config._attn_implementation = "flash_attention_2"
    ids = torch.tensor([_encoded(converted).input_ids], device=DEVICE)
    with pytest.raises(ValueError, match="SDPA or eager"):
        model._bidirectional_backbone(ids, torch.ones_like(ids), None)


def test_bidirectional_selection_covers_every_valid_token_within_the_budget():
    from transformers.masking_utils import build_selection_mask

    # Two right-padded prompts of 7 and 4 tokens, in the backbone's cumulative counts
    counts = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 4, 4, 4]])
    scores = torch.randn(2, 7, 4)
    for dense in (False, True):
        indices = bidirectional_compression_indices(scores, counts, budget=8, group_size=2, dense=dense)
        visible = build_selection_mask(indices, kv_length=7)
        assert visible[0].all() and visible[1, :, :4].all() and not visible[1, :, 4:].any()


def test_bidirectional_selection_of_a_prompts_last_token_is_the_causal_one():
    from transformers.models.qwen4_moe.modeling_qwen4_moe import select_compression_indices

    # With a budget of 2 groups out of 3 complete ones, the top-k choice matters. A prompt's last token sees every
    # group in causal attention too, so the two selections must be the same set
    counts = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 5, 5]])
    torch.manual_seed(SEED)
    scores = torch.randn(2, 7, 4)
    causal = select_compression_indices(scores, counts, budget=4, group_size=2)
    bidirectional = bidirectional_compression_indices(scores, counts, budget=4, group_size=2)
    for row, last in ((0, 6), (1, 4)):
        assert set(causal[row, last].tolist()) - {-1} == set(bidirectional[row, last].tolist()) - {-1}
    assert (bidirectional[0, 0] >= 0).sum() == (bidirectional[0, 6] >= 0).sum() == 5  # 2 groups + the tail


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU to move the model to")


def _load_with_cpu_tables(output_dir: str):
    """The converted model with decision_ngram_device "cpu", loaded in CPU memory."""
    config = DecisionConfig.from_pretrained(output_dir)
    config.decision_ngram_device = "cpu"
    return AutoModel.from_pretrained(output_dir, config=config, dtype=torch.float32)


def _tables(model) -> list:
    from hmf.model.hybrid_zoo.models.decision.cpu_tables import ngram_tables

    return [table for _, table in ngram_tables(model)]


@needs_cuda
def test_ngram_tables_stay_in_cpu_memory_when_the_model_moves(converted):
    model = _load_with_cpu_tables(converted["output_dir"]).to("cuda")
    assert _tables(model) and all(table.weight.device.type == "cpu" for table in _tables(model))
    assert all(not table.weight.requires_grad for table in _tables(model))
    others = [param for name, param in model.named_parameters() if "ngram_embedding" not in name]
    assert all(param.device.type == "cuda" for param in others)
    # A dtype change casts the tables in CPU memory, so that a forward pass still runs outside autocast
    model.to(torch.bfloat16).eval()
    assert all(table.weight.dtype == torch.bfloat16 and table.weight.device.type == "cpu" for table in _tables(model))
    with torch.no_grad():
        assert torch.isfinite(model(**_inputs(_encoded(converted))).log_probs).all()


@needs_cuda
def test_training_loads_ngram_tables_in_cpu_memory_despite_a_gpu_device_map(converted, tmp_path):
    from hmf.hparams.parser import _parse_train_args
    from hmf.model import load_model, load_tokenizer

    output_dir = tmp_path / "cpu_tables"
    _load_with_cpu_tables(converted["output_dir"]).save_pretrained(output_dir)
    AutoTokenizer.from_pretrained(converted["output_dir"]).save_pretrained(output_dir)
    model_args, _, _, finetuning_args, _ = _parse_train_args({
        "model_name_or_path": str(output_dir), "stage": "decision", "do_train": True, "finetuning_type": "lora",
        "lora_rank": 4, "lora_target": "all", "output_dir": "unused", "report_to": "none",
    })
    model_args.device_map = {"": torch.cuda.current_device()}  # as get_train_args sets it for training
    model = load_model(load_tokenizer(model_args)["tokenizer"], model_args, finetuning_args, is_trainable=True)
    assert _tables(model) and all(table.weight.device.type == "cpu" for table in _tables(model))


@needs_cuda
def test_trainer_keeps_ngram_tables_in_cpu_memory(converted, tmp_path):
    args = transformers.TrainingArguments(output_dir=str(tmp_path), report_to=[])
    trainer = transformers.Trainer(model=_load_with_cpu_tables(converted["output_dir"]), args=args)
    assert next(trainer.model.decision_head.parameters()).device.type == "cuda"
    assert all(table.weight.device.type == "cpu" for table in _tables(trainer.model))


@needs_cuda
def test_ngram_tables_move_with_the_model_without_the_setting(converted):
    model = AutoModel.from_pretrained(converted["output_dir"], dtype=torch.float32).to("cuda")
    assert _tables(model) and all(table.weight.device.type == "cuda" for table in _tables(model))


@needs_cuda
def test_ngram_tables_in_cpu_memory_give_the_same_answers(converted):
    encoded = _encoded(converted)
    on_gpu = AutoModel.from_pretrained(converted["output_dir"], dtype=torch.float32).to("cuda").eval()
    on_cpu = _load_with_cpu_tables(converted["output_dir"]).to("cuda").eval()
    with torch.no_grad():
        torch.testing.assert_close(on_cpu(**_inputs(encoded)).log_probs, on_gpu(**_inputs(encoded)).log_probs,
                                   rtol=0, atol=0)


def test_saved_model_keeps_its_ngram_tables_in_cpu_memory(converted, tmp_path):
    model = _load_with_cpu_tables(converted["output_dir"]).to(DEVICE).eval()
    encoded = _encoded(converted)
    model.save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert any("ngram_embedding" in key for key in saved)  # saved in Qwen4's split layout (split_ngram_parts)
    reloaded = AutoModel.from_pretrained(tmp_path / "saved", dtype=torch.float32).to(DEVICE).eval()
    assert reloaded.config.decision_ngram_device == "cpu"
    assert all(table.weight.device.type == "cpu" for table in _tables(reloaded))
    with torch.no_grad():
        torch.testing.assert_close(reloaded(**_inputs(encoded)).log_probs, model(**_inputs(encoded)).log_probs,
                                   rtol=0, atol=0)


def test_training_refuses_full_fine_tuning_of_ngram_tables_in_cpu_memory(converted):
    from types import SimpleNamespace

    from hmf.train.decision.workflow import _check_ngram_device

    model = _load_with_cpu_tables(converted["output_dir"])
    with pytest.raises(ValueError, match="finetuning_type: full"):
        _check_ngram_device(model, SimpleNamespace(finetuning_type="full"))
    _check_ngram_device(model, SimpleNamespace(finetuning_type="lora"))
    names = [name for name, _ in model.named_parameters() if "ngram_embedding" in name]
    assert names and set(names) <= set(model._ddp_params_and_buffers_to_ignore)


@pytest.mark.parametrize("variable", ["ACCELERATE_USE_DEEPSPEED", "ACCELERATE_USE_FSDP"])
def test_training_refuses_deepspeed_and_fsdp_from_an_accelerate_config(converted, monkeypatch, variable):
    from types import SimpleNamespace

    from hmf.train.decision.workflow import _check_ngram_device

    model = _load_with_cpu_tables(converted["output_dir"])
    lora = SimpleNamespace(finetuning_type="lora")
    monkeypatch.setenv(variable, "true")
    with pytest.raises(ValueError, match="does not support DeepSpeed or FSDP"):
        _check_ngram_device(model, lora)
    with pytest.raises(ValueError, match="does not support DeepSpeed or FSDP"):
        _check_ngram_device(model, lora, SimpleNamespace(deepspeed=None, fsdp=""))


def test_ngram_tables_in_cpu_memory_need_a_backbone_with_ngram_tables():
    text = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                    num_attention_heads=2, num_key_value_heads=1, head_dim=16).to_dict()
    with pytest.raises(ValueError, match="needs n-gram embedding tables"):
        AutoModel.from_config(DecisionConfig(text_config=text, decision_ngram_device="cpu"))


def _answers_with_indexer_scores_by_prompt(converted, spec):
    """The bidirectional sparse model's log-probabilities in float32, with or without indexer_scores_by_prompt."""
    config = DecisionConfig.from_pretrained(converted["output_dir"])
    config.decision_attention = "bidirectional"
    config.decision_indexed_attention = "sparse"
    if spec:
        config.text_config.indexer_scores_by_prompt = spec
    model = AutoModel.from_pretrained(converted["output_dir"], config=config, dtype=torch.float32).to(DEVICE).eval()
    with torch.no_grad():
        return model(**_inputs(_encoded(converted))).log_probs


@pytest.mark.parametrize("spec", [
    True,
    {"query_chunk": 3},
    {"one_gemm": True},
    {"one_gemm": True, "fused_sum": True},
    {"one_gemm": True, "fused_sum": True, "fused_positions": True},
    {"one_gemm": True, "fused_sum": True, "fused_positions": True, "filtered_topk": True},
    {"one_gemm": True, "fused_sum": True, "fused_gemm": True},
])
def test_indexer_scores_by_prompt_answers_bit_identically(converted, spec):
    # The test prompt is longer than twice the budget, and query_chunk 3 splits it into many blocks
    assert torch.equal(_answers_with_indexer_scores_by_prompt(converted, None),
                       _answers_with_indexer_scores_by_prompt(converted, spec))


def test_indexer_scores_by_prompt_refuses_unknown_settings(converted):
    with pytest.raises(ValueError, match="unknown settings"):
        _answers_with_indexer_scores_by_prompt(converted, {"chunk": 4})


def _answers_with_selected_attention(converted, kernel, dtype):
    """The bidirectional sparse model's log-probabilities, with or without selected_attention_kernel."""
    config = DecisionConfig.from_pretrained(converted["output_dir"])
    config.decision_attention = "bidirectional"
    config.decision_indexed_attention = "sparse"
    if kernel:
        config.text_config.selected_attention_kernel = kernel
    model = AutoModel.from_pretrained(converted["output_dir"], config=config, dtype=dtype).to(DEVICE).eval()
    layers = [m for m in model.modules() if hasattr(m, "selected_attention_min_length")]
    assert len(layers) == (sum(t == "indexed_attention" for t in config.text_config.layer_types) if kernel else 0)
    with torch.no_grad():
        return model(**_inputs(_encoded(converted))).log_probs.float()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the selected-attention kernel needs a CUDA GPU")
@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-5), (torch.bfloat16, 5e-2)])
def test_selected_attention_kernel_answers_as_the_masked_path(converted, dtype, tolerance):
    # The test prompt is longer than twice the indexer's budget, so every indexed layer runs beyond it
    plain = _answers_with_selected_attention(converted, None, dtype)
    kernel = _answers_with_selected_attention(converted, True, dtype)
    assert torch.isfinite(kernel).all()
    assert (plain - kernel).abs().max().item() <= tolerance
    assert torch.equal(plain.argmax(-1), kernel.argmax(-1))


def test_selected_attention_kernel_refuses_unknown_settings(converted):
    with pytest.raises(ValueError, match="unknown settings"):
        _answers_with_selected_attention(converted, {"min_len": 4}, torch.float32)


def _set_selected_attention(model, on):
    """Turns selected_attention_kernel on or off in a loaded model, through install_selected_attention's attribute."""
    for module in model.modules():
        budget = getattr(vars(module).get("forward"), "short_prompt_budget", None)
        if budget is not None:
            if on:
                module.selected_attention_min_length = budget + 1
            elif hasattr(module, "selected_attention_min_length"):
                del module.selected_attention_min_length


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the selected-attention kernel needs a CUDA GPU")
def test_lora_steps_get_the_same_losses_and_gradients_with_the_selected_attention_kernel(converted):
    # 20 LoRA steps from one seed, driven by the masked path's gradients. At each step, the same parameters give the
    # loss and gradients with and without the kernel, since two free runs would diverge from small differences,
    # whatever their cause.
    import peft
    import torch.nn.functional as F

    torch.manual_seed(0)
    model = _load(converted, "bidirectional", "sparse").train()
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv"]
    config = peft.LoraConfig(r=4, lora_alpha=8, target_modules=targets, init_lora_weights=False)
    model = peft.get_peft_model(model, config)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    encoded, label = _encoded(converted), torch.tensor([0], device=DEVICE)
    losses, loss_difference, gradient_difference, flips = [], 0.0, 0.0, 0
    selections = []
    for module in model.modules():
        if type(module).__name__.endswith("QSAIndexer"):
            module.register_forward_hook(lambda _, __, out: selections.append(out.clone()))
    for _ in range(20):
        results = {}
        for kernel in (True, False):  # the masked path last, so that its gradients drive the step
            _set_selected_attention(model, kernel)
            optimizer.zero_grad()
            torch.manual_seed(len(losses))  # the same dropout masks of the decision head in both passes
            loss = F.nll_loss(model(**_inputs(encoded)).log_probs, label)
            loss.backward()
            results[kernel] = (loss.item(), torch.cat([p.grad.flatten() for p in params]), selections[:])
            selections.clear()
        (loss_k, grad_k, selected_k), (loss_m, grad_m, selected_m) = results[True], results[False]
        losses.append(loss_m)
        if len(selected_k) == len(selected_m) and all(torch.equal(a, b) for a, b in zip(selected_k, selected_m)):
            loss_difference = max(loss_difference, abs(loss_k - loss_m))
            gradient_difference = max(gradient_difference, ((grad_k - grad_m).norm() / grad_m.norm()).item())
        else:  # a near tie in the indexer's top-k, which a difference in rounding can flip
            flips += 1
        optimizer.step()
    assert losses[-1] < losses[0]
    assert flips <= 5 and loss_difference <= 1e-4 and gradient_difference <= 5e-3


@needs_cuda
def test_graphs_beyond_the_budget_answer_as_the_pass_without_them(converted):
    # A prompt beyond the indexers' budget gets a graph with long_max_length, padded to its bucket, with its padding
    # mask made inside the graph, and answers as the runner's pass without a graph does, up to the padding's rounding
    from hmf.eval.decision.graphs import DecisionGraphRunner

    tokenizer = AutoTokenizer.from_pretrained(converted["output_dir"])
    model = _load(converted, attention="bidirectional", mode="sparse").to(torch.bfloat16)
    encoded = _encoded(converted)
    budget = DecisionConfig.from_pretrained(converted["output_dir"]).text_config.indexer_budget
    assert len(encoded.input_ids) > budget
    prompts = ([encoded.input_ids] * 2, [encoded.opt_idx] * 2, [encoded.answer_idx] * 2)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    plain = DecisionGraphRunner(model, pad)
    long = DecisionGraphRunner(model, pad, long_max_length=4096)
    with torch.no_grad():
        expected, graphed = plain(*prompts), long(*prompts)
        assert len(plain.graphs) == 0 and len(long.graphs) == 1
        for a, b in zip(graphed, expected):
            assert max(abs(x - y) for x, y in zip(a, b)) < 1e-2
        # A second call replays the graph, with the same answers exactly
        assert long(*prompts) == graphed


@needs_cuda
def test_pinned_ngram_rows_answer_bit_identically(converted):
    def answers(pinned):
        config = DecisionConfig.from_pretrained(converted["output_dir"])
        config.decision_ngram_device = "cpu"
        if pinned:
            config.text_config.ngram_rows_pinned = True
        model = AutoModel.from_pretrained(converted["output_dir"], config=config, dtype=torch.float32)
        model = model.to("cuda").to(torch.bfloat16).eval()
        tables = _tables(model)
        marked = [hasattr(vars(table).get("forward"), "pinned_rows") for table in tables]
        rows = tables[0](torch.tensor([[1, 2, 3]]))
        with torch.no_grad():
            return model(**_inputs(_encoded(converted))).log_probs, marked, rows.is_pinned()

    (plain, plain_marked, plain_pinned), (pinned, marked, is_pinned) = answers(False), answers(True)
    assert not any(plain_marked) and not plain_pinned
    assert marked and all(marked) and is_pinned
    assert torch.equal(plain, pinned)


# Each fused step's setting, and the function it marks with an attribute of that name: a module's forward, or the
# experts' _apply_gate
FUSED_STEPS = [
    ("fused_injection", "forward", "fused_injection"),
    ("fused_gated_norm", "forward", "fused_gated_norm"),
    ("gdn_contiguous_inputs", "forward", "gdn_contiguous_inputs"),
    ("router_topk", "forward", "router_topk"),
    ("experts_fused_weighted_sum", "forward", "fused_weighted_sum"),
    ("experts_fused_gate", "_apply_gate", "fused_gate"),
]


@needs_cuda
@pytest.mark.parametrize("setting,function,marker", FUSED_STEPS)
def test_fused_steps_answer_bit_identically(converted, setting, function, marker, monkeypatch):
    from hmf.model.hybrid_zoo.models.decision import fused_layers

    # The tiny model's layers are narrow, and its prompts are short, so the split runs in blocks of 16 columns, and
    # the router's kernel takes every call
    monkeypatch.setattr(fused_layers, "GDN_BLOCK_COLUMNS", 16)
    monkeypatch.setattr(fused_layers, "ROUTER_MIN_TOKENS", 0)
    splits = []
    split = fused_layers.split_contiguous
    monkeypatch.setattr(fused_layers, "split_contiguous", lambda *a: splits.append(1) or split(*a))

    def answers(on):
        config = DecisionConfig.from_pretrained(converted["output_dir"])
        config.decision_attention = "bidirectional"
        config.decision_indexed_attention = "sparse"
        if on:
            setattr(config.text_config, setting, True)
        model = AutoModel.from_pretrained(converted["output_dir"], config=config, dtype=torch.bfloat16)
        model = model.to(DEVICE).eval()
        fused = sum(1 for m in model.modules() if getattr(vars(m).get(function), marker, False))
        with torch.no_grad():
            return model(**_inputs(_encoded(converted))).log_probs, fused

    (plain, none), (fused, modules) = answers(False), answers(True)
    assert none == 0 and modules > 0
    assert torch.equal(plain, fused)
    assert setting != "gdn_contiguous_inputs" or splits  # the split ran, rather than fell back
