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
from hmf.model.hybrid_zoo.models.decision.indexed_attention import bidirectional_compression_indices, is_indexer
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
    torch.testing.assert_close(together, alone, rtol=1e-5, atol=1e-5)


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
