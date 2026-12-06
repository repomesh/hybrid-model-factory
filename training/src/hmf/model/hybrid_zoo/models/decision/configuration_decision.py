"""Decision model configuration.

A decision model is a pretrained language model (the backbone) with its LM head removed and a
decision head added. Given a prompt that lists options, the head returns one logit per option. The
pointer head, the default, gives the scaled dot product of a query from the hidden state at the
answer position and a key from the hidden state at the last token of each option's line. The label
heads instead keep the LM head's rows of the options' labels (see decision_head_type). The backbone
can be any model loadable with `AutoModel`, either a stock Transformer or one of our Hybrid models.

Decision models are created from a causal LM with `hmf decision-init` (see
priming/decision_init.py).
"""

from typing import List, Optional, Sequence, Union

from transformers.configuration_utils import PreTrainedConfig
from transformers.models.auto import CONFIG_MAPPING, AutoConfig


# How the backbone can attend over the prompt (decision_attention)
DECISION_ATTENTION = ("causal", "bidirectional", "prefix_bidir")

# How indexed attention layers (Qwen4's) attend when decision_attention is bidirectional (decision_indexed_attention)
INDEXED_ATTENTION = ("sparse", "dense")

# Where the backbone's n-gram embedding tables (Qwen4's) are kept (decision_ngram_device)
NGRAM_DEVICES = (None, "cpu")

# The decision heads (decision_head_type). The label heads read the LM head's rows of the options' labels.
DECISION_HEAD_TYPES = ("pointer", "label", "label_trained", "label_pointer")
LABEL_HEAD_TYPES = ("label", "label_trained", "label_pointer")

# The precisions a label head can compute its logits in (decision_label_logits)
LABEL_LOGITS_DTYPES = ("float32", "bfloat16")


class DecisionConfig(PreTrainedConfig):
    """
    Configuration class for a DecisionModel. It holds the backbone's configuration and the
    decision head's hyperparameters.

    Args:
        text_config: The configuration of the backbone, as a config or a dict. A dict must contain
            model_type, which selects the config class. Defaults to None.
        decision_head_type: The decision head (see modeling_decision.py):
            - "pointer": the pointer head, which scores each option from its own hidden state.
            - "label": the LM head's rows of the options' labels (A, B, ...), frozen, applied to the
              hidden state at the answer marker, so the untrained model answers as its source causal LM
              would with the next token after the answer marker. Only the backbone (e.g., its LoRA
              adapter) trains.
            - "label_trained": the same rows, trained.
            - "label_pointer": the frozen rows plus a pointer head whose scores start at 0, so the
              untrained model is the label head's, and the pointer learns to correct it.
            Defaults to "pointer".
        decision_num_labels: The number of label rows of a label head, which is the number of its letter
            codes (see data/decision_prompt.py) and the most options it can read. Defaults to None, for the
            pointer head, and a label head given decision_label_codes defaults to the number of codes.
        decision_label_codes: The letter codes of a label head's rows, in row order, which the prompts then
            label the options with (see OptionLabels in data/decision_prompt.py), e.g., the 255 codes of a
            converted Strands Decider v2 model. Defaults to None, which labels the options with the
            tokenizer's letter codes (see letter_codes), as models saved without a list of codes do.
        decision_label_token_ids: The token id of each of decision_label_codes, in the same order, or None. When
            they are saved, prompts are only read with a tokenizer that encodes each code as exactly its saved
            token (see check_code_token_ids in data/decision_prompt.py). Defaults to None.
        decision_label_softcap: The cap of the label logits, cap * tanh(logit / cap), for a source model
            that caps its LM head's logits (Gemma's final_logit_softcapping), or None. Defaults to None.
        decision_label_logits: The precision of a label head's logits before the cap, "float32" or
            "bfloat16". With "bfloat16", the hidden state and the rows are rounded to bfloat16, their
            products are summed in float32, and the sum is rounded to bfloat16, as a bfloat16 matrix
            product computes the logits. Strands Decider v2 reads its answers this way, and in [16, 32),
            where a bfloat16 step is 0.125, the rounding can move a probability by about 0.5%. Defaults to
            "float32".
        decision_head_dim: Width of the pointer head's query and key projections. Defaults to 256.
        decision_head_norm: Whether to apply a LayerNorm, shared by the query and key inputs, before
            the projections. Defaults to True.
        decision_head_dropout: Dropout on the query and key inputs, after the LayerNorm. 0 disables
            it. Defaults to 0.05.
        decision_head_init: How the head was initialized by hmf decision-init. Recorded for
            provenance; loading a checkpoint always restores the saved weights. Defaults to "random".
        source_model_name_or_path: The causal LM the backbone was taken from. Recorded for
            provenance, e.g. to reattach the vision tower of a multimodal source model.
            Defaults to None.
        decision_attention: How the backbone attends over the prompt, which is "causal", as it was
            pretrained, "bidirectional", where every token attends to every token of the prompt
            (padding stays masked), or "prefix_bidir", Strands Decider v2's attention for prompts in
            two parts (see the strands_chat prompt format), where the state part attends to itself in
            both directions and never to the question part, and the question part attends to the state
            and to itself in both directions. In both bidirectional modes, on a backbone with recurrent
            layers such as Qwen3.5, only the attention layers change, and the recurrent layers stay
            causal. With prefix_bidir, sliding-window layers attend without their window, as full
            attention layers do, and the model takes each prompt's prefix_end, the length of its state
            part. Both bidirectional modes need a stock Hugging Face backbone and no sequence
            parallelism, and prefix_bidir also needs SDPA or eager attention. Defaults to "causal".
        decision_indexed_attention: How indexed attention layers (Qwen4's, layer type indexed_attention), in which
            each query attends to the tokens its indexer selects within a budget, attend when decision_attention is
            bidirectional: "sparse", where each query selects within the budget from the whole prompt rather than
            from the tokens before it, or "dense", where each query attends to the whole prompt. The two are the
            same for prompts no longer than the budget. Both need SDPA or eager attention, and indexed attention
            layers do not support prefix_bidir. Defaults to "sparse".
        decision_ngram_device: Where the backbone's n-gram embedding tables (Qwen4's ple_layer_ids) are kept: None,
            with the rest of the model, or "cpu", in CPU memory whatever device the model moves to, frozen, and left
            out of DistributedDataParallel's broadcasts (see cpu_tables.py). With "cpu", the tables cannot be trained,
            and DeepSpeed and FSDP are not supported. Defaults to None.
    """

    model_type = "hmf_decision"
    sub_configs = {"text_config": AutoConfig}

    def __init__(
        self,
        text_config: Optional[Union[PreTrainedConfig, dict]] = None,
        decision_head_type: str = "pointer",
        decision_num_labels: Optional[int] = None,
        decision_label_codes: Optional[Sequence[str]] = None,
        decision_label_token_ids: Optional[Sequence[int]] = None,
        decision_label_softcap: Optional[float] = None,
        decision_label_logits: str = "float32",
        decision_head_dim: int = 256,
        decision_head_norm: bool = True,
        decision_head_dropout: float = 0.05,
        decision_head_init: str = "random",
        source_model_name_or_path: Optional[str] = None,
        decision_attention: str = "causal",
        decision_indexed_attention: str = "sparse",
        decision_ngram_device: Optional[str] = None,
        **kwargs,
    ):
        if isinstance(text_config, dict):
            if "model_type" not in text_config:
                raise ValueError("`text_config` must contain `model_type`.")
            text_config = CONFIG_MAPPING[text_config["model_type"]](**text_config)
        self.text_config = text_config

        if decision_head_dim <= 0:
            raise ValueError(f"`decision_head_dim` must be positive, got {decision_head_dim}.")
        if not 0.0 <= decision_head_dropout < 1.0:
            raise ValueError(f"`decision_head_dropout` must be in [0, 1), got {decision_head_dropout}.")
        if decision_attention not in DECISION_ATTENTION:
            raise ValueError(f"`decision_attention` must be one of {DECISION_ATTENTION}, got {decision_attention!r}.")
        if decision_indexed_attention not in INDEXED_ATTENTION:
            raise ValueError(
                f"`decision_indexed_attention` must be one of {INDEXED_ATTENTION}, got {decision_indexed_attention!r}."
            )
        if decision_ngram_device not in NGRAM_DEVICES:
            raise ValueError(f"`decision_ngram_device` must be one of {NGRAM_DEVICES}, got {decision_ngram_device!r}.")
        if decision_head_type not in DECISION_HEAD_TYPES:
            raise ValueError(f"`decision_head_type` must be one of {DECISION_HEAD_TYPES}, got {decision_head_type!r}.")
        if decision_label_logits not in LABEL_LOGITS_DTYPES:
            raise ValueError(
                f"`decision_label_logits` must be one of {LABEL_LOGITS_DTYPES}, got {decision_label_logits!r}."
            )
        is_label_head = decision_head_type in LABEL_HEAD_TYPES
        if not is_label_head and (decision_label_codes is not None or decision_label_logits != "float32"):
            raise ValueError("`decision_label_codes` and `decision_label_logits` are for the label heads.")
        decision_label_codes = _check_label_codes(decision_label_codes)
        decision_label_token_ids = _check_label_token_ids(decision_label_token_ids, decision_label_codes)
        if decision_label_codes is not None:
            if decision_num_labels is None:
                decision_num_labels = len(decision_label_codes)
            elif decision_num_labels != len(decision_label_codes):
                raise ValueError(
                    f"`decision_num_labels` is {decision_num_labels}, but there are {len(decision_label_codes)} "
                    "`decision_label_codes`."
                )
        if is_label_head and (decision_num_labels is None or decision_num_labels < 2):
            raise ValueError(f"A {decision_head_type} head needs `decision_num_labels` of at least 2.")

        self.decision_head_type = decision_head_type
        self.decision_num_labels = decision_num_labels if is_label_head else None
        self.decision_label_codes = decision_label_codes
        self.decision_label_token_ids = decision_label_token_ids
        self.decision_label_softcap = decision_label_softcap
        self.decision_label_logits = decision_label_logits
        # The labels that a label head reads and that prompts must show (decision_option_labels), or None for the
        # pointer head
        self.decision_option_labels = "letters" if decision_head_type in LABEL_HEAD_TYPES else None

        self.decision_head_dim = decision_head_dim
        self.decision_head_norm = decision_head_norm
        self.decision_head_dropout = decision_head_dropout
        self.decision_head_init = decision_head_init
        self.source_model_name_or_path = source_model_name_or_path
        self.decision_attention = decision_attention
        self.decision_indexed_attention = decision_indexed_attention
        self.decision_ngram_device = decision_ngram_device

        # The decision model has no LM head, so there is nothing to tie
        kwargs["tie_word_embeddings"] = False
        super().__init__(**kwargs)


def _check_label_codes(codes: Optional[Sequence[str]]) -> Optional[List[str]]:
    """The label codes as a list, checked to be distinct, non-empty strings, or None if there are none."""
    if codes is None:
        return None
    codes = list(codes)
    if not all(isinstance(code, str) and code for code in codes):
        raise ValueError("`decision_label_codes` must be non-empty strings.")
    if len(set(codes)) != len(codes):
        raise ValueError("`decision_label_codes` must be distinct.")
    return codes


def _check_label_token_ids(token_ids: Optional[Sequence[int]], codes: Optional[List[str]]) -> Optional[List[int]]:
    """The token ids of the label codes as a list, checked to be distinct ints, one per code, or None."""
    if token_ids is None:
        return None
    if codes is None:
        raise ValueError("`decision_label_token_ids` need `decision_label_codes`.")
    token_ids = list(token_ids)
    if not all(isinstance(token_id, int) and not isinstance(token_id, bool) for token_id in token_ids):
        raise ValueError("`decision_label_token_ids` must be ints.")
    if len(token_ids) != len(codes):
        raise ValueError(
            f"There are {len(codes)} `decision_label_codes` but {len(token_ids)} `decision_label_token_ids`."
        )
    if len(set(token_ids)) != len(token_ids):
        raise ValueError("`decision_label_token_ids` must be distinct.")
    return token_ids
