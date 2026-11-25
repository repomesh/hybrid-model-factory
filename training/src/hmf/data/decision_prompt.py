"""
Prompt formats for decision models, and the step that turns a rendered prompt into model inputs.

A decision row is a state, a question (instructions), a list of options, and the question's kind:

    - noul: a yes/no question. The options are named "false" and "true", in that order.
    - choice: pick one of N named options.
    - score: rate against an ordered rubric. Options are the rubric levels, lowest first.

A prompt format renders a row into text, and records where each option's line and the answer
marker are. Formats are registered in DECISION_PROMPT_FORMATS and selected with
decision_prompt_format, and data/README.md ("Decision Prompt Formats") compares their layouts.
The decision model reads the hidden state at the last token of each option's line and at the
answer marker (see model/hybrid_zoo/models/decision/), so encode_decision_prompt maps those
character spans to token positions.

Each option's line starts with a label, which is its number (1, 2, ...) by default. With
decision_option_labels: letters, the labels are letter codes instead, A to Z and then the two-letter
codes that the tokenizer reads as one token (see letter_codes). Every letter code is one token when
encoded on its own, so a causal LM can answer any question with the next token after the answer
marker, which the label heads of decision models read (see model/hybrid_zoo/models/decision/). That
token is exactly the model's own for tokenizers that add no space marker before a word, such as
Qwen's, while a tokenizer that encodes "A" alone as "▁A" may predict another token after the marker.
Numbers from 10 on are two tokens for most tokenizers. A decision model can also save its own list of codes
(decision_label_codes), e.g., the 255 codes of a converted Strands Decider v2 model, and its prompts then use
that list instead of the tokenizer's (see OptionLabels).

Strands Decider v2's prompt, strands_chat (StrandsChatPromptFormat), is for Gemma 4 decision models. It renders a
row as segments of text and control tokens, in a state part and a question part, which encode_segmented_prompt
tokenizes apart, as Strands Decider does, and it reads its answer at the prompt's last token. encode_prompt encodes
the prompts of every format.

Training and inference must use the same format, so both go through this module.
"""

import json
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Type, Union


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer


DECISION_KINDS = ("noul", "choice", "score")

# A noul question always renders both options, in this order, so canonical index 0 is "false"
NOUL_OPTION_NAMES = ("false", "true")

# How each option's line is labeled (decision_option_labels)
OPTION_LABELS = ("numbers", "letters")

# The ids in Gemma 4's tokenizer of the control tokens that its prompts use (see check_gemma4_control_tokens)
GEMMA4_CONTROL_TOKEN_IDS = {
    "<bos>": 2,
    "<|turn>": 105,
    "<turn|>": 106,
    "<|image>": 255999,
    "<|image|>": 258880,
    "<image|>": 258882,
}


@dataclass(frozen=True)
class RenderedPrompt:
    """
    A decision row rendered to text.

    Args:
        text: The prompt.
        option_spans: The (start, end) character span of each option's line in text, in rendered
            order.
        answer_span: The (start, end) character span of the answer marker in text.
    """

    text: str
    option_spans: Tuple[Tuple[int, int], ...]
    answer_span: Tuple[int, int]


@dataclass(frozen=True)
class EncodedPrompt:
    """
    A rendered prompt tokenized, with the token positions the decision model reads.

    Args:
        input_ids: Token ids of the prompt.
        opt_idx: Position of the last token of each option's line, in rendered order.
        answer_idx: Position of the last token of the answer marker, or of the prompt's last token for a
            segmented prompt.
        prefix_end: The number of tokens of a segmented prompt's state part, which the question part follows, or
            None for the other formats. Defaults to None.
    """

    input_ids: List[int]
    opt_idx: List[int]
    answer_idx: int
    prefix_end: Optional[int] = None


class Control(str):
    """A control token of a segmented prompt, which encode_segmented_prompt puts in by its id, unlike text."""


BOS, TURN_OPEN, TURN_CLOSE = Control("<bos>"), Control("<|turn>"), Control("<turn|>")


@dataclass(frozen=True)
class SegmentedPrompt:
    """
    A decision row rendered as segments, each a Control or text, in two parts that are tokenized apart: the state
    part, which every question about the same state shares, and the question part.

    Args:
        state_segments: The segments of the state part.
        question_segments: The segments of the question part.
        option_spans: The (start, end) character span of each option's line, without its newline, in
            question_text, in rendered order.
    """

    state_segments: Tuple[str, ...]
    question_segments: Tuple[str, ...]
    option_spans: Tuple[Tuple[int, int], ...]

    @property
    def state_text(self) -> str:
        """The state part as text, with each control token written as its string."""
        return "".join(self.state_segments)

    @property
    def question_text(self) -> str:
        """The question part as text, with each control token written as its string."""
        return "".join(self.question_segments)

    @property
    def text(self) -> str:
        """The whole prompt as text."""
        return self.state_text + self.question_text


def single_token_id(tokenizer: "PreTrainedTokenizer", text: str) -> Optional[int]:
    """The token of text, or None if text is not a single known token that decodes back to itself."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1 or ids[0] == tokenizer.unk_token_id or tokenizer.decode(ids) != text:
        return None
    return ids[0]


def letter_codes(tokenizer: "PreTrainedTokenizer") -> List[str]:
    """
    The letter codes of a tokenizer, which are A to Z, followed by the two-letter codes AA, AB, ..., ZZ that it
    reads as one token, in that order. Qwen3.5's tokenizer has 588 of them (all 26 letters and 562 of the 676
    two-letter codes).
    """
    letters = [chr(ord("A") + i) for i in range(26)]
    codes = [a for a in letters if single_token_id(tokenizer, a) is not None]
    if len(codes) < len(letters):
        raise ValueError("Letter labels need a tokenizer that reads each of the letters A to Z as one token.")
    return codes + [a + b for a in letters for b in letters if single_token_id(tokenizer, a + b) is not None]


def check_code_token_ids(tokenizer: "PreTrainedTokenizer", codes: Sequence[str], token_ids: Sequence[int]) -> None:
    """
    Checks that a tokenizer encodes each of a model's label codes, on its own, as exactly the single token whose id
    the model saved (decision_label_token_ids). A label head's rows belong to those tokens, so a tokenizer that
    gives other ids is not the one the model was made with, and its prompts would give wrong answers with no error.

    Args:
        tokenizer: The tokenizer the prompts are read with.
        codes: The label codes, in row order (decision_label_codes).
        token_ids: The token id of each code (decision_label_token_ids).
    """
    if len(codes) != len(token_ids):
        raise ValueError(f"Got {len(codes)} label codes but {len(token_ids)} token ids.")
    encoded = tokenizer(list(codes), add_special_tokens=False, split_special_tokens=True)["input_ids"]
    bad = {code: list(ids) for code, ids, token_id in zip(codes, encoded, token_ids) if list(ids) != [token_id]}
    if bad:
        raise ValueError(
            f"The tokenizer encodes the label codes as {dict(list(bad.items())[:5])}, not as the single tokens whose "
            "ids the model saved (decision_label_token_ids), so it is not the tokenizer the model was made with."
        )


def check_gemma4_control_tokens(
    tokenizer: "PreTrainedTokenizer", control_token_ids: Optional[Dict[str, int]] = None
) -> None:
    """
    Checks that a tokenizer gives the control-token ids that Gemma 4's prompts depend on, as Strands Decider checks
    its tokenizer at load. The sizes of Gemma 4 ship slightly different tokenizers, and a wrong one would feed the
    model wrong ids and give wrong answers with no error. The check is that the control tokens have their ids and
    that every added token is a special one (request text could match a plain added token even with the special
    tokens split).

    Args:
        tokenizer: The tokenizer.
        control_token_ids: The id of each control token. Defaults to GEMMA4_CONTROL_TOKEN_IDS.
    """
    control_token_ids = GEMMA4_CONTROL_TOKEN_IDS if control_token_ids is None else control_token_ids
    wrong = {
        token: tokenizer.convert_tokens_to_ids(token)
        for token, token_id in control_token_ids.items()
        if tokenizer.convert_tokens_to_ids(token) != token_id
    }
    if wrong:
        raise ValueError(f"The tokenizer's control tokens are not Gemma 4's, as it has the ids {wrong}.")
    plain = [token.content for token in tokenizer.added_tokens_decoder.values() if not token.special]
    if plain:
        raise ValueError(f"The tokenizer has added tokens that request text could match, e.g., {plain[:5]}.")


class OptionLabels:
    """
    The labels of a question's options in the order the prompt shows them (decision_option_labels), which are
    their numbers (1, 2, ...) or letter codes. The letter codes are the model's own list when it saves one
    (decision_label_codes, as its label head has one row per code, in that order), and otherwise the tokenizer's
    (see letter_codes). When the model also saves the codes' token ids, the tokenizer must encode each code as
    exactly its saved token (see check_code_token_ids).

    Args:
        name: One of OPTION_LABELS.
        tokenizer: The tokenizer the prompts are read with. Needed for letters, unless codes are given without
            token ids.
        codes: The model's letter codes, or None for the tokenizer's. Defaults to None.
        token_ids: The token id of each of the model's codes (decision_label_token_ids), or None to skip the check.
            Defaults to None.
    """

    def __init__(
        self,
        name: str,
        tokenizer: Optional["PreTrainedTokenizer"] = None,
        codes: Optional[Sequence[str]] = None,
        token_ids: Optional[Sequence[int]] = None,
    ):
        if name not in OPTION_LABELS:
            raise ValueError(f"Unknown decision_option_labels '{name}'. Supported values: {list(OPTION_LABELS)}")
        if codes is not None and name != "letters":
            raise ValueError(f"The model's label codes are letters, so they cannot label options with {name}.")
        if token_ids is not None and codes is None:
            raise ValueError("Token ids of label codes need the codes.")
        if tokenizer is None and (token_ids is not None or (name == "letters" and codes is None)):
            raise ValueError("Letter labels depend on the tokenizer, so OptionLabels needs one.")
        self.name = name
        if codes is not None:
            if token_ids is not None:
                check_code_token_ids(tokenizer, codes, token_ids)
            self.codes = list(codes)
        else:
            self.codes = letter_codes(tokenizer) if name == "letters" else None

    def __call__(self, num_options: int) -> List[str]:
        """The labels of num_options options."""
        if self.codes is None:
            return [str(k + 1) for k in range(num_options)]
        if num_options > len(self.codes):
            raise ValueError(f"A question has {num_options} options, more than the {len(self.codes)} letter codes.")
        return self.codes[:num_options]


def render_content(content: Any) -> str:
    """
    Flattens a state, instruction, or option description into text. Strings are stripped; dicts and
    lists are rendered as indented JSON, so the same content always gives the same text.

    Args:
        content: A string, a JSON-serializable dict or list, or None.

    Returns:
        The content as text. None gives an empty string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    return json.dumps(content, indent=2, ensure_ascii=False, sort_keys=False)


class DecisionPromptFormat(ABC):
    """
    A prompt format, which renders a decision row into text and records where each option's line
    and the answer marker are. Each option's line starts with its label (option_label), which a causal
    LM can answer with right after the answer marker (see data/decision_teachers.py).
    """

    # Whether the prompt starts with the state block and nothing else of the state follows (see StrandsPromptFormat)
    STATE_FIRST = False
    # Whether render returns a SegmentedPrompt rather than a RenderedPrompt (see StrandsChatPromptFormat)
    SEGMENTED = False

    @classmethod
    def option_label(cls, position: int) -> str:
        """
        The label of the option shown at a position, counting from 0. Defaults to its number,
        counting from 1.
        """
        return str(position + 1)

    @classmethod
    @abstractmethod
    def render(
        cls,
        state: Any,
        instructions: Any,
        kind: str,
        options: Sequence[Tuple[str, Optional[str]]],
        option_order: Optional[Sequence[int]] = None,
        labels: Optional[Sequence[str]] = None,
    ) -> RenderedPrompt:
        """
        Renders a decision row.

        Args:
            state: The state being judged.
            instructions: The question.
            kind: One of DECISION_KINDS.
            options: The (name, description) of each option, in canonical order. Descriptions may
                be None.
            option_order: A permutation of the option indices: option_order[k] is the canonical
                index of the option shown at position k. If None, options are shown in canonical
                order.
            labels: The label of each position's option (see OptionLabels). If None, the options are
                numbered from 1 (option_label).

        Returns:
            The RenderedPrompt.
        """
        ...


class StrandsPromptFormat(DecisionPromptFormat):
    """
    The layout used by Strands Decider:

        <state>
        {state}
        </state>
        <question type="{kind}">
        {header}
        {instructions}
        <options>
        1. {name} — {description}
        2. {name} — {description}
        </options>
        </question>
        <answer>

    The header depends on the kind (HEADERS). Options are numbered from 1, and an option without a
    description shows only its name. A noul question always shows both options; an option that is
    not given shows its default description in NOUL_DESCRIPTIONS.
    """

    HEADERS = {
        "noul": "Decide whether the statement is true of the state.",
        "choice": "Select exactly one option.",
        "score": "Rate the state against the ordered levels below (lowest first).",
    }
    NOUL_DESCRIPTIONS = {
        "false": "the statement does not hold for this state",
        "true": "the statement holds for this state",
    }
    ANSWER_MARKER = "<answer>"

    @classmethod
    def _option_pairs(cls, kind: str, options: Sequence[Tuple[str, Optional[str]]]) -> List[Tuple[str, str]]:
        """The (name, description) pair of each option, in canonical order, as this format shows it."""
        if kind == "noul":
            names = [name for name, _ in options]
            if len(set(names)) != len(names) or not set(names) <= set(NOUL_OPTION_NAMES):
                raise ValueError(f"noul options must be named from {NOUL_OPTION_NAMES} without repeats, got {names}")
            descriptions = {**cls.NOUL_DESCRIPTIONS, **{name: desc for name, desc in options}}
            return [(name, render_content(descriptions[name])) for name in NOUL_OPTION_NAMES]

        if kind == "choice":
            names = [name for name, _ in options]
            if len(set(names)) != len(names):
                raise ValueError(f"choice option names must be unique, got {names}")
            return [(name, render_content(desc)) for name, desc in options]

        if kind == "score":
            # Levels are named by their index; the description is the rubric text
            return [(str(i), desc or "") for i, (_, desc) in enumerate(options)]

        raise ValueError(f"Unknown decision kind '{kind}'. Supported kinds: {DECISION_KINDS}")

    # Whether the prompt starts with the state block and nothing else of the state follows, so that the server can
    # shorten a long state with Strands Decider's own rule (see eval/decision/server.py)
    STATE_FIRST = True

    @classmethod
    def blocks(
        cls,
        state: Any,
        instructions: Any,
        kind: str,
        options: Sequence[Tuple[str, Optional[str]]],
        option_order: Optional[Sequence[int]] = None,
        labels: Optional[Sequence[str]] = None,
    ) -> Tuple[str, str, Tuple[Tuple[int, int], ...]]:
        """
        The state block, the question block (with its options), and each option line's span within the question
        block, which the formats of this family arrange in different orders.
        """
        pairs = cls._option_pairs(kind, options)
        if option_order is not None:
            if sorted(option_order) != list(range(len(pairs))):
                raise ValueError(f"option_order must be a permutation of range({len(pairs)}), got {option_order}")
            pairs = [pairs[i] for i in option_order]
        if labels is not None and len(labels) < len(pairs):
            raise ValueError(f"{len(labels)} labels for {len(pairs)} options")

        state_block = f"<state>\n{render_content(state)}\n</state>\n"
        question = f'<question type="{kind}">\n{cls.HEADERS[kind]}\n{render_content(instructions)}\n<options>\n'

        # One line per option, starting with its label. Descriptions are collapsed to a single line so
        # each option's span is exactly one line.
        option_spans = []
        for i, (name, desc) in enumerate(pairs):
            desc = " ".join(desc.split())
            label = labels[i] if labels is not None else cls.option_label(i)
            line = f"{label}. {name}" + (f" — {desc}" if desc else "")
            if i > 0:
                question += "\n"
            option_spans.append((len(question), len(question) + len(line)))
            question += line
        question += "\n</options>\n</question>\n"
        return state_block, question, tuple(option_spans)

    @classmethod
    def assemble(cls, parts: Sequence[str], options_part: int, option_spans) -> RenderedPrompt:
        """
        Joins parts into a prompt and adds the answer marker, with the option spans of the part at index options_part
        moved to where that part is in the prompt.
        """
        offset = sum(len(part) for part in parts[:options_part])
        text = "".join(parts) + cls.ANSWER_MARKER
        return RenderedPrompt(
            text=text,
            option_spans=tuple((offset + start, offset + end) for start, end in option_spans),
            answer_span=(len(text) - len(cls.ANSWER_MARKER), len(text)),
        )

    @classmethod
    def render(
        cls,
        state: Any,
        instructions: Any,
        kind: str,
        options: Sequence[Tuple[str, Optional[str]]],
        option_order: Optional[Sequence[int]] = None,
        labels: Optional[Sequence[str]] = None,
    ) -> RenderedPrompt:
        state_block, question, spans = cls.blocks(state, instructions, kind, options, option_order, labels)
        return cls.assemble([state_block, question], 1, spans)


class QuestionFirstPromptFormat(StrandsPromptFormat):
    """
    The strands format with the question and its options before the state:

        <question type="{kind}"> ... </question>
        <state> ... </state>
        <answer>

    Under causal attention, the state is then read with the question already in view, but the question and the
    options' lines are read without the state, so of the positions the decision model reads, only the answer
    marker has seen the state.
    """

    STATE_FIRST = False

    @classmethod
    def render(
        cls,
        state: Any,
        instructions: Any,
        kind: str,
        options: Sequence[Tuple[str, Optional[str]]],
        option_order: Optional[Sequence[int]] = None,
        labels: Optional[Sequence[str]] = None,
    ) -> RenderedPrompt:
        state_block, question, spans = cls.blocks(state, instructions, kind, options, option_order, labels)
        return cls.assemble([question, state_block], 0, spans)


class ReadTwicePromptFormat(StrandsPromptFormat):
    """
    The strands format read twice: the state and the question (with its options) twice in a row, then the answer
    marker. The decision model reads the options' lines in the second copy, whose tokens attend to the whole of
    the first, so that, under causal attention, the state and the options are read with the question and the
    other options in view. The prompt is about twice as long.
    """

    STATE_FIRST = False

    @classmethod
    def render(
        cls,
        state: Any,
        instructions: Any,
        kind: str,
        options: Sequence[Tuple[str, Optional[str]]],
        option_order: Optional[Sequence[int]] = None,
        labels: Optional[Sequence[str]] = None,
    ) -> RenderedPrompt:
        state_block, question, spans = cls.blocks(state, instructions, kind, options, option_order, labels)
        return cls.assemble([state_block, question, state_block, question], 3, spans)


class StrandsChatPromptFormat(DecisionPromptFormat):
    """
    Strands Decider v2's prompt (strands-chat), a Gemma 4 user turn followed by the start of the model's turn:

        <bos><|turn>user
        <state>
        {state}
        </state>
        <question type="{kind}">
        {header}
        {instructions}
        <options>
        A. {name} — {description}
        B. {name} — {description}
        </options>
        Answer with the code of one option.
        </question><turn|>
        <|turn>model

    The turn's control tokens are put in by their ids rather than through the chat template, whose 12B, 26B-A4B,
    and 31B versions add an empty thought channel after "<|turn>model\n" that this prompt leaves out. An empty state
    or empty instructions leave out their line, and an option's name and description are each collapsed to one line,
    with an empty name or description left out. The header and the noul options' default descriptions are the
    strands format's (StrandsPromptFormat). The model reads its answer at the last token, the newline after
    "model". The state part, up to "</state>\n", and the question part are tokenized apart (see
    encode_segmented_prompt), so the state's tokens do not depend on the question. Unlike Strands Decider's prompt,
    this one has no images.
    """

    SEGMENTED = True
    HEADERS = StrandsPromptFormat.HEADERS
    ANSWER_INSTRUCTION = "Answer with the code of one option.\n</question>"

    @classmethod
    def render(
        cls,
        state: Any,
        instructions: Any,
        kind: str,
        options: Sequence[Tuple[str, Optional[str]]],
        option_order: Optional[Sequence[int]] = None,
        labels: Optional[Sequence[str]] = None,
    ) -> SegmentedPrompt:
        pairs = StrandsPromptFormat._option_pairs(kind, options)
        if option_order is not None:
            if sorted(option_order) != list(range(len(pairs))):
                raise ValueError(f"option_order must be a permutation of range({len(pairs)}), got {option_order}")
            pairs = [pairs[i] for i in option_order]
        if labels is not None and len(labels) < len(pairs):
            raise ValueError(f"{len(labels)} labels for {len(pairs)} options")

        state, instructions = render_content(state), render_content(instructions)
        state_segments = (BOS, TURN_OPEN, "user\n<state>\n", f"{state}\n" if state else "", "</state>\n")

        text = f'<question type="{kind}">\n{cls.HEADERS[kind]}\n' + (f"{instructions}\n" if instructions else "")
        text += "<options>\n"
        option_spans = []
        for i, (name, desc) in enumerate(pairs):
            name, desc = " ".join(name.split()), " ".join(render_content(desc).split())
            label = labels[i] if labels is not None else cls.option_label(i)
            line = f"{label}." + (f" {name}" if name else "") + (f" — {desc}" if desc else "")
            option_spans.append((len(text), len(text) + len(line)))
            text += line + "\n"
        text += "</options>\n" + cls.ANSWER_INSTRUCTION
        question_segments = (text, TURN_CLOSE, "\n", TURN_OPEN, "model\n")
        return SegmentedPrompt(state_segments, question_segments, tuple(option_spans))


# Prompt formats, selected by decision_prompt_format
DECISION_PROMPT_FORMATS: Dict[str, Type[DecisionPromptFormat]] = {
    "strands": StrandsPromptFormat,
    "question_first": QuestionFirstPromptFormat,
    "read_twice": ReadTwicePromptFormat,
    "strands_chat": StrandsChatPromptFormat,
}


def get_prompt_format(name: str) -> Type[DecisionPromptFormat]:
    """Returns the prompt format called name."""
    if name not in DECISION_PROMPT_FORMATS:
        raise ValueError(
            f"Unknown decision_prompt_format '{name}'. Supported formats: {list(DECISION_PROMPT_FORMATS)}"
        )
    return DECISION_PROMPT_FORMATS[name]


def _last_token_in_span(offsets: Sequence[Tuple[int, int]], start: int, end: int) -> int:
    """Index of the last token lying entirely within characters [start, end), or -1 if there is none."""
    last = -1
    for j, (lo, hi) in enumerate(offsets):
        if hi > lo and lo >= start and hi <= end:  # special tokens have an empty span
            last = j
    return last


def adds_bos_token(tokenizer: "PreTrainedTokenizer") -> bool:
    """Whether the tokenizer has a BOS token and adds it when encoding text with special tokens."""
    if tokenizer.bos_token_id is None:
        return False
    input_ids = tokenizer("x")["input_ids"]
    return len(input_ids) > 0 and input_ids[0] == tokenizer.bos_token_id


def encode_decision_prompt(
    tokenizer: "PreTrainedTokenizer",
    rendered: RenderedPrompt,
    force_bos: bool = False,
) -> EncodedPrompt:
    """
    Tokenizes a rendered prompt and finds the token positions the decision model reads, which are the
    last token of each option's line and the last token of the answer marker. The last token of a span
    is the one that has read all of it under causal attention.

    Args:
        tokenizer: A fast tokenizer (offset mappings are required). Special tokens are added as the
            tokenizer does by default.
        rendered: The output of a prompt format.
        force_bos: Whether to start the prompt with the tokenizer's BOS token when the tokenizer
            does not add it, e.g. for instruction-tuned tokenizers that leave BOS to the chat
            template. Defaults to False.

    Returns:
        The EncodedPrompt.
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("encode_decision_prompt needs a fast tokenizer for offset mappings.")

    encoding = tokenizer(rendered.text, return_offsets_mapping=True)
    input_ids, offsets = list(encoding["input_ids"]), encoding["offset_mapping"]

    opt_idx = [_last_token_in_span(offsets, start, end) for start, end in rendered.option_spans]
    answer_idx = _last_token_in_span(offsets, *rendered.answer_span)
    if min(opt_idx + [answer_idx]) < 0:
        raise ValueError("A token span of the prompt is empty; the prompt cannot be read by the decision model.")

    bos_token_id = tokenizer.bos_token_id
    if force_bos and bos_token_id is not None and (not input_ids or input_ids[0] != bos_token_id):
        input_ids = [bos_token_id] + input_ids
        opt_idx = [position + 1 for position in opt_idx]
        answer_idx += 1

    return EncodedPrompt(input_ids=input_ids, opt_idx=opt_idx, answer_idx=answer_idx)


# The tokenizers that check_gemma4_control_tokens has passed, so that each is checked once
_CHECKED_TOKENIZERS: "weakref.WeakSet" = weakref.WeakSet()


def _encode_segments(
    tokenizer: "PreTrainedTokenizer", segments: Sequence[str]
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """
    The token ids of a prompt part's segments, with each token's character span in the part's text. Each control
    token is its id from GEMMA4_CONTROL_TOKEN_IDS, with an empty span, and each run of text between them is encoded
    on its own, with the special tokens split, so that request text that spells a control token stays text.
    """
    input_ids: List[int] = []
    offsets: List[Tuple[int, int]] = []
    position = 0
    for is_control, run in groupby(segments, key=lambda segment: isinstance(segment, Control)):
        run = list(run)
        if is_control:
            for control in run:
                input_ids.append(GEMMA4_CONTROL_TOKEN_IDS[control])
                offsets.append((position, position))
                position += len(control)
            continue
        text = "".join(run)
        if text:
            encoding = tokenizer(text, add_special_tokens=False, split_special_tokens=True, return_offsets_mapping=True)
            input_ids += list(encoding["input_ids"])
            offsets += [(position + start, position + end) for start, end in encoding["offset_mapping"]]
        position += len(text)
    return input_ids, offsets


def encode_segmented_prompt(tokenizer: "PreTrainedTokenizer", prompt: SegmentedPrompt) -> EncodedPrompt:
    """
    Tokenizes a segmented prompt as Strands Decider v2 does, with the state part and the question part encoded
    apart, each run of text on its own, with the special tokens split and no special tokens added, and the control
    tokens put in by their ids. The tokenizer must be Gemma 4's (see check_gemma4_control_tokens), and since the
    prompt starts with its own BOS token, force_bos does not apply to it.

    Args:
        tokenizer: A fast tokenizer (offset mappings are required).
        prompt: The output of a segmented prompt format.

    Returns:
        The EncodedPrompt, whose answer_idx is the last token and whose prefix_end is the state part's length.
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("encode_segmented_prompt needs a fast tokenizer for offset mappings.")
    if tokenizer not in _CHECKED_TOKENIZERS:
        check_gemma4_control_tokens(tokenizer)
        _CHECKED_TOKENIZERS.add(tokenizer)

    state_ids, _ = _encode_segments(tokenizer, prompt.state_segments)
    question_ids, offsets = _encode_segments(tokenizer, prompt.question_segments)
    opt_idx = [_last_token_in_span(offsets, start, end) for start, end in prompt.option_spans]
    if min(opt_idx, default=0) < 0:
        raise ValueError("A token span of the prompt is empty, so the decision model cannot read the prompt.")
    prefix_end = len(state_ids)
    return EncodedPrompt(
        input_ids=state_ids + question_ids,
        opt_idx=[prefix_end + position for position in opt_idx],
        answer_idx=prefix_end + len(question_ids) - 1,
        prefix_end=prefix_end,
    )


def encode_prompt(
    tokenizer: "PreTrainedTokenizer", rendered: Union[RenderedPrompt, SegmentedPrompt], force_bos: bool = False
) -> EncodedPrompt:
    """
    Tokenizes the output of any prompt format, a SegmentedPrompt with encode_segmented_prompt (which ignores
    force_bos) and a RenderedPrompt with encode_decision_prompt.
    """
    if isinstance(rendered, SegmentedPrompt):
        return encode_segmented_prompt(tokenizer, rendered)
    return encode_decision_prompt(tokenizer, rendered, force_bos=force_bos)
