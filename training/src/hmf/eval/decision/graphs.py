"""
Runs a decision model through CUDA graphs, which cut the time of one decision at a time to the GPU's own work.

At batch 1, most of a decision's time is the CPU launching the model's kernels one after another. A 30-layer Qwen3.5
mixture of experts, for example, launches 3,000 kernels per pass and takes 67 ms for 24 ms of GPU work. A CUDA graph
records the pass once, for one shape of inputs, and replays all its kernels in one launch. The model must run without
making the CPU wait for the GPU, which it does when it is given each prompt's length (seq_lens, see
modeling_decision.py), and that needs a stock backbone with flash attention.

A graph replays only the shape it recorded, so the runner pads each batch up to a bucket, recorded the first time
it is used (or ahead, with warm_up):

    - the number of rows up to a power of two, at most max_batch (padding rows are one token long, and dropped);
    - the prompts' padded length up to a multiple of length_multiple (the model gives the same answers whatever the
      padding, since its attention reads each prompt's boundaries and its recurrent layers read left to right);
    - the number of options up to one of option_buckets (padded options are masked by the head).

A batch outside every bucket (more rows, a longer prompt, more options) runs the same pass without a graph. Graphs
help small batches only, since a large batch keeps the GPU busy anyway and padding it would cost real work.

A bidirectional Qwen4 model runs from prompt lengths only for batches within its indexers' budget (see
indexed_attention.py), so its graphs are recorded up to that length, and a longer batch runs without a graph, with a
padding mask, as the model runs without the runner. With long_max_length, which is opt-in, a longer batch of at most
that many tokens gets a graph too, recorded with a padding mask that the graph makes from the prompts' lengths. If
its n-gram tables are kept in CPU memory (cpu_tables.py), each graph reads their rows from fixed GPU buffers, which
are filled before each replay, outside the graph.

All graphs share one memory pool, which is safe because every replay's outputs are copied out before the next
replay. A runner answers one batch at a time, as the decision server sends them, and is not thread-safe.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ...extras import logging
from ...model.hybrid_zoo.models.decision.cpu_tables import NGramRows


logger = logging.get_logger(__name__)


def attention_for_graphs(config) -> Optional[str]:
    """
    The attention implementation to load a decision model with, so that the runner can record it, which is flash
    attention 2 for every backbone except one with indexed attention (Qwen4's). Transformers loads that one with SDPA
    only, so it gets None (the backbone's default), and its layers switch to flash attention 2 themselves within the
    indexers' budget (see indexed_attention.py).

    Args:
        config: The decision model's config.
    """
    text_config = getattr(config, "text_config", None) or config
    if "indexed_attention" in (getattr(text_config, "layer_types", None) or []):
        return None
    return "flash_attention_2"


@dataclass
class _Graph:
    """A recorded pass, with the buffers it reads its inputs from and writes its outputs to."""

    graph: torch.cuda.CUDAGraph
    input_ids: torch.Tensor
    opt_idx: torch.Tensor
    answer_idx: torch.Tensor
    seq_lens: torch.Tensor
    log_probs: torch.Tensor
    ngram_rows: List[torch.Tensor]


class DecisionGraphRunner:
    """
    Answers batches of encoded prompts with a decision model's log-probabilities, replaying a CUDA graph per bucket
    (see the module's docstring).

    Args:
        model: A DecisionModel on a GPU, in eval mode, with a stock backbone and flash attention, or a
            bidirectional Qwen4 backbone.
        pad_token_id: The token that pads prompts.
        max_batch: The most rows a graph takes. Defaults to 8.
        length_multiple: Prompts are padded to a multiple of this many tokens. Defaults to 128.
        max_length: The longest padded prompt a graph takes. Defaults to 4096, and at most the indexers' budget for
            Qwen4.
        option_buckets: The numbers of options graphs take, smallest first. Defaults to (8, 16, 32).
        long_max_length: For Qwen4, the most tokens (rows times padded length) of a batch beyond the indexers'
            budget that gets a graph, run with a padding mask. Defaults to graph_long_max_length in the backbone's
            config, else None, for no graph beyond the budget.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        pad_token_id: int,
        max_batch: int = 8,
        length_multiple: int = 128,
        max_length: int = 4096,
        option_buckets: Sequence[int] = (8, 16, 32),
        long_max_length: Optional[int] = None,
    ):
        if not torch.cuda.is_available() or next(model.parameters()).device.type != "cuda":
            raise ValueError("CUDA graphs need the model on a GPU.")
        # Raises unless the model can run without making the CPU wait, and gives the longest batch it can run from
        # prompt lengths
        self.varlen_max_length = model.varlen_max_length()
        self.model = model
        self.device = next(model.parameters()).device
        self.pad_token_id = pad_token_id
        self.max_batch = max_batch
        self.length_multiple = length_multiple
        self.max_length = max_length if self.varlen_max_length is None else min(max_length, self.varlen_max_length)
        self.ngram = NGramRows(model)
        self.option_buckets = tuple(sorted(option_buckets))
        self.pool = torch.cuda.graph_pool_handle()
        # One side stream for every recording's warm-up passes, so that their memory returns to one cache
        self.stream = torch.cuda.Stream(device=self.device)
        self.graphs: Dict[Tuple[int, int, int], _Graph] = {}
        if long_max_length is None:
            text_config = getattr(model.config, "text_config", model.config)
            long_max_length = getattr(text_config, "graph_long_max_length", None)
        # Only a model that runs from prompt lengths within a budget (Qwen4) has batches beyond it to record
        self.long_max_length = int(long_max_length) if long_max_length and self.varlen_max_length is not None else None

    def bucket(self, batch: int, length: int, num_options: int) -> Optional[Tuple[int, int, int]]:
        """The (rows, length, options) bucket of a batch, or None if it fits none."""
        rows = 1 << max(0, batch - 1).bit_length()
        padded = -(-length // self.length_multiple) * self.length_multiple
        options = next((k for k in self.option_buckets if k >= num_options), None)
        if rows > self.max_batch or options is None:
            return None
        if padded > self.max_length and (self.long_max_length is None or rows * padded > self.long_max_length):
            return None
        return rows, padded, options

    def warm_up(self, lengths: Sequence[int], batches: Sequence[int] = (1,), num_options: int = 8) -> None:
        """Records the graphs of these prompt lengths and batch sizes ahead, so that no request waits for one."""
        for batch in batches:
            for length in lengths:
                key = self.bucket(batch, length, num_options)
                if key is not None and key not in self.graphs:
                    self._record(key)

    @torch.no_grad()
    def __call__(
        self, input_ids: Sequence[Sequence[int]], opt_idx: Sequence[Sequence[int]], answer_idx: Sequence[int]
    ) -> List[List[float]]:
        """
        Each prompt's log-probabilities over its own options.

        Args:
            input_ids: Each prompt's token ids, unpadded.
            opt_idx: Each prompt's option positions (see DecisionModel.forward).
            answer_idx: Each prompt's answer position.

        Returns:
            One list per prompt, as long as its options.
        """
        batch = len(input_ids)
        length = max(len(ids) for ids in input_ids)
        num_options = max(len(idx) for idx in opt_idx)
        key = self.bucket(batch, length, num_options)
        shape = key or (batch, self._padded_length(length), num_options)
        inputs = self._inputs(shape, input_ids, opt_idx, answer_idx)
        if key is None:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            if self.varlen_max_length is not None and shape[1] > self.varlen_max_length:
                # A batch too long to run from prompt lengths (Qwen4's indexed attention) runs with a padding mask
                seq_lens = inputs.pop("seq_lens")
                positions = torch.arange(shape[1], device=self.device)
                inputs["attention_mask"] = (positions < seq_lens[:, None]).long()
            else:
                inputs["attention_mask"] = None
            log_probs = self.model(**inputs).log_probs
        else:
            entry = self.graphs.get(key) or self._record(key)
            for name, value in inputs.items():
                getattr(entry, name).copy_(value)
            self.ngram.fill(entry.ngram_rows, entry.input_ids)
            entry.graph.replay()
            log_probs = entry.log_probs
        log_probs = log_probs[:batch].float().cpu()
        return [log_probs[j, : len(opt_idx[j])].tolist() for j in range(batch)]

    def _padded_length(self, length: int) -> int:
        """
        The padded length of a batch that runs without a graph, which is its length rounded up to a multiple of
        length_multiple, but no more than the longest batch that can run from prompt lengths when the batch itself is
        within it.
        """
        padded = -(-length // self.length_multiple) * self.length_multiple
        if self.varlen_max_length is not None and length <= self.varlen_max_length:
            padded = min(padded, self.varlen_max_length)
        return padded

    def _inputs(
        self,
        shape: Tuple[int, int, int],
        input_ids: Sequence[Sequence[int]],
        opt_idx: Sequence[Sequence[int]],
        answer_idx: Sequence[int],
    ) -> Dict[str, torch.Tensor]:
        """A batch's inputs on the CPU, padded to shape, with padding rows one padding token long."""
        rows, length, options = shape
        inputs = {
            "input_ids": torch.full((rows, length), self.pad_token_id, dtype=torch.long),
            "opt_idx": torch.full((rows, options), -1, dtype=torch.long),
            "answer_idx": torch.zeros(rows, dtype=torch.long),
            "seq_lens": torch.ones(rows, dtype=torch.int32),
        }
        inputs["opt_idx"][:, 0] = 0
        for j, ids in enumerate(input_ids):
            inputs["input_ids"][j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            inputs["opt_idx"][j, 0] = -1
            inputs["opt_idx"][j, : len(opt_idx[j])] = torch.tensor(opt_idx[j], dtype=torch.long)
            inputs["answer_idx"][j] = answer_idx[j]
            inputs["seq_lens"][j] = len(ids)
        return inputs

    def _graph_inputs(self, static: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        A recorded pass's inputs, which are the prompts' lengths for a bucket that runs from them, and otherwise, for
        a bucket beyond the indexers' budget, a padding mask that the graph makes from the lengths' buffer.
        """
        length = static["input_ids"].shape[1]
        if self.varlen_max_length is None or length <= self.varlen_max_length:
            return {"attention_mask": None, **static}
        inputs = {name: value for name, value in static.items() if name != "seq_lens"}
        positions = torch.arange(length, device=self.device)
        inputs["attention_mask"] = (positions < static["seq_lens"][:, None]).long()
        return inputs

    @torch.no_grad()
    def _record(self, key: Tuple[int, int, int]) -> _Graph:
        """
        Records the graph of a bucket, on padding rows, after warm-up passes that compile its kernels. It runs
        without gradients, so that neither the warm-up passes nor the graph keep activations for a backward pass. The
        n-gram rows read from CPU memory, if any, are read from buffers that the graph keeps (see NGramRows).
        """
        static = {k: v.to(self.device) for k, v in self._inputs(key, [], [], []).items()}
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.model(**self._graph_inputs(static))
        torch.cuda.current_stream().wait_stream(self.stream)
        ngram_rows = self.ngram.rows(static["input_ids"])
        graph = torch.cuda.CUDAGraph()
        with self.ngram.given(ngram_rows), torch.cuda.graph(graph, pool=self.pool):
            log_probs = self.model(**self._graph_inputs(static)).log_probs
        torch.cuda.synchronize()
        torch.cuda.empty_cache()  # The warm-up passes' memory, which replays never need
        entry = _Graph(graph=graph, log_probs=log_probs, ngram_rows=ngram_rows, **static)
        self.graphs[key] = entry
        logger.info_rank0(
            f"Recorded a CUDA graph for {key[0]} rows of {key[1]} tokens and {key[2]} options "
            f"({torch.cuda.memory_allocated(self.device) / 2**30:.1f} GiB in use)."
        )
        return entry
