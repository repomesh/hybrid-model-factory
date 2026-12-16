"""
Keeping a backbone's n-gram embedding tables in CPU memory (decision_ngram_device "cpu").

Qwen4's per-layer n-gram embedding (ple_layer_ids) adds, at some layers, rows of large hashed tables of the 2- and
3-grams of tokens: about 20B parameters in the published 35B-A3B, more than half of its weights. Each token reads
only a few rows, and transformers looks them up on the table's own device and moves only the result to the hidden
states' device, so the tables can stay in CPU memory at little cost, as Qwen4's model card intends.

With decision_ngram_device "cpu", the decision model's n-gram tables:

    - stay in CPU memory when the model is moved (to(), cuda(), half(), ...), and take the move's dtype, if it has
      one, so that the rows they give match the rest of the model. A table not loaded yet (on the meta device, while
      from_pretrained builds the model) is moved as asked, and one on another device is moved to the CPU. Training
      loads such a model in CPU memory (patch_config), so that no GPU holds the tables even briefly;
    - are frozen (freeze_ngram_tables), and frozen again at every move, since loading replaces the parameters;
    - are left out of DistributedDataParallel's device check and start-up broadcast (ignore_ngram_tables_in_ddp),
      since every process loads the same tables from the checkpoint.

Training them, DeepSpeed, which broadcasts or partitions every parameter, and FSDP, which flattens or shards them,
are not supported.

Reading rows from a table in CPU memory makes the CPU wait for the GPU, which a CUDA graph cannot record. NGramRows
lets a graph read them from fixed GPU buffers instead. The n-gram embeddings that own such tables return the buffers
while the graph is recorded, and the buffers are filled outside the graph before each replay.

With the opt-in ngram_rows_pinned setting (pin_ngram_rows), the tables gather their rows into page-locked memory, so
that the rows' copy to the GPU runs at the bus's full speed, with the same values.
"""

import contextlib
import functools
from typing import Callable, List, Tuple

import torch
import torch.nn as nn


NGRAM_TABLE_NAME = "ngram_embedding"
ROWS_ATTRIBUTE = "_ngram_rows"


def ngram_tables(module: nn.Module) -> List[Tuple[str, nn.Embedding]]:
    """The n-gram embedding tables of module (embeddings named ngram_embedding, as in Qwen4), with their names."""
    return [
        (name, child)
        for name, child in module.named_modules()
        if name.split(".")[-1] == NGRAM_TABLE_NAME and isinstance(child, nn.Embedding)
    ]


def _stay_on_cpu(self: nn.Embedding, fn, recurse: bool = True) -> nn.Embedding:
    """
    Module._apply for a table kept in CPU memory: once the table is loaded, it stays in CPU memory and takes only the
    dtype that fn gives (found by applying fn to an empty tensor), and it stays frozen.
    """
    weight = self.weight
    if weight.device.type == "meta":
        return nn.Module._apply(self, fn, recurse)
    dtype = fn(torch.empty(0, dtype=weight.dtype, device=weight.device)).dtype
    if weight.device.type != "cpu" or weight.dtype != dtype:
        weight.data = weight.data.to("cpu", dtype)
    weight.requires_grad_(False)
    return self


def keep_ngram_tables_on_cpu(module: nn.Module) -> int:
    """Makes every n-gram table of module ignore moves (see the module's docstring), and returns their number."""
    tables = ngram_tables(module)
    for _, table in tables:
        table._apply = _stay_on_cpu.__get__(table)
    return len(tables)


def freeze_ngram_tables(module: nn.Module) -> None:
    """Freezes every n-gram table of module."""
    for _, table in ngram_tables(module):
        table.weight.requires_grad_(False)


def ignore_ngram_tables_in_ddp(model: nn.Module) -> List[str]:
    """
    Names the n-gram tables' parameters, as model names them, in model._ddp_params_and_buffers_to_ignore, the list
    that DistributedDataParallel leaves out of its device check and its broadcasts. It must be called on the module
    that is wrapped (a PEFT model, for instance, names the parameters with its own prefix).

    Returns:
        The names.
    """
    names = [f"{name}.weight" for name, _ in ngram_tables(model)]
    model._ddp_params_and_buffers_to_ignore = sorted(set(getattr(model, "_ddp_params_and_buffers_to_ignore", []))
                                                     | set(names))
    return names


def _rows_or_forward(embedding: nn.Module, method: Callable) -> Callable:
    """Wraps an n-gram embedding's forward so that it returns its rows buffer while one is given (NGramRows.given)."""

    @functools.wraps(method)
    def forward(*args, **kwargs):
        rows = vars(embedding).get(ROWS_ATTRIBUTE)
        return method(*args, **kwargs) if rows is None else rows

    forward.ngram_forward = method
    return forward


class NGramRows:
    """
    Fixed GPU buffers for the rows of a decision model's n-gram embeddings whose tables are kept in CPU memory (Qwen4's
    PLE embeddings, the parents of its n-gram tables), so that a CUDA graph can be recorded around them (see the
    module's docstring). Each embedding is given the token ids of the whole batch, as the decision model's pass from
    prompt lengths (seq_lens) gives them, so its rows depend on those ids only. A model whose tables are on the GPU,
    or that has none, has no such embeddings, and NGramRows then does nothing.

    Args:
        model: The decision model.
    """

    def __init__(self, model: nn.Module):
        self.embeddings = [
            module for module in model.modules()
            if isinstance(getattr(module, NGRAM_TABLE_NAME, None), nn.Embedding)
            and getattr(module, NGRAM_TABLE_NAME).weight.device.type == "cpu"
        ]
        for embedding in self.embeddings:
            if not hasattr(vars(embedding).get("forward"), "ngram_forward"):
                embedding.forward = _rows_or_forward(embedding, embedding.forward)

    @torch.no_grad()
    def rows(self, input_ids: torch.Tensor) -> List[torch.Tensor]:
        """Each embedding's rows for these token ids, computed as its forward computes them, in new tensors."""
        return [embedding.forward.ngram_forward(input_ids, None) for embedding in self.embeddings]

    @torch.no_grad()
    def fill(self, buffers: List[torch.Tensor], input_ids: torch.Tensor) -> None:
        """Writes each embedding's rows for these token ids into its buffer, the buffers given in the order of rows."""
        for buffer, rows in zip(buffers, self.rows(input_ids)):
            buffer.copy_(rows)

    @contextlib.contextmanager
    def given(self, buffers: List[torch.Tensor]):
        """Makes each embedding return its buffer within the block, rather than reading its table."""
        try:
            for embedding, buffer in zip(self.embeddings, buffers):
                setattr(embedding, ROWS_ATTRIBUTE, buffer)
            yield
        finally:
            for embedding in self.embeddings:
                vars(embedding).pop(ROWS_ATTRIBUTE, None)


def _pinned_rows(table: nn.Embedding, method: Callable) -> Callable:
    """
    A CPU table's forward that gathers its rows into page-locked memory, with the same values, since an embedding's
    forward is an index_select of its rows. A table on another device, a call that needs gradients, and an embedding
    with a max_norm run the previous forward.
    """

    @functools.wraps(method)
    def forward(ids: torch.Tensor) -> torch.Tensor:
        weight = table.weight
        if (weight.device.type != "cpu" or ids.device.type != "cpu" or weight.dim() != 2 or table.max_norm is not None
                or not torch.cuda.is_available() or (torch.is_grad_enabled() and weight.requires_grad)):
            return method(ids)
        out = torch.empty((*ids.shape, weight.shape[1]), dtype=weight.dtype, pin_memory=True)
        torch.index_select(weight, 0, ids.reshape(-1), out=out.view(-1, weight.shape[1]))
        return out

    forward.pinned_rows = True
    return forward


def pin_ngram_rows(module: nn.Module, enabled: bool) -> int:
    """
    Makes every n-gram table of module that is kept in CPU memory return its rows in page-locked memory
    (ngram_rows_pinned), and returns the number of tables changed.
    """
    if not enabled:
        return 0
    tables = [table for _, table in ngram_tables(module) if table.weight.device.type in ("cpu", "meta")]
    for table in tables:
        if not hasattr(vars(table).get("forward"), "pinned_rows"):
            table.forward = _pinned_rows(table, table.forward)
    return len(tables)
