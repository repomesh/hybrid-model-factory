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
"""

from typing import List, Tuple

import torch
import torch.nn as nn


NGRAM_TABLE_NAME = "ngram_embedding"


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
