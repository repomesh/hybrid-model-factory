"""
Compiling a decision model's hyper-connections for inference (compile_hyper_connections).

Qwen4 keeps four residual streams, and before each attention and each mixture of experts, a hyper-connection
(Qwen4MoeTextGatedResidual) normalizes the streams, mixes them into the layer's input, and weights how the layer's
output is added back to each of them. Its matrix multiplies are small, but its RMSNorm runs in float32 over all four
streams, and each of its elementwise steps reads and writes tensors four times as wide as the hidden states. Eagerly,
these steps are separate kernels that each move the whole tensor through memory, so at large batches the
hyper-connections take a large share of a pass.

compile_hyper_connections replaces each hyper-connection's forward with one function compiled by torch.compile, which
fuses those steps into a few kernels. The function computes what transformers' forward computes. Every hyper-connection
of the model calls the same function with its own weights, so that it is compiled once, for every batch size and
prompt length. Only the batch and length dimensions are compiled as variable (maybe_mark_dynamic), so that the
kernels are built for the fixed width of the streams and the fixed sizes of the weights. It is for inference only. A
model in training mode is refused, and a hyper-connection in training mode runs its own forward. The compiled kernels
are ordinary CUDA kernels, so a CUDA graph records them like any other (see eval/decision/graphs.py), and the first
pass, which a graph runner's warm-up makes, compiles them.

A model without hyper-connections is left as it is, and the log says how many hyper-connections were compiled. A
hyper-connection is recognized by its parts, not by its class (is_hyper_connection). Its projections may be plain
linear layers, or linear layers whose weights are stored in int8 with a scale per row (linear_q35, see quantized.py).
Before each call of the compiled function, the int8 weights are expanded as the layers' own forward expands them, so
they have the same bits, and every weight is passed detached from autograd. The compiled function then sees the same
kind of tensors for both kinds of projections and shares its compiles between them, which keeps their number within
torch.compile's limit for one function. A hyper-connection with other projections keeps its own forward.
"""

import functools
from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from hmf.extras import logging

from .quantized import expand_int8_weight, int8_linear_forward, is_int8_linear


logger = logging.get_logger(__name__)

PROJECTIONS = ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")


def is_hyper_connection(module: nn.Module) -> bool:
    """Whether a module is a hyper-connection, as Qwen4's Qwen4MoeTextGatedResidual is, from the parts it has."""
    return all(hasattr(module, name) for name in ("hc_norm", "hc_count", "hidden_size", *PROJECTIONS))


def _compilable_projection(projection: nn.Module) -> bool:
    """
    Whether the compiled forward can run this projection, which must be a linear layer without a bias, with either a
    floating-point weight and its own forward, or a weight stored in int8 and quantized.py's forward.
    """
    if type(projection) is not nn.Linear or projection.bias is not None:
        return False
    forward = vars(projection).get("forward")
    if forward is None:
        return projection.weight.is_floating_point()
    return is_int8_linear(projection) and getattr(forward, "func", None) is int8_linear_forward


def _compilable(module: nn.Module) -> bool:
    """
    Whether the compiled function computes this hyper-connection's forward, which needs projections that the compiled
    forward can run (see _compilable_projection) and an RMSNorm with a weight and an epsilon.
    """
    projections = [getattr(module, name) for name in PROJECTIONS if getattr(module, name) is not None]
    return (all(_compilable_projection(projection) for projection in projections)
            and hasattr(module.hc_norm, "eps") and hasattr(module.hc_norm, "weight"))


def projection_weight(projection: Optional[nn.Module], dtype: torch.dtype) -> Optional[torch.Tensor]:
    """
    The weight that the compiled function takes for a projection, detached from autograd, which for a weight stored
    in int8 is its expansion in dtype, the same as the layer's own forward computes (see quantized.py).
    """
    if projection is None:
        return None
    if is_int8_linear(projection):
        return expand_int8_weight(projection, dtype)
    return projection.weight.detach()


def gated_residual(
    hyper_input: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    group_size: Optional[int],
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    inject_weight: Optional[torch.Tensor],
    hc_count: int,
):
    """
    Qwen4MoeTextGatedResidual's forward, with its RMSNorm (Qwen4MoeTextRMSNorm, over groups of group_size values in
    float32, scaled by 1 + norm_weight), written as one function of tensors, so that torch.compile can fuse it.

    Returns:
        The mixed input of the layer, and unless inject_weight is None, the streams and the injection weights.
    """
    x = hyper_input.float()
    if group_size is not None:
        x = x.reshape(*x.shape[:-1], -1, group_size)
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None:
        normed = normed.flatten(-2)
    normed = (normed * (1.0 + norm_weight.float())).type_as(hyper_input)
    mix = F.silu(F.linear(normed, down_weight) / hc_count)
    mix = torch.sigmoid(F.linear(mix, up_weight)).unflatten(-1, (hc_count, -1))
    mixed_input = (mix * normed.unflatten(-1, (hc_count, -1))).mean(dim=-2)
    if inject_weight is None:
        return mixed_input
    injection_weights = 2 * torch.sigmoid(F.linear(normed, inject_weight) / hc_count)
    return mixed_input, hyper_input, injection_weights


@functools.lru_cache(maxsize=None)
def _compiled_gated_residual() -> Callable:
    """
    gated_residual compiled, once per process. Its input's batch and length dimensions are marked variable at each
    call (see _compiled_forward), and every other size and argument is compiled as fixed.
    """
    return torch.compile(gated_residual, fullgraph=True)


def _compiled_forward(module: nn.Module, method: Callable) -> Callable:
    """
    The forward of a hyper-connection that calls the compiled function with the module's current weights, or its
    own forward in training mode.
    """
    width = module.hc_count * module.hidden_size

    @functools.wraps(method)
    def forward(hyper_input: torch.Tensor):
        if module.training:
            return method(hyper_input)
        if hyper_input.shape[-1] != width:
            raise ValueError(f"Expected {width} hyper-connection features, got {hyper_input.shape[-1]}.")
        norm, dtype = module.hc_norm, hyper_input.dtype
        weights = [projection_weight(getattr(module, name), dtype) for name in PROJECTIONS]
        # A dimension of size 1 is compiled as fixed anyway, so batch 1 may add a compile of its own
        torch._dynamo.maybe_mark_dynamic(hyper_input, 0)
        torch._dynamo.maybe_mark_dynamic(hyper_input, 1)
        return _compiled_gated_residual()(
            hyper_input, norm.weight.detach(), norm.eps, getattr(norm, "group_size", None), *weights, module.hc_count,
        )

    forward.compiled_hyper_connection = True
    return forward


def compile_hyper_connections(model: nn.Module) -> List[str]:
    """
    Makes every hyper-connection of model run the compiled function (see the module's docstring), and returns the
    names of those that run it. It does nothing to a model without hyper-connections, and calling it again changes
    nothing more.

    Args:
        model: The decision model, in eval mode.

    Returns:
        The names of the hyper-connections that run the compiled function.
    """
    if model.training:
        raise ValueError("compile_hyper_connections is for inference only, and the model is in training mode.")
    found = [(name, module) for name, module in model.named_modules() if is_hyper_connection(module)]
    compiled = [(name, module) for name, module in found if _compilable(module)]
    if compiled:
        from torch.utils._triton import has_triton

        if not has_triton():
            raise ValueError("compile_hyper_connections needs Triton, which torch.compile uses for its GPU kernels.")
    for _, module in compiled:
        if not getattr(vars(module).get("forward"), "compiled_hyper_connection", False):
            module.forward = _compiled_forward(module, module.forward)
    if not found:
        logger.info_rank0(f"{type(model).__name__} has no hyper-connections, so none were compiled.")
    else:
        kept = len(found) - len(compiled)
        others = f", and kept the forward of {kept} whose projections are neither plain nor int8 linear layers"
        logger.info_rank0(
            f"Compiled {len(compiled)} of {len(found)} hyper-connections for inference{others if kept else ''}."
        )
    return [name for name, _ in compiled]
