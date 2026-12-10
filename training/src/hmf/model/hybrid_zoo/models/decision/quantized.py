"""
Weights that a decision model's checkpoint stores in 4 or 8 bits, which the model expands to 16 bits as it runs them.
Each is turned on by a setting of the backbone's config (text_config), and every setting is off unless set:

    experts_int4: G             the routed experts' stacked weights in NF4, with one scale per G input channels
    experts_int4_s8: true       those scales in 8 bits, with an offset and a step per output row (with experts_int4)
    linear_q35: {regex: int8}   weight-only int8 for the linear layers whose names match a regex, with one scale per
                                output row (the routers are never changed)
    embed_int8: true            the token embedding in int8, with one scale per row

Each setting replaces the parameters it covers by their stored form before the checkpoint loads, so that loading
fills them, and changes the forward of their module to expand them first, then run the module's own computation on
the expanded weights. The expanded weights live only during that forward. The expansion is plain PyTorch, reads
nothing back from the GPU, and so runs inside CUDA graphs (see eval/decision/graphs.py).

The stored forms, by parameter (E experts, O output and I input channels):

    experts_int4      <name> uint8 [E, O, I / 2], two 4-bit codes per byte (element 2j in the low nibble, 2j + 1 in
                      the high one), indices into NF4's 16 levels; <name>_s [E, O, I / G], the scale of each group
    experts_int4_s8   <name>_s uint8 [E, O, I / G], the scales' codes; <name>_s2 [E, O, 2], each row's offset and
                      step, so that a scale is offset + code * step
    linear_q35        weight int8 [O, I]; weight_s [O], each row's scale
    embed_int8        weight int8 [V, H]; weight_s [V], each row's scale

where <name> is gate_up_proj or down_proj, the stacked experts' two weights (as Qwen3.5's, Qwen3.6's and Qwen4's
experts store them).
"""

import functools
import re
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# NF4's 16 levels: the quantiles of a normal distribution, scaled to [-1, 1]
NF4_LEVELS = (-1.0, -0.6961928, -0.5250730, -0.3949175, -0.2844414, -0.1847734, -0.0910500, 0.0,
              0.0795803, 0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.5626170, 0.7229568, 1.0)
EXPERT_WEIGHTS = ("gate_up_proj", "down_proj")
ROUTER_SUFFIXES = ("shared_expert_gate", "mlp.gate")


def dequantize_nf4(packed: torch.Tensor, scales: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """
    The weights of NF4 codes.

    Args:
        packed: The codes, two per byte, of shape [E, O, I / 2].
        scales: The scale of each group of input channels, of shape [E, O, I / G].
        levels: NF4's 16 levels, in the scales' dtype and on their device.

    Returns:
        The weights, of shape [E, O, I], in the scales' dtype.
    """
    low = (packed & 15).long()
    high = (packed >> 4).long()
    codes = torch.stack((low, high), dim=-1).reshape(packed.shape[0], packed.shape[1], packed.shape[2] * 2)
    weights = levels[codes].reshape(scales.shape[0], scales.shape[1], scales.shape[2], -1) * scales.unsqueeze(-1)
    return weights.reshape(packed.shape[0], packed.shape[1], -1)


@functools.lru_cache(maxsize=None)
def _compiled_dequantize_nf4() -> Callable:
    """dequantize_nf4 compiled, once per process, for any shape."""
    return torch.compile(dequantize_nf4, dynamic=True)


_LEVELS: Dict[tuple, torch.Tensor] = {}


def _nf4_levels(like: torch.Tensor) -> torch.Tensor:
    """
    NF4's levels in the dtype and on the device of like, made once for each. The first forward makes them, and a CUDA
    graph records only after warm-up passes, so that no graph records their copy to the GPU.
    """
    key = (like.device, like.dtype)
    if key not in _LEVELS:
        _LEVELS[key] = torch.tensor(NF4_LEVELS, dtype=like.dtype, device=like.device)
    return _LEVELS[key]


def _stored(shape, dtype, like: torch.Tensor) -> nn.Parameter:
    """An empty frozen parameter for a stored form, on like's device, which loading fills."""
    return nn.Parameter(torch.empty(shape, dtype=dtype, device=like.device), requires_grad=False)


def _with_weights(module: nn.Module, method: Callable, expand: Callable) -> Callable:
    """
    Wraps a module's forward so that its stored weights are replaced by their expansion (expand gives them by name)
    while it runs, and restored after.
    """

    @functools.wraps(method)
    def forward(*args, **kwargs):
        parameters = module._parameters
        expanded = expand(module)
        stored = {name: parameters[name] for name in expanded}
        try:
            parameters.update(expanded)
            return method(*args, **kwargs)
        finally:
            parameters.update(stored)

    return forward


def _expand_nf4_experts(module: nn.Module) -> Dict[str, torch.Tensor]:
    """The 16-bit weights of an NF4 experts module, from its codes and scales (experts_int4_s8's decoded ones)."""
    parameters = module._parameters
    scales = {name: _decoded_scales(module, name) for name in EXPERT_WEIGHTS}
    levels = _nf4_levels(scales[EXPERT_WEIGHTS[0]])
    return {name: _compiled_dequantize_nf4()(parameters[name], scales[name], levels) for name in EXPERT_WEIGHTS}


def _decoded_scales(module: nn.Module, name: str) -> torch.Tensor:
    """An NF4 weight's group scales, decoded from their 8-bit codes (experts_int4_s8), or as stored."""
    parameters = module._parameters
    codes = parameters[name + "_s"]
    if name + "_s2" not in parameters:
        return codes
    offset_and_step = parameters[name + "_s2"]
    return (offset_and_step[..., :1] + codes.float() * offset_and_step[..., 1:]).to(torch.bfloat16)


def nf4_experts(backbone: nn.Module, group: Optional[int]) -> int:
    """
    Stores the stacked routed experts' weights of backbone in NF4 (experts_int4, see the module's docstring), and
    returns the number of experts modules changed. A module is changed if it has 3-dimensional gate_up_proj and
    down_proj parameters.

    Args:
        backbone: The decision model's backbone, before its checkpoint loads.
        group: The number of input channels that share a scale, or None or 0 for no change.
    """
    if not group:
        return 0
    group = int(group)
    count = 0
    for module in backbone.modules():
        weight = module._parameters.get("gate_up_proj")
        if not (isinstance(weight, nn.Parameter) and weight.dim() == 3 and "down_proj" in module._parameters):
            continue
        for name in EXPERT_WEIGHTS:
            weight = module._parameters[name]
            experts, outputs, inputs = weight.shape
            module._parameters[name] = _stored((experts, outputs, inputs // 2), torch.uint8, weight)
            module._parameters[name + "_s"] = _stored((experts, outputs, inputs // group), weight.dtype, weight)
        module.forward = _with_weights(module, module.forward, _expand_nf4_experts)
        count += 1
    return count


def nf4_expert_scales_in_8_bits(backbone: nn.Module, enabled: bool) -> int:
    """
    Stores the group scales of backbone's NF4 experts in 8 bits (experts_int4_s8, see the module's docstring), and
    returns the number of experts modules changed. It needs the experts in NF4 (nf4_experts) first.

    Args:
        backbone: The decision model's backbone, before its checkpoint loads.
        enabled: Whether to change them.
    """
    if not enabled:
        return 0
    count = 0
    for module in backbone.modules():
        if "gate_up_proj_s" not in module._parameters:
            continue
        for name in EXPERT_WEIGHTS:
            scales = module._parameters[name + "_s"]
            module._parameters[name + "_s"] = _stored(scales.shape, torch.uint8, scales)
            module._parameters[name + "_s2"] = _stored((*scales.shape[:2], 2), torch.float32, scales)
        count += 1
    if not count:
        raise ValueError("experts_int4_s8 needs NF4 experts (experts_int4), and the backbone has none.")
    return count


def int8_linear_forward(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """The forward of a linear layer whose weight is stored in int8 with a scale per output row (linear_q35)."""
    weight = (linear.weight.to(linear.weight_s.dtype) * linear.weight_s.unsqueeze(1)).to(x.dtype)
    return F.linear(x, weight, linear.bias)


def is_int8_linear(module: nn.Module) -> bool:
    """Whether a module is a linear layer whose weight is stored in int8 (linear_q35)."""
    return isinstance(module, nn.Linear) and "weight_s" in module._parameters and module.weight.dtype == torch.int8


def int8_linears(backbone: nn.Module, spec: Optional[Dict[str, str]]) -> int:
    """
    Stores the weights of backbone's linear layers whose names match a regex of spec in int8 (linear_q35, see the
    module's docstring), and returns the number of layers changed. The routers (names ending in mlp.gate or
    shared_expert_gate) are never changed.

    Args:
        backbone: The decision model's backbone, before its checkpoint loads.
        spec: Each regex, matched against a layer's whole name in backbone, with its format, which must be "int8".
    """
    if not spec:
        return 0
    patterns = [(re.compile(pattern), form) for pattern, form in spec.items()]
    count = 0
    for name, linear in backbone.named_modules():
        if not isinstance(linear, nn.Linear) or name.endswith(ROUTER_SUFFIXES) or "weight_s" in linear._parameters:
            continue
        form = next((form for pattern, form in patterns if pattern.fullmatch(name)), None)
        if form is None:
            continue
        if form != "int8":
            raise ValueError(f"linear_q35 stores linear layers in int8 only, and asks for {form!r} for {name}.")
        weight = linear._parameters["weight"]
        linear._parameters["weight"] = _stored(weight.shape, torch.int8, weight)
        linear._parameters["weight_s"] = _stored(weight.shape[:1], weight.dtype, weight)
        linear.forward = functools.partial(int8_linear_forward, linear)
        count += 1
    return count


def int8_embedding(backbone: nn.Module, enabled: bool) -> int:
    """
    Stores backbone's token embedding in int8 (embed_int8, see the module's docstring), and returns 1 if it did. An
    embedding with an embed_scale (Gemma's) keeps multiplying by it.

    Args:
        backbone: The decision model's backbone, before its checkpoint loads.
        enabled: Whether to change it.
    """
    if not enabled:
        return 0
    embedding = backbone.get_input_embeddings()
    weight = embedding._parameters["weight"]
    embedding._parameters["weight"] = _stored(weight.shape, torch.int8, weight)
    embedding._parameters["weight_s"] = _stored(weight.shape[:1], weight.dtype, weight)

    def forward(input_ids):
        scales = embedding.weight_s
        rows = F.embedding(input_ids, embedding.weight).to(scales.dtype) * scales[input_ids].unsqueeze(-1)
        scale = getattr(embedding, "embed_scale", None)
        return rows * scale.to(scales.dtype) if scale is not None else rows

    embedding.forward = forward
    return 1


def install_quantized_weights(backbone: nn.Module, text_config) -> Dict[str, int]:
    """
    Stores backbone's weights in the forms its config's settings name (see the module's docstring), and returns the
    number of modules each setting changed. It must run before the checkpoint loads.

    Args:
        backbone: The decision model's backbone.
        text_config: The backbone's config.
    """
    return {
        "experts_int4": nf4_experts(backbone, getattr(text_config, "experts_int4", None)),
        "experts_int4_s8": nf4_expert_scales_in_8_bits(backbone, getattr(text_config, "experts_int4_s8", False)),
        "linear_q35": int8_linears(backbone, getattr(text_config, "linear_q35", None)),
        "embed_int8": int8_embedding(backbone, getattr(text_config, "embed_int8", False)),
    }
