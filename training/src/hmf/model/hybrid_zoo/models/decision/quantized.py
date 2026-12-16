"""
Weights that a decision model's checkpoint stores in 4 or 8 bits, which the model expands to 16 bits as it runs them.
Each is turned on by a setting of the backbone's config (text_config), and every setting is off unless set:

    experts_int4: G             the routed experts' stacked weights in NF4, with one scale per G input channels
    experts_int4_s8: true       those scales in 8 bits, with an offset and a step per output row (with experts_int4)
    experts_nf4_fused: {...}    the NF4 experts run by fused Triton kernels in calls of at most max_pairs token-expert
                                pairs (see quantized_moe_kernels.py), and expanded as below in larger calls (with
                                experts_int4)
    experts_nf4_w4a16: {...}    the NF4 experts run by a grouped product that expands their weights in registers, in
                                calls of at most max_pairs token-expert pairs (see quantized_moe_kernels.py), which
                                changes their answers by rounding only (with experts_int4)
    experts_nf4_expand_kernel: true
                                the NF4 experts expanded in one Triton kernel on a GPU (see quantized_kernels.py),
                                with the same bits as in PyTorch (with experts_int4)
    dequant_kernel: triton      the same, under another name
    linear_q35: {regex: int8}   weight-only int8 for the linear layers whose names match a regex, with one scale per
                                output row (the routers are never changed). On a GPU, the weights expand in one
                                Triton kernel (see quantized_kernels.py) with the same bits as in PyTorch, so the
                                linear_q35_deq8 setting, which asks for that kernel, is ignored
    embed_int8: true            the token embedding in int8, with one scale per row
    linear_fp8_sel: [...]       the decoder layers' attention and MLP projections that the list names, as
                                "i" (every projection of layer i) or "i.name" (one of them), in FP8 with one scale
                                per output row, multiplied in FP8 with their inputs (see fp8_forward)
    linear_int4: G              every one of those projections that linear_fp8_sel leaves, in NF4 with one scale
                                per G input channels
    linear_int4_s8: a8          those scales in 8 bits, with an offset and a step per output row, or with u8, a
                                step only, stored the same way (with linear_int4)
    linear_fp8: true            every one of those projections that no other setting stores, in FP8, multiplied in
                                FP8 as with linear_fp8_sel
    linear_fp8_share: true      the projections that share an input (q, k, and v, or gate and up) convert it to FP8
                                once, with the same bits
    linear_int4_fp8: true       the NF4 projections expanded to FP8 in one Triton kernel on a GPU (see
                                quantized_kernels.py), and multiplied in FP8 as with linear_fp8_sel (with linear_int4)
    linear_rot: B               the inputs of the decoder layers' q, k, v, gate, up, and down projections, and of o
                                on full-attention layers, rotated in blocks of B (see rotate), for checkpoints whose
                                weights were rotated the other way, so that the products are unchanged
    linear_rot_kernel: triton   the rotated inputs of FP8 projections converted to FP8 in one Triton kernel on a GPU
                                (see quantized_kernels.py), with linear_rot and linear_fp8_share

A config with linear_rot may also give rot_fold_vo, which records how its weights were rotated and changes nothing
here.

Each setting replaces the parameters it covers by their stored form before the checkpoint loads, so that loading
fills them, and changes the forward of their module. Most expand their weights first, then run the module's own
computation on the expanded weights, which live only during that forward. They are expanded in plain PyTorch, except
for int8 linear layers on a GPU, and NF4 experts on a GPU with experts_nf4_expand_kernel, which expand in one Triton
kernel. FP8 projections instead multiply their FP8 weights with their inputs converted to FP8, and so do NF4
projections with linear_int4_fp8, whose weights expand to FP8 with one scale per output row. That scale is the row's
largest weight magnitude in bfloat16 divided by 448, rounded to bfloat16, and the first forward computes it from the
weight in bfloat16. None of them reads anything back from the GPU, so all of them run inside CUDA graphs (see
eval/decision/graphs.py), after a first forward outside the graph.

The stored forms, by parameter (E experts, O output and I input channels):

    experts_int4      <name> uint8 [E, O, I / 2], two 4-bit codes per byte (element 2j in the low nibble, 2j + 1 in
                      the high one), indices into NF4's 16 levels; <name>_s [E, O, I / G], the scale of each group
    experts_int4_s8   <name>_s uint8 [E, O, I / G], the scales' codes; <name>_s2 [E, O, 2], each row's offset and
                      step, so that a scale is offset + code * step
    linear_q35        weight int8 [O, I]; weight_s [O], each row's scale
    linear_fp8        weight uint8 [O, I], the bits of float8 e4m3 codes, kept as uint8 so that loading never casts
                      them; weight_s [O], each row's scale (linear_fp8_sel too)
    linear_int4       weight uint8 [O, I / 2], codes as experts_int4's; weight_s [O, I / G], the scale of each group
    linear_int4_s8    weight_s uint8 [O, I / G], the scales' codes; weight_s2 int32 [O, 2], the float32 bits of each
                      row's offset and step, so that a scale is offset + code * step in float32
    linear_rot        rot_d bfloat16 [I], the signs of the rotation of each rotated projection's input, added to its
                      weight's stored form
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


def _nf4_levels(like: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """
    NF4's levels in dtype (by default like's) and on the device of like, made once for each. The first forward makes
    them, and a CUDA graph records only after warm-up passes, so that no graph records their copy to the GPU.
    """
    key = (like.device, dtype or like.dtype)
    if key not in _LEVELS:
        _LEVELS[key] = torch.tensor(NF4_LEVELS, dtype=key[1], device=like.device)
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
    expand = _compiled_dequantize_nf4()
    if getattr(module, "nf4_expand_kernel", False):
        from .quantized_kernels import expand_nf4, nf4_takes

        if all(nf4_takes(parameters[name], scales[name]) for name in EXPERT_WEIGHTS):
            expand = expand_nf4
    return {name: expand(parameters[name], scales[name], levels) for name in EXPERT_WEIGHTS}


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


# The kernel settings of experts_nf4_fused, by their long names and their short ones
FUSED_SETTINGS = {"BM": "block_m", "BN": "block_n", "BN2": "block_n_down", "nw": "num_warps", "ns": "num_stages",
                  "nw2": "num_warps_down", "ns2": "num_stages_down"}


def _fused_or_expanded(module: nn.Module, method: Callable, max_pairs: int, kernel: Dict[str, int]) -> Callable:
    """
    Wraps an NF4 experts module's forward so that a call the fused kernels can take runs them, and any other call
    runs the module's forward, which expands the weights.
    """
    from . import quantized_moe_kernels

    @functools.wraps(method)
    def forward(hidden_states, top_k_index, top_k_weights):
        fits = top_k_index.numel() <= max_pairs and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
        if fits and not (torch.is_grad_enabled() and hidden_states.requires_grad):
            parameters = module._parameters
            return quantized_moe_kernels.nf4_moe_fused(
                hidden_states, top_k_index, top_k_weights, parameters["gate_up_proj"], parameters["gate_up_proj_s"],
                parameters["down_proj"], parameters["down_proj_s"], parameters.get("gate_up_proj_s2"),
                parameters.get("down_proj_s2"), **kernel,
            )
        return method(hidden_states, top_k_index, top_k_weights)

    forward.fused_nf4_experts = True
    return forward


def fused_nf4_experts(backbone: nn.Module, spec) -> int:
    """
    Makes backbone's NF4 experts run the fused kernels of quantized_moe_kernels.py in small calls (experts_nf4_fused,
    see the module's docstring), and returns the number of experts modules changed. It needs the experts in NF4
    (nf4_experts) first. A call runs the kernels when it has at most max_pairs token-expert pairs, runs on a GPU in
    bfloat16, and needs no gradients; any other call expands the weights.

    Args:
        backbone: The decision model's backbone.
        spec: True, or a dict with max_pairs (4,096 by default, at most 8,192) and the kernels' tile and launch
            settings (block_m, block_n, block_n_down, num_warps, num_stages, num_warps_down, num_stages_down, or
            their short names BM, BN, BN2, nw, ns, nw2, ns2), or None or empty for no change.
    """
    if not spec:
        return 0
    from .quantized_moe_kernels import MAX_PAIRS, check_shapes

    settings = dict(spec) if isinstance(spec, dict) else {}
    max_pairs = int(settings.pop("max_pairs", 4096))
    if not 0 < max_pairs <= MAX_PAIRS:
        raise ValueError(f"experts_nf4_fused: max_pairs must be between 1 and {MAX_PAIRS}, got {max_pairs}.")
    kernel = {FUSED_SETTINGS.get(name, name): int(value) for name, value in settings.items()}
    unknown = set(kernel) - set(FUSED_SETTINGS.values())
    if unknown:
        raise ValueError(f"experts_nf4_fused: unknown settings {sorted(unknown)}.")
    count = 0
    for module in backbone.modules():
        parameters = module._parameters
        if "gate_up_proj_s" not in parameters:
            continue
        _, intermediate2, half_hidden = parameters["gate_up_proj"].shape
        hidden = 2 * half_hidden
        check_shapes(hidden, intermediate2 // 2, hidden // parameters["gate_up_proj_s"].shape[2],
                     kernel.get("block_n", 64), kernel.get("block_n_down", 128))
        module.forward = _fused_or_expanded(module, module.forward, max_pairs, kernel)
        count += 1
    if not count:
        raise ValueError("experts_nf4_fused needs NF4 experts (experts_int4), and the backbone has none.")
    return count


def _triton_available() -> bool:
    """Whether Triton can run kernels on this machine's GPU."""
    from torch.utils._triton import has_triton

    return has_triton()


def _expands_in_one_kernel(codes: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> bool:
    """
    Whether quantized_kernels.expand_int8 gives this layer's expanded weight with the same bits as PyTorch, which it
    does on a GPU with Triton, for a bfloat16 weight from scales in bfloat16 or float32 (see quantized_kernels.py).
    """
    return (codes.is_cuda and dtype == torch.bfloat16 and scales.dtype in (torch.bfloat16, torch.float32)
            and _triton_available())


def expand_int8_weight(linear: nn.Linear, dtype: torch.dtype) -> torch.Tensor:
    """
    The weight of a linear layer stored in int8 with a scale per output row (linear_q35), expanded to dtype as
    bf16(code * row scale). It expands in one Triton kernel when that gives the same bits as PyTorch, and in PyTorch
    otherwise.
    """
    codes, scales = linear.weight, linear.weight_s
    if _expands_in_one_kernel(codes, scales, dtype):
        from .quantized_kernels import expand_int8

        return expand_int8(codes, scales)
    return (codes.to(scales.dtype) * scales.unsqueeze(1)).to(dtype)


def int8_linear_forward(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """
    The forward of a linear layer whose weight is stored in int8 with a scale per output row (linear_q35), which
    expands the weight to the input's dtype (expand_int8_weight).
    """
    return F.linear(x, expand_int8_weight(linear, x.dtype), linear.bias)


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


W4A16_SETTINGS = {"BM": "block_m", "BN": "block_n", "BN2": "block_n_down", "BK": "block_k", "nw": "num_warps",
                  "ns": "num_stages", "nw2": "num_warps_down", "ns2": "num_stages_down"}


def _w4a16_or_previous(module: nn.Module, method: Callable, max_pairs: int, kernel: Dict[str, int]) -> Callable:
    """
    Wraps an NF4 experts module's forward so that a call of at most max_pairs token-expert pairs, on a GPU in
    bfloat16 without gradients, runs quantized_moe_kernels.nf4_moe_w4a16, and any other call runs the previous
    forward.
    """
    from . import quantized_moe_kernels

    @functools.wraps(method)
    def forward(hidden_states, top_k_index, top_k_weights):
        fits = top_k_index.numel() <= max_pairs and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
        if fits and not (torch.is_grad_enabled() and hidden_states.requires_grad):
            parameters = module._parameters
            return quantized_moe_kernels.nf4_moe_w4a16(
                hidden_states, top_k_index, top_k_weights, parameters["gate_up_proj"], parameters["gate_up_proj_s"],
                parameters["down_proj"], parameters["down_proj_s"], parameters.get("gate_up_proj_s2"),
                parameters.get("down_proj_s2"), **kernel,
            )
        return method(hidden_states, top_k_index, top_k_weights)

    forward.w4a16_nf4_experts = True
    return forward


def w4a16_nf4_experts(backbone: nn.Module, spec) -> int:
    """
    Makes backbone's NF4 experts run quantized_moe_kernels.nf4_moe_w4a16 (experts_nf4_w4a16) for calls of at most
    max_pairs token-expert pairs, and returns the number of experts modules changed. Larger calls run as before,
    with the fused kernels of experts_nf4_fused or the expansion. It needs the experts in NF4 (nf4_experts) first.

    Args:
        backbone: The decision model's backbone.
        spec: True, or a dict with max_pairs (32,768 by default) and the kernels' settings, block_m, block_n,
            block_n_down, block_k (64 by default), num_warps, num_stages, num_warps_down, and num_stages_down, or
            their short names in W4A16_SETTINGS, or None or empty for no change.
    """
    if not spec:
        return 0
    settings = dict(spec) if isinstance(spec, dict) else {}
    max_pairs = int(settings.pop("max_pairs", 32768))
    kernel = {"block_k": 64, **{W4A16_SETTINGS.get(name, name): int(value) for name, value in settings.items()}}
    unknown = set(kernel) - set(W4A16_SETTINGS.values())
    if unknown:
        raise ValueError(f"experts_nf4_w4a16: unknown settings {sorted(unknown)}.")
    count = 0
    for module in backbone.modules():
        parameters = module._parameters
        if "gate_up_proj_s" not in parameters:
            continue
        _, intermediate2, half_hidden = parameters["gate_up_proj"].shape
        hidden, intermediate = 2 * half_hidden, intermediate2 // 2
        group = hidden // parameters["gate_up_proj_s"].shape[2]
        block_k = kernel["block_k"]
        misfit = (hidden % block_k or intermediate % block_k or block_k % group or hidden % 512
                  or intermediate % kernel.get("block_n", 64) or hidden % kernel.get("block_n_down", 64))
        if misfit:
            raise ValueError(f"experts_nf4_w4a16: the tiles do not fit experts of hidden size {hidden}, "
                             f"intermediate size {intermediate}, and group {group}.")
        module.forward = _w4a16_or_previous(module, module.forward, max_pairs, kernel)
        count += 1
    if not count:
        raise ValueError("experts_nf4_w4a16 needs NF4 experts (experts_int4), and the backbone has none.")
    return count


def nf4_expand_kernel(backbone: nn.Module, enabled: bool, dequant_kernel: Optional[str] = None) -> int:
    """
    Makes backbone's NF4 experts expand their weights with quantized_kernels.expand_nf4 (experts_nf4_expand_kernel, or
    dequant_kernel: triton), which gives the same bits as the PyTorch expansion, and returns the number of experts
    modules changed.

    Args:
        backbone: The decision model's backbone, after its experts are stored in NF4 (nf4_experts).
        enabled: Whether to use the kernel (experts_nf4_expand_kernel), which needs NF4 experts.
        dequant_kernel: "triton", the setting's other name, to use the kernel for whatever NF4 experts the backbone
            has, or None.
    """
    if dequant_kernel not in (None, "triton"):
        raise ValueError(f"dequant_kernel must be triton, got {dequant_kernel!r}.")
    if not enabled and dequant_kernel is None:
        return 0
    modules = [module for module in backbone.modules() if "gate_up_proj_s" in module._parameters]
    if enabled and not modules:
        raise ValueError("experts_nf4_expand_kernel needs NF4 experts (experts_int4), and the backbone has none.")
    for module in modules:
        module.nf4_expand_kernel = True
    return len(modules)


DENSE_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FP8_MAX = 448.0  # the largest float8 e4m3 value


def dense_projections(backbone: nn.Module):
    """Yields each decoder layer's attention and MLP projections, as (layer index, name, linear layer), in order."""
    for index, layer in enumerate(getattr(backbone, "layers", [])):
        for parent in (getattr(layer, "self_attn", None), getattr(layer, "mlp", None)):
            for name in DENSE_PROJECTIONS:
                linear = getattr(parent, name, None) if parent is not None else None
                if isinstance(linear, nn.Linear):
                    yield index, name, linear


def fp8_quantize_rows(x: torch.Tensor):
    """
    The float8 e4m3 codes of x, one scale per row (per token), and the scales, which are float32 of shape [M, 1],
    each the row's largest magnitude divided by FP8_MAX, at least 1e-12.
    """
    scales = (x.abs().amax(-1, keepdim=True).float() / FP8_MAX).clamp_min(1e-12)
    return (x.float() / scales).to(torch.float8_e4m3fn), scales


def _compiled_fp8_quantize_rows() -> Callable:
    """fp8_quantize_rows compiled, once per process, for any shape."""
    return torch.compile(fp8_quantize_rows, dynamic=True)


class SharedFP8Input:
    """
    The last input that a model's FP8 projections converted to FP8, with its codes and scales, so that the
    projections that share an input (q, k, and v, or gate and up) convert it once (linear_fp8_share). An input is
    recognized as the same tensor at the same version, so a changed one is converted again. One slot serves the
    whole model, since the projections that share an input run one after another.
    """

    def __init__(self):
        self.last = None

    def get(self, x: torch.Tensor):
        last = self.last
        return last[2] if last is not None and last[0] is x and last[1] == x._version else None

    def put(self, x: torch.Tensor, value) -> None:
        self.last = (x, x._version, value)


def fp8_input(linear: nn.Module, x: torch.Tensor):
    """The float8 codes and scales of a projection's input x, as rows, converted once if the input is shared."""
    shared = getattr(linear, "fp8_shared_input", None)
    value = shared.get(x) if shared is not None else None
    if value is None:
        value = _compiled_fp8_quantize_rows()(x.reshape(-1, x.shape[-1]))
        if shared is not None:
            shared.put(x, value)
    return value


def _fp8_product(linear: nn.Linear, x: torch.Tensor, weight: torch.Tensor, row_scales: torch.Tensor) -> torch.Tensor:
    """
    x times a projection's FP8 weight [O, I], with x converted to FP8 per token, multiplied by torch._scaled_mm with
    both rows' scales (row_scales float32 of shape [1, O]), into x's dtype, plus the projection's bias.
    """
    shape = x.shape
    codes, scales = fp8_input(linear, x)
    y = torch._scaled_mm(codes, weight.t(), scale_a=scales, scale_b=row_scales, out_dtype=x.dtype)
    if linear.bias is not None:
        y = y + linear.bias
    return y.reshape(*shape[:-1], y.shape[-1])


def fp8_forward(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """The forward of a projection stored in FP8 (linear_fp8, linear_fp8_sel), multiplied in FP8 (_fp8_product)."""
    return _fp8_product(linear, x, linear.weight.view(torch.float8_e4m3fn), linear.weight_s.float().view(1, -1))


def _store_in_fp8(linear: nn.Linear) -> None:
    """Replaces a projection's weight by its FP8 form, which loading fills, and makes it run fp8_forward."""
    weight = linear._parameters["weight"]
    linear._parameters["weight"] = _stored(weight.shape, torch.uint8, weight)
    linear._parameters["weight_s"] = _stored(weight.shape[:1], weight.dtype, weight)
    linear.forward = functools.partial(fp8_forward, linear)


def fp8_selected_linears(backbone: nn.Module, selection) -> int:
    """
    Stores in FP8 the projections of backbone's decoder layers that selection names (linear_fp8_sel, see the module's
    docstring), and returns their number. It runs before any other setting of the decoder layers' projections, which
    then leave these projections as they are.
    """
    if not selection:
        return 0
    layers, single = set(), set()
    for entry in selection:
        index, _, name = str(entry).partition(".")
        if not index.isdigit() or (name and name not in DENSE_PROJECTIONS):
            raise ValueError(f"linear_fp8_sel: {entry!r} is not a layer index, or a layer index and a projection.")
        if name:
            single.add((int(index), name))
        else:
            layers.add(int(index))
    count = 0
    for index, name, linear in dense_projections(backbone):
        if (index in layers or (index, name) in single) and "weight_s" not in linear._parameters:
            _store_in_fp8(linear)
            count += 1
    return count


def fp8_linears(backbone: nn.Module, enabled: bool) -> int:
    """
    Stores in FP8 every projection of backbone's decoder layers that no other setting has stored (linear_fp8), and
    returns their number.
    """
    if not enabled:
        return 0
    count = 0
    for _, _, linear in dense_projections(backbone):
        if "weight_s" not in linear._parameters:
            _store_in_fp8(linear)
            count += 1
    return count


def fp8_shared_inputs(backbone: nn.Module, enabled: bool) -> int:
    """
    Makes the projections of backbone's decoder layers convert a shared input to FP8 once (linear_fp8_share), with
    one SharedFP8Input for the model, and returns the number of projections given it.
    """
    if not enabled:
        return 0
    shared = SharedFP8Input()
    count = 0
    for _, _, linear in dense_projections(backbone):
        linear.fp8_shared_input = shared
        count += 1
    return count


NF4_EXPANSION_ROWS = 2048  # rows per step of the expansion that decodes 8-bit scales


def is_nf4_linear(module: nn.Module) -> bool:
    """Whether a module is a projection whose weight is stored in NF4 (linear_int4)."""
    if not isinstance(module, nn.Linear):
        return False
    weight, scales = module._parameters.get("weight"), module._parameters.get("weight_s")
    return (weight is not None and scales is not None and weight.dtype == torch.uint8 and scales.dim() == 2
            and weight.shape[1] * 2 == module.in_features)


def _nf4_linear_rows(linear: nn.Linear, start: int, stop: int) -> torch.Tensor:
    """
    Rows start to stop of an NF4 projection's weight in bfloat16, each weight bf16(level * scale) from float32 levels
    and the scales in float32, which 8-bit scales (linear_int4_s8) give as offset + code * step computed in float64.
    """
    scales = linear.weight_s[start:stop]
    if "weight_s2" in linear._parameters:
        offset_and_step = linear.weight_s2[start:stop].view(torch.float32).double()
        scales = (offset_and_step[:, :1] + scales.double() * offset_and_step[:, 1:]).float()
    packed = linear.weight[start:stop]
    weights = dequantize_nf4(packed.unsqueeze(0), scales.unsqueeze(0), _nf4_levels(packed, torch.float32))[0]
    return weights.to(torch.bfloat16)


def nf4_linear_weight(linear: nn.Linear) -> torch.Tensor:
    """
    An NF4 projection's weight, expanded for its forward without FP8: in the scales' dtype from levels in that dtype
    (compiled), or with 8-bit scales, in bfloat16 by _nf4_linear_rows, NF4_EXPANSION_ROWS rows at a time.
    """
    if "weight_s2" not in linear._parameters:
        packed, scales = linear.weight, linear.weight_s
        return _compiled_dequantize_nf4()(packed.unsqueeze(0), scales.unsqueeze(0), _nf4_levels(scales))[0]
    rows = linear.weight.shape[0]
    out = torch.empty(rows, linear.in_features, dtype=torch.bfloat16, device=linear.weight.device)
    for start in range(0, rows, NF4_EXPANSION_ROWS):
        out[start:start + NF4_EXPANSION_ROWS] = _nf4_linear_rows(linear, start, start + NF4_EXPANSION_ROWS)
    return out


def nf4_linear_forward(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """The forward of an NF4 projection (linear_int4), which expands its weight (nf4_linear_weight)."""
    return F.linear(x, nf4_linear_weight(linear).to(x.dtype), linear.bias)


def nf4_fp8_row_scales(linear: nn.Linear):
    """
    An NF4 projection's FP8 row scales (linear_int4_fp8, see the module's docstring), as float32 of shape [1, O], and
    their inverses, of shape [O]. The first call computes them from the weight in bfloat16 (_nf4_linear_rows), and
    later calls reuse them.
    """
    scales = getattr(linear, "fp8_row_scales", None)
    if scales is None:
        rows = linear.weight.shape[0]
        largest = torch.cat([_nf4_linear_rows(linear, start, start + NF4_EXPANSION_ROWS).float().abs().amax(1)
                             for start in range(0, rows, NF4_EXPANSION_ROWS)])
        rounded = (largest / FP8_MAX).clamp_min(1e-12).to(torch.bfloat16).float()
        scales = linear.fp8_row_scales = (rounded.view(1, -1).contiguous(), 1.0 / rounded)
    return scales


def nf4_fp8_forward(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """
    The forward of an NF4 projection multiplied in FP8 (linear_int4_fp8), whose weight expands to FP8 codes with one
    scale per output row (quantized_kernels.nf4_to_fp8), multiplied in FP8 (_fp8_product).
    """
    from .quantized_kernels import nf4_to_fp8

    row_scales, inverses = nf4_fp8_row_scales(linear)
    offset_and_step = linear.weight_s2.view(torch.float32) if "weight_s2" in linear._parameters else None
    weight = nf4_to_fp8(linear.weight, linear.weight_s, _nf4_levels(linear.weight, torch.float32), inverses,
                        offset_and_step)
    return _fp8_product(linear, x, weight, row_scales)


def nf4_linears(backbone: nn.Module, group: Optional[int]) -> int:
    """
    Stores in NF4 every projection of backbone's decoder layers that no earlier setting has stored (linear_int4, see
    the module's docstring), and returns their number.

    Args:
        backbone: The decision model's backbone, before its checkpoint loads.
        group: The number of input channels that share a scale, which must be even and divide each projection's
            inputs, or None or 0 for no change.
    """
    if not group:
        return 0
    group = int(group)
    count = 0
    for index, name, linear in dense_projections(backbone):
        if "weight_s" in linear._parameters:
            continue
        weight = linear._parameters["weight"]
        outputs, inputs = weight.shape
        if group % 2 or inputs % group:
            raise ValueError(f"linear_int4: a group of {group} does not fit layer {index}'s {name} of {inputs} inputs.")
        linear._parameters["weight"] = _stored((outputs, inputs // 2), torch.uint8, weight)
        linear._parameters["weight_s"] = _stored((outputs, inputs // group), weight.dtype, weight)
        linear.forward = functools.partial(nf4_linear_forward, linear)
        count += 1
    return count


def nf4_linear_scales_in_8_bits(backbone: nn.Module, form: Optional[str]) -> int:
    """
    Stores the group scales of backbone's NF4 projections in 8 bits (linear_int4_s8, see the module's docstring), and
    returns the number of projections changed. It needs the projections in NF4 (nf4_linears) first.

    Args:
        backbone: The decision model's backbone, before its checkpoint loads.
        form: "a8" (an offset and a step per row) or "u8" (offset 0), stored the same way, or None for no change.
    """
    if not form:
        return 0
    if form not in ("a8", "u8"):
        raise ValueError(f"linear_int4_s8 must be a8 or u8, got {form!r}.")
    count = 0
    for _, _, linear in dense_projections(backbone):
        if not is_nf4_linear(linear):
            continue
        scales = linear._parameters["weight_s"]
        linear._parameters["weight_s"] = _stored(scales.shape, torch.uint8, scales)
        linear._parameters["weight_s2"] = _stored((scales.shape[0], 2), torch.int32, scales)
        count += 1
    if not count:
        raise ValueError("linear_int4_s8 needs NF4 projections (linear_int4), and the backbone has none.")
    return count


def nf4_linears_in_fp8(backbone: nn.Module, enabled: bool) -> int:
    """
    Makes backbone's NF4 projections multiply in FP8 (linear_int4_fp8, see nf4_fp8_forward), and returns their
    number. It needs the projections in NF4 (nf4_linears) first, and a GPU with Triton to run.
    """
    if not enabled:
        return 0
    count = 0
    for _, _, linear in dense_projections(backbone):
        if is_nf4_linear(linear):
            linear.forward = functools.partial(nf4_fp8_forward, linear)
            count += 1
    if not count:
        raise ValueError("linear_int4_fp8 needs NF4 projections (linear_int4), and the backbone has none.")
    return count


_HADAMARD: Dict[tuple, torch.Tensor] = {}


def hadamard(block: int, like: torch.Tensor) -> torch.Tensor:
    """
    The normalized Hadamard matrix of size block (Sylvester's, symmetric and orthogonal), in like's dtype and on its
    device, made once for each.
    """
    key = (block, like.device, like.dtype)
    if key not in _HADAMARD:
        matrix = torch.ones(1, 1, dtype=torch.float64)
        while matrix.shape[0] < block:
            matrix = torch.cat([torch.cat([matrix, matrix], 1), torch.cat([matrix, -matrix], 1)], 0)
        _HADAMARD[key] = (matrix / float(block) ** 0.5).to(device=like.device, dtype=like.dtype)
    return _HADAMARD[key]


def rotate(x: torch.Tensor, signs: torch.Tensor, block: int) -> torch.Tensor:
    """
    x rotated (linear_rot): x times signs, then each block of block inputs times the normalized Hadamard matrix of
    that size, in x's dtype. A checkpoint stores each rotated projection's weight W as W diag(signs) H, so that it
    gives W x for the rotated input, since H is its own inverse.
    """
    shape = x.shape
    rotated = (x * signs.to(x.dtype)).reshape(-1, shape[-1] // block, block) @ hadamard(block, x)
    return rotated.reshape(shape)


class SharedRotation:
    """
    The last input that a model's rotated projections rotated, with its rotation, so that the projections of one
    group (q, k, and v, or gate and up), which share an input and store the same signs, rotate it once. An input is
    recognized as the same tensor at the same version, for the same group.
    """

    def __init__(self):
        self.last = None

    def get(self, x: torch.Tensor, group):
        last = self.last
        return last[3] if last is not None and last[0] is x and last[1] == x._version and last[2] == group else None

    def put(self, x: torch.Tensor, group, rotated: torch.Tensor) -> None:
        self.last = (x, x._version, group, rotated)


# The rotated projections of a decoder layer, by group: the attention's q, k, and v, its o on full-attention layers
# only, the MLP's gate and up, and its down
ROTATION_GROUPS = (("qkv", "self_attn", ("q_proj", "k_proj", "v_proj")), ("o", "self_attn", ("o_proj",)),
                   ("gate_up", "mlp", ("gate_proj", "up_proj")), ("down", "mlp", ("down_proj",)))


def rotated_forward(linear: nn.Linear, forward: Callable, x: torch.Tensor) -> torch.Tensor:
    """
    The forward of a rotated projection (linear_rot), which runs its previous forward on its rotated input, rotated
    once per group (SharedRotation). With linear_rot_kernel, an FP8 projection with a shared FP8 input instead puts
    the codes of its rotated input in that slot under the input itself (quantized_kernels.rotate_to_fp8), so that its
    previous forward finds them.
    """
    shared = getattr(linear, "fp8_shared_input", None)
    if linear.rotation_kernel and shared is not None and x.is_cuda and x.dtype == torch.bfloat16:
        if shared.get(x) is None:
            from .quantized_kernels import rotate_to_fp8

            shared.put(x, rotate_to_fp8(x.reshape(-1, x.shape[-1]), linear.rot_d, hadamard(linear.rotation_block, x)))
        return forward(x)
    rotated = linear.rotation_slot.get(x, linear.rotation_group)
    if rotated is None:
        rotated = rotate(x, linear.rot_d, linear.rotation_block)
        linear.rotation_slot.put(x, linear.rotation_group, rotated)
    return forward(rotated)


def _multiplies_in_fp8(linear: nn.Linear) -> bool:
    """Whether a projection's forward multiplies in FP8 (linear_fp8, linear_fp8_sel, or linear_int4_fp8)."""
    return getattr(linear.forward, "func", None) in (fp8_forward, nf4_fp8_forward)


def rotated_inputs(backbone: nn.Module, block: Optional[int], kernel: Optional[str] = None) -> int:
    """
    Rotates the inputs of backbone's projections in ROTATION_GROUPS (linear_rot, see rotate), adding each one's signs
    (rot_d, which loading fills), and returns the number of projections changed. It runs after every other setting of
    the projections, whose forwards it wraps.

    Args:
        backbone: The decision model's backbone, before its checkpoint loads.
        block: The size of the rotation's blocks, a power of 2 that divides each rotated projection's inputs, or None
            or 0 for no change.
        kernel: "triton" to convert the rotated inputs of FP8 projections to FP8 in one kernel (linear_rot_kernel),
            which needs shared FP8 inputs (linear_fp8_share), or None.
    """
    if kernel not in (None, "triton"):
        raise ValueError(f"linear_rot_kernel must be triton, got {kernel!r}.")
    if not block:
        if kernel:
            raise ValueError("linear_rot_kernel needs rotated inputs (linear_rot).")
        return 0
    block = int(block)
    if block < 1 or block & (block - 1):
        raise ValueError(f"linear_rot must be a power of 2, got {block}.")
    slot = SharedRotation()
    count = in_fp8_count = 0
    for index, layer in enumerate(getattr(backbone, "layers", [])):
        for group, parent_name, names in ROTATION_GROUPS:
            parent = getattr(layer, parent_name, None)
            if parent is None or (group == "o" and getattr(parent, "is_sliding", True)):
                continue
            for name in names:
                linear = getattr(parent, name, None)
                if not isinstance(linear, nn.Linear):
                    continue
                if linear.in_features % block:
                    raise ValueError(f"linear_rot: blocks of {block} do not fit layer {index}'s {name} of "
                                     f"{linear.in_features} inputs.")
                in_fp8 = _multiplies_in_fp8(linear)
                if kernel and in_fp8 and getattr(linear, "fp8_shared_input", None) is None:
                    raise ValueError("linear_rot_kernel needs shared FP8 inputs (linear_fp8_share).")
                weight = linear._parameters["weight"]
                linear.register_parameter("rot_d", nn.Parameter(
                    torch.ones(linear.in_features, dtype=torch.bfloat16, device=weight.device), requires_grad=False))
                linear.rotation_block, linear.rotation_group, linear.rotation_slot = block, (index, group), slot
                linear.rotation_kernel = bool(kernel) and in_fp8
                linear.forward = functools.partial(rotated_forward, linear, linear.forward)
                count += 1
                in_fp8_count += in_fp8
    if kernel and not in_fp8_count:
        raise ValueError("linear_rot_kernel needs rotated projections that multiply in FP8, and the backbone has none.")
    return count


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
        "experts_nf4_fused": fused_nf4_experts(backbone, getattr(text_config, "experts_nf4_fused", None)),
        "experts_nf4_w4a16": w4a16_nf4_experts(backbone, getattr(text_config, "experts_nf4_w4a16", None)),
        "experts_nf4_expand_kernel": nf4_expand_kernel(
            backbone, getattr(text_config, "experts_nf4_expand_kernel", False),
            getattr(text_config, "dequant_kernel", None),
        ),
        "linear_q35": int8_linears(backbone, getattr(text_config, "linear_q35", None)),
        "linear_fp8_sel": fp8_selected_linears(backbone, getattr(text_config, "linear_fp8_sel", None)),
        "linear_int4": nf4_linears(backbone, getattr(text_config, "linear_int4", None)),
        "linear_int4_s8": nf4_linear_scales_in_8_bits(backbone, getattr(text_config, "linear_int4_s8", None)),
        "linear_fp8": fp8_linears(backbone, getattr(text_config, "linear_fp8", False)),
        "linear_fp8_share": fp8_shared_inputs(backbone, getattr(text_config, "linear_fp8_share", False)),
        "linear_int4_fp8": nf4_linears_in_fp8(backbone, getattr(text_config, "linear_int4_fp8", False)),
        "linear_rot": rotated_inputs(backbone, getattr(text_config, "linear_rot", None),
                                     getattr(text_config, "linear_rot_kernel", None)),
        "embed_int8": int8_embedding(backbone, getattr(text_config, "embed_int8", False)),
    }
