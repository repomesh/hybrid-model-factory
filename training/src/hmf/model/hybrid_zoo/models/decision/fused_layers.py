"""
Steps of Qwen4's layers fused into single Triton passes, each turned on by an opt-in setting of the backbone's config
(text_config) and each with the same bits as the PyTorch operations it replaces:

    fused_injection: true             the decoder layer's two stream updates, hyper + h * w, each in one pass
    fused_gated_norm: true            the Gated DeltaNet layers' gated RMS norm in one pass
    gdn_contiguous_inputs: true       the Gated DeltaNet layers' query, key, and value made contiguous in one pass
    router_topk: true                 the experts router's top-k in one pass, from ROUTER_MIN_TOKENS tokens on
    experts_fused_weighted_sum: true  the experts' unsort and weighted sum in one pass
    experts_fused_gate: true          the experts' silu(gate) * up in one pass

Each pass reads its inputs once and writes its output once, where PyTorch writes and reads back an intermediate
tensor for every operation. Each computes every value as those operations do, which takes care in three places.
Triton folds a round trip such as x.to(bfloat16).to(float32) into x, so each bfloat16 rounding that PyTorch makes is
written with integer operations (_round_bf16). A sum gives PyTorch's bits only if it adds in PyTorch's order, which
for the weighted sum of 8 experts is (p0 + p4), (p1 + p5), (p2 + p6), (p3 + p7), then left to right, and for the mean
over 128 values is 32 lanes of 4 consecutive values, which are then halved. And exp, rsqrt, and division are those of
PyTorch's CUDA kernels (libdevice's, with IEEE division), without fused multiply-adds.

Every fused step checks what it takes, which is bfloat16 or float32 inputs on a GPU with Triton, without gradients,
and runs PyTorch's operations otherwise. Several of them rewrite a forward of transformers 5.26's Qwen4, so that they
fit only that version's code, which the tests check bit for bit.
"""

import functools
import inspect
import sys
from typing import Callable, Dict

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:  # pragma: no cover
    triton = None


# The Gated DeltaNet split runs over blocks of this many columns, so each of its tensors' widths must be a multiple
GDN_BLOCK_COLUMNS = 1024
# Calls of fewer tokens keep torch.topk outside a CUDA graph, since there the kernel's launch costs more than it saves
ROUTER_MIN_TOKENS = 1024
# The lines of transformers' Qwen4MoeTextTopKRouter.forward that router_topk reproduces, checked when it installs
_ROUTER_LINES = (
    "router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)",
    "router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)",
    "router_top_value /= router_top_value.sum(dim=-1, keepdim=True)",
    "return router_logits, router_scores, router_indices",
)


if triton is not None:

    @triton.jit
    def _round_bf16(x):
        """Rounds float32 x to the nearest bfloat16, ties to even, and returns it as float32."""
        bits = x.to(tl.uint32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _inject_kernel(HY, H, W, O, shy, sh, sw, so, HC: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
        """Writes one stream's block of hyper + bf16(h * w) for one position."""
        row = tl.program_id(0).to(tl.int64)
        stream = tl.program_id(1)
        columns = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
        keep = columns < D
        w = tl.load(W + row * sw + stream).to(tl.float32)
        h = tl.load(H + row * sh + columns, mask=keep, other=0.0).to(tl.float32)
        at = stream * D + columns
        hyper = tl.load(HY + row * shy + at, mask=keep, other=0.0).to(tl.float32)
        tl.store(O + row * so + at, (hyper + _round_bf16(h * w)).to(tl.bfloat16), mask=keep)

    @triton.jit
    def _halved(s):
        """Adds the second half of each row's values to its first half, as a step of PyTorch's sum over lanes."""
        a, b = tl.split(tl.permute(tl.reshape(s, [s.shape[0], 2, s.shape[1] // 2]), (0, 2, 1)))
        return a + b

    @triton.jit
    def _gated_norm_kernel(x, z, w, out, n, eps, R: tl.constexpr, SIGMOID: tl.constexpr):
        """Writes R rows of 128 of the gated RMS norm, with the mean of the squares summed in PyTorch's order."""
        rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
        columns = tl.arange(0, 128)
        inside = rows[:, None] < n
        values = tl.load(x + rows[:, None] * 128 + columns[None, :], mask=inside, other=0.0).to(tl.float32)
        squares = values * values
        # Element 4t + 2i + j of a row, so that each of the 32 lanes t sums ((x0 + x1) + x2) + x3
        even, odd = tl.split(tl.reshape(squares, [R, 32, 2, 2]))
        e0, e1 = tl.split(even)
        o0, o1 = tl.split(odd)
        lanes = ((e0 + o0) + e1) + o1
        lanes = _halved(_halved(_halved(_halved(lanes))))
        a, b = tl.split(lanes)
        scale = libdevice.rsqrt((a + b) * 0.0078125 + eps)
        normed = _round_bf16(values * scale[:, None])
        normed = _round_bf16(tl.load(w + columns).to(tl.float32)[None, :] * normed)
        gate = tl.load(z + rows[:, None] * 128 + columns[None, :], mask=inside, other=0.0).to(tl.float32)
        if SIGMOID:  # torch.sigmoid, 1 / (1 + exp(-z))
            gate = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-gate))
        else:  # silu, z / (1 + exp(-z))
            gate = libdevice.div_rn(gate, 1.0 + libdevice.exp(-gate))
        tl.store(out + rows[:, None] * 128 + columns[None, :], (normed * gate).to(tl.bfloat16), mask=inside)

    @triton.jit
    def _split3_kernel(x, a, b, c, rows, W, NA, NB, R: tl.constexpr, C: tl.constexpr):
        """Copies one block of R rows and C columns of x into whichever of a, b, and c holds those columns."""
        r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
        columns = tl.program_id(1) * C + tl.arange(0, C)
        inside = r[:, None] < rows
        values = tl.load(x + r[:, None] * W + columns[None, :], mask=inside)
        start = tl.program_id(1) * C
        if start < NA:
            tl.store(a + r[:, None] * NA + columns[None, :], values, mask=inside)
        elif start < NA + NB:
            tl.store(b + r[:, None] * NB + (columns - NA)[None, :], values, mask=inside)
        else:
            tl.store(c + r[:, None] * (W - NA - NB) + (columns - NA - NB)[None, :], values, mask=inside)

    @triton.jit
    def _greater(a, b):
        """torch.topk's descending comparison, in which NaN is above every number."""
        return ((a != a) & (b == b)) | (a > b)

    @triton.jit
    def _router_topk_kernel(x, values, indices, n, G, K: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr):
        """Writes the top K of G values for R rows, in the order torch.topk gives them (see router_topk)."""
        rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
        columns = tl.arange(0, BLOCK)
        inside = (rows[:, None] < n) & (columns[None, :] < G)
        bits = tl.load(x + rows[:, None] * G + columns[None, :], mask=inside, other=0.0).to(tl.uint32, bitcast=True)
        key = bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
        key = tl.where(inside, key, tl.zeros_like(key))
        ks = tl.arange(0, K)
        chosen_index = tl.zeros([R, K], tl.int32)
        chosen_key = tl.zeros([R, K], tl.uint32)
        chosen_bits = tl.zeros([R, K], tl.uint32)
        # The K largest keys, the lowest index first among equal ones
        for j in tl.static_range(K):
            best = tl.max(key, 1)
            at = tl.min(tl.where(key == best[:, None], columns[None, :], BLOCK), 1)
            chosen = columns[None, :] == at[:, None]
            here = ks[None, :] == j
            chosen_index = tl.where(here, at[:, None], chosen_index)
            chosen_key = tl.where(here, best[:, None], chosen_key)
            chosen_bits = tl.where(here, tl.sum(tl.where(chosen, bits, 0), 1)[:, None], chosen_bits)
            key = tl.where(chosen, tl.zeros_like(key), key)
        # torch.topk's gather order, which is the keys above the K-th in index order, then the K-th key's ties
        kth = tl.sum(tl.where(ks[None, :] == K - 1, chosen_key, 0), 1)
        above = chosen_key > kth[:, None]
        before = (chosen_index[:, None, :] < chosen_index[:, :, None]) & (above[:, None, :] == above[:, :, None])
        rank = tl.sum(before.to(tl.int32), 2)
        order = tl.where(above, rank, tl.sum(above.to(tl.int32), 1)[:, None] + rank)
        # torch's 32-slot bitonic sort, with the K chosen values in gather order and the other slots invalid
        s = tl.arange(0, 32)
        match = order[:, None, :] == s[None, :, None]
        slot_index = tl.sum(tl.where(match, chosen_index[:, None, :], 0), 2)
        slot_bits = tl.sum(tl.where(match, chosen_bits[:, None, :], 0), 2).to(tl.uint32)
        slot_valid = tl.zeros([R, 32], tl.int32) + (s[None, :] < K).to(tl.int32)
        # Its compare-and-swap, which swaps if A is greater and valid or B is invalid, and exchanges if that equals
        # the step's direction
        for e in tl.static_range(1, 6):
            for f in tl.static_range(0, e):
                stride = 1 << (e - 1 - f)
                partner = tl.broadcast_to((s ^ stride)[None, :], [R, 32])
                partner_index = tl.gather(slot_index, partner, 1)
                partner_bits = tl.gather(slot_bits, partner, 1)
                partner_valid = tl.gather(slot_valid, partner, 1)
                low = ((s & stride) == 0)[None, :]
                a = tl.where(low, slot_bits, partner_bits).to(tl.float32, bitcast=True)
                b = tl.where(low, partner_bits, slot_bits).to(tl.float32, bitcast=True)
                a_valid = tl.where(low, slot_valid, partner_valid) != 0
                b_valid = tl.where(low, partner_valid, slot_valid) != 0
                swap = (_greater(a, b) & a_valid) | (~b_valid)
                if e < 5:
                    direction = ((s & (1 << e)) != 0)[None, :]
                else:
                    direction = tl.zeros([1, 32], tl.int1)
                exchange = swap == direction
                slot_index = tl.where(exchange, partner_index, slot_index)
                slot_bits = tl.where(exchange, partner_bits, slot_bits)
                slot_valid = tl.where(exchange, partner_valid, slot_valid)
        out = rows[:, None] * K + s[None, :]
        keep = (s[None, :] < K) & (rows[:, None] < n)
        tl.store(indices + out, slot_index.to(tl.int64), mask=keep)
        tl.store(values + out, slot_bits.to(tl.float32, bitcast=True), mask=keep)

    @triton.jit
    def _expert_product(R, W, t, j, H, columns, keep, P, ROUND: tl.constexpr, HAS_P: tl.constexpr):
        """The product of a token's j-th expert row with its routing weight, rounded as PyTorch rounds it."""
        if HAS_P:  # the rows are still sorted by expert, and row t * 8 + j of the unsorted rows is row P[t * 8 + j]
            row = tl.load(P + t * 8 + j)
        else:
            row = t * 8 + j
        product = tl.load(R + row * H + columns, mask=keep, other=0.0).to(tl.float32)
        product = product * tl.load(W + t * 8 + j).to(tl.float32)
        if ROUND:
            product = _round_bf16(product)
        return product

    @triton.jit
    def _weighted_sum_kernel(R, W, O, H, P, ROUND: tl.constexpr, HAS_P: tl.constexpr, BLOCK: tl.constexpr):
        """Writes one block of a token's weighted sum of its 8 expert rows, added in PyTorch's order."""
        t = tl.program_id(0).to(tl.int64)
        columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        keep = columns < H
        p0 = _expert_product(R, W, t, 0, H, columns, keep, P, ROUND, HAS_P)
        p0 += _expert_product(R, W, t, 4, H, columns, keep, P, ROUND, HAS_P)
        p1 = _expert_product(R, W, t, 1, H, columns, keep, P, ROUND, HAS_P)
        p1 += _expert_product(R, W, t, 5, H, columns, keep, P, ROUND, HAS_P)
        p2 = _expert_product(R, W, t, 2, H, columns, keep, P, ROUND, HAS_P)
        p2 += _expert_product(R, W, t, 6, H, columns, keep, P, ROUND, HAS_P)
        p3 = _expert_product(R, W, t, 3, H, columns, keep, P, ROUND, HAS_P)
        p3 += _expert_product(R, W, t, 7, H, columns, keep, P, ROUND, HAS_P)
        tl.store(O + t * H + columns, (((p0 + p1) + p2) + p3).to(tl.bfloat16), mask=keep)

    @triton.jit
    def _gate_kernel(x, out, n, I, R: tl.constexpr, C: tl.constexpr):
        """Writes one block of bf16(silu(gate)) * up from the gate and up halves of the experts' gate_up rows."""
        rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
        columns = tl.program_id(1) * C + tl.arange(0, C)
        inside = (rows[:, None] < n) & (columns[None, :] < I)
        gate = tl.load(x + rows[:, None] * (2 * I) + columns[None, :], mask=inside, other=0.0).to(tl.float32)
        up = tl.load(x + rows[:, None] * (2 * I) + I + columns[None, :], mask=inside, other=0.0).to(tl.float32)
        silu = _round_bf16(libdevice.div_rn(gate, 1.0 + libdevice.exp(-gate)))
        tl.store(out + rows[:, None] * I + columns[None, :], (silu * up).to(tl.bfloat16), mask=inside)


def _needs_gradients(*tensors: torch.Tensor) -> bool:
    return torch.is_grad_enabled() and any(t.requires_grad for t in tensors)


def inject(hyper: torch.Tensor, hidden: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """
    Returns hyper + (hidden.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2), a decoder layer's update of its
    weights.shape[-1] streams, with the same bits, in one pass for bfloat16 inputs on a GPU.
    """
    streams, width = weights.shape[-1], hidden.shape[-1]
    takes = (triton is not None and hyper.is_cuda and hyper.dtype == hidden.dtype == weights.dtype == torch.bfloat16
             and hyper.shape[-1] == streams * width and hyper.shape[:-1] == hidden.shape[:-1])
    if takes:
        hy, h, w = hyper.reshape(-1, streams * width), hidden.reshape(-1, width), weights.reshape(-1, streams)
        if hy.stride(-1) == 1 and h.stride(-1) == 1 and w.stride(-1) == 1:
            out = torch.empty(hy.shape, dtype=torch.bfloat16, device=hy.device)
            if out.numel():
                _inject_kernel[(hy.shape[0], streams, triton.cdiv(width, 1024))](
                    hy, h, w, out, hy.stride(0), h.stride(0), w.stride(0), out.stride(0), HC=streams, D=width,
                    BLOCK=1024,
                )
            return out.view(hyper.shape)
    return hyper + (hidden.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def _forward_with_injection(layer: nn.Module, previous: Callable) -> Callable:
    """
    A Qwen4 decoder layer's forward as transformers 5.26 has it, with inject for its two stream updates. A call that
    needs gradients, has a cache, or does not run in bfloat16 on a GPU runs the previous forward.
    """

    @functools.wraps(previous)
    def forward(hidden_states, position_embeddings, attention_mask=None, conv_mask=None, cache=None,
                ple_input_ids=None, **kwargs):
        if (torch.is_grad_enabled() or cache is not None or kwargs.get("past_key_values") is not None
                or not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16):
            return previous(hidden_states, position_embeddings, attention_mask=attention_mask, conv_mask=conv_mask,
                            cache=cache, ple_input_ids=ple_input_ids, **kwargs)
        if layer.ple is not None:
            hidden_states = hidden_states + layer.ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask,
                                                      **kwargs)
        hidden_states, hyper_input, weights = layer.attn_hyper_connection(hidden_states)
        if layer.layer_type == "linear_attention":
            hidden_states = layer.linear_attn(hidden_states, cache=cache, attention_mask=conv_mask, **kwargs)
        else:
            hidden_states, _ = layer.self_attn(hidden_states, position_embeddings, attention_mask=attention_mask,
                                               cache=cache, **kwargs)
        hidden_states = inject(hyper_input, hidden_states, weights)
        hidden_states, hyper_input, weights = layer.mlp_hyper_connection(hidden_states)
        return inject(hyper_input, layer.mlp(hidden_states), weights)

    forward.fused_injection = True
    return forward


def install_fused_injection(backbone: nn.Module, enabled: bool) -> int:
    """
    Makes backbone's Qwen4 decoder layers update their streams with inject (fused_injection), and returns the number
    of layers changed.
    """
    if not enabled:
        return 0
    parts = ("attn_hyper_connection", "mlp_hyper_connection", "layer_type", "mlp", "ple")
    layers = [module for module in backbone.modules() if all(hasattr(module, name) for name in parts)]
    if not layers:
        raise ValueError("fused_injection needs Qwen4's decoder layers with hyper-connections, and there are none.")
    for module in layers:
        module.forward = _forward_with_injection(module, module.forward)
    return len(layers)


def gated_norm_takes(module: nn.Module, hidden_states: torch.Tensor, gate: torch.Tensor) -> bool:
    """
    Whether gated_norm takes this call of a gated RMS norm, which needs contiguous bfloat16 inputs of width 128 on a
    GPU, a silu or sigmoid gate, and no gradients.
    """
    weight = module.weight
    return (
        triton is not None and hidden_states.is_cuda
        and hidden_states.dtype == gate.dtype == weight.dtype == torch.bfloat16 and hidden_states.shape == gate.shape
        and hidden_states.shape[-1] == weight.numel() == 128 and hidden_states.is_contiguous()
        and gate.is_contiguous() and weight.is_contiguous() and module.activation in ("silu", "swish", "sigmoid")
        and hidden_states.numel() > 0 and not _needs_gradients(hidden_states, gate, weight)
    )


def gated_norm(module: nn.Module, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """
    Returns module(hidden_states, gate) for a Qwen4MoeTextRMSNormGated, with the same bits, in one pass, where its
    forward takes about ten passes over its input.
    """
    rows = hidden_states.numel() // 128
    out = torch.empty_like(hidden_states)
    with torch.cuda.device(hidden_states.device):
        _gated_norm_kernel[(triton.cdiv(rows, 16),)](
            hidden_states, gate, module.weight, out, rows, float(module.variance_epsilon), R=16,
            SIGMOID=module.activation == "sigmoid", num_warps=4, enable_fp_fusion=False,
        )
    return out


def install_fused_gated_norm(backbone: nn.Module, enabled: bool) -> int:
    """
    Makes every gated RMS norm of backbone (Qwen4MoeTextRMSNormGated) run gated_norm where it takes the call
    (fused_gated_norm), and returns the number of norms changed.
    """
    if not enabled:
        return 0
    norms = [module for module in backbone.modules() if type(module).__name__ == "Qwen4MoeTextRMSNormGated"]
    if not norms:
        raise ValueError("fused_gated_norm needs Qwen4's gated norms, and the backbone has none.")
    for module in norms:
        previous = module.forward

        def forward(hidden_states, gate=None, _module=module, _previous=previous):
            if gate is not None and gated_norm_takes(_module, hidden_states, gate):
                return gated_norm(_module, hidden_states, gate)
            return _previous(hidden_states, gate)

        forward.fused_gated_norm = True
        module.forward = forward
    return len(norms)


def split_takes(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """
    Whether split_contiguous takes these tensors, which must be the views that torch.split makes of one contiguous
    [batch, length, width] tensor on a GPU, as the Gated DeltaNet layer makes them, with widths that are multiples of
    GDN_BLOCK_COLUMNS and no gradients.
    """
    if not (triton is not None and query.is_cuda and query.dim() == key.dim() == value.dim() == 4
            and query.dtype == key.dtype == value.dtype):
        return False
    if query.shape[:2] != key.shape[:2] or query.shape[:2] != value.shape[:2] or query.numel() == 0:
        return False
    widths = [query[0, 0].numel(), key[0, 0].numel(), value[0, 0].numel()]
    width, size, length = sum(widths), query.element_size(), query.shape[1]
    for tensor, offset in ((query, 0), (key, widths[0]), (value, widths[0] + widths[1])):
        # The strides of a split view, which matter only for dimensions of more than one element
        expected = (length * width, width, tensor.shape[-1], 1)
        if any(n > 1 and stride != want for n, stride, want in zip(tensor.shape, tensor.stride(), expected)):
            return False
        if tensor.data_ptr() != query.data_ptr() + offset * size:
            return False
    return not _needs_gradients(query, key, value) and all(w % GDN_BLOCK_COLUMNS == 0 for w in widths)


def split_contiguous(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor):
    """Returns query.contiguous(), key.contiguous(), and value.contiguous() for views that split_takes takes."""
    batch, length = query.shape[:2]
    first, second = query[0, 0].numel(), key[0, 0].numel()
    width = first + second + value[0, 0].numel()
    outs = [torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in (query, key, value)]
    rows = batch * length
    base = query.as_strided((rows, width), (width, 1))
    with torch.cuda.device(query.device):
        _split3_kernel[(triton.cdiv(rows, 8), width // GDN_BLOCK_COLUMNS)](
            base, *outs, rows, width, first, second, R=8, C=GDN_BLOCK_COLUMNS, num_warps=4,
        )
    return outs


def install_gdn_contiguous_inputs(backbone: nn.Module, enabled: bool) -> int:
    """
    Makes the delta rule of backbone's Qwen4 Gated DeltaNet layers get its query, key, and value from split_contiguous
    (gdn_contiguous_inputs), and returns the number of layers changed. The layer splits its convolution's output into
    three views, and the chunked delta rule copies each into a contiguous tensor, which takes three strided copies.
    During each layer's forward, its modeling module's delta rule is replaced by one that makes the three tensors in
    one pass, so the rule gets the same values.
    """
    if not enabled:
        return 0
    layers = [module for module in backbone.modules() if type(module).__name__ == "Qwen4MoeTextGatedDeltaNet"]
    if not layers:
        raise ValueError("gdn_contiguous_inputs needs Qwen4's Gated DeltaNet layers, and the backbone has none.")
    module_name, name = type(layers[0]).__module__, "torch_chunk_gated_delta_rule"
    if not hasattr(sys.modules[module_name], name):
        raise ValueError(f"gdn_contiguous_inputs: {module_name} has no {name}.")

    def with_contiguous_inputs(previous: Callable) -> Callable:
        @functools.wraps(previous)
        def forward(*args, **kwargs):
            module = sys.modules[module_name]
            rule = getattr(module, name)

            def contiguous_rule(query, key, value, *more, **options):
                if split_takes(query, key, value):
                    query, key, value = split_contiguous(query, key, value)
                return rule(query, key, value, *more, **options)

            setattr(module, name, contiguous_rule)
            try:
                return previous(*args, **kwargs)
            finally:
                setattr(module, name, rule)

        forward.gdn_contiguous_inputs = True
        return forward

    for layer in layers:
        layer.forward = with_contiguous_inputs(layer.forward)
    return len(layers)


def router_topk_takes(x: torch.Tensor, k: int) -> bool:
    """
    Whether router_topk takes these values, which must be contiguous float32 rows on a GPU, of k (1, 2, 4, 8, or 16)
    to 1,024 columns, without gradients.
    """
    return (triton is not None and x.is_cuda and x.dtype == torch.float32 and x.dim() == 2 and x.is_contiguous()
            and x.numel() > 0 and k in (1, 2, 4, 8, 16) and k <= x.shape[-1] <= 1024 and not _needs_gradients(x))


def router_topk(x: torch.Tensor, k: int):
    """
    Returns torch.topk(x, k, dim=-1) of 2-D x, with the same values and indices in the same order, in one pass where
    router_topk_takes takes them.

    On a GPU, torch.topk ranks values by a radix key of their bits, takes the elements above the k-th key in index
    order, then the k-th key's ties in index order, and for k up to 32 sorts them with a 32-slot bitonic network,
    which is not stable, so equal values come out in the network's order. The kernel makes the same steps, with the
    same network and the same compare-and-swap rule.
    """
    if not router_topk_takes(x, k):
        return torch.topk(x, k, dim=-1)
    n, size = x.shape
    values = torch.empty((n, k), dtype=x.dtype, device=x.device)
    indices = torch.empty((n, k), dtype=torch.int64, device=x.device)
    block = triton.next_power_of_2(size)
    rows = max(1, 4096 // block)
    with torch.cuda.device(x.device):
        _router_topk_kernel[(triton.cdiv(n, rows),)](x, values, indices, n, size, K=k, R=rows, BLOCK=block,
                                                     num_warps=4)
    return values, indices


def install_router_topk(backbone: nn.Module, enabled: bool) -> int:
    """
    Makes backbone's Qwen4 experts routers (Qwen4MoeTextTopKRouter) take their top-k with router_topk (router_topk),
    and returns the number of routers changed. Their forward is rewritten as transformers 5.26 has it, which is
    checked against its source when it installs.
    """
    if not enabled:
        return 0
    routers = [module for module in backbone.modules() if type(module).__name__ == "Qwen4MoeTextTopKRouter"]
    if not routers:
        raise ValueError("router_topk needs Qwen4's top-k routers, and the backbone has none.")
    source = inspect.getsource(type(routers[0]).forward)
    missing = [line for line in _ROUTER_LINES if line not in source]
    if missing:
        raise ValueError(
            f"router_topk: Qwen4MoeTextTopKRouter.forward is not the one it reproduces, without {missing}."
        )

    def forward_of(router: nn.Module) -> Callable:
        def forward(hidden_states):
            hidden_states = hidden_states.reshape(-1, router.hidden_dim)
            router_logits = torch.nn.functional.linear(hidden_states, router.weight)
            router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
            # Inside a CUDA graph, the kernel's launch costs nothing, so it also takes short calls there
            short = router_probs.shape[0] < ROUTER_MIN_TOKENS and not torch.cuda.is_current_stream_capturing()
            if not short and router_topk_takes(router_probs, router.top_k):
                router_top_value, router_indices = router_topk(router_probs, router.top_k)
            else:
                router_top_value, router_indices = torch.topk(router_probs, router.top_k, dim=-1)
            if router.norm_topk_prob:
                router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
            router_top_value = router_top_value.to(router_logits.dtype)
            return router_logits, router_top_value, router_indices

        forward.router_topk = True
        return forward

    for router in routers:
        router.forward = forward_of(router)
    return len(routers)


def weighted_sum(rows, weights, *args, previous=None, perm=None, unsort=None, **kwargs):
    """
    Returns transformers' _weighted_sum(rows, weights), (rows * weights.unsqueeze(-1)).sum(dim=1).to(rows.dtype), with
    the same bits, in one pass for 8 bfloat16 expert rows per token, where the product is written in full and read
    back. Other calls run previous, which is transformers' function.

    With perm, the rows are still in the experts' sorted order, since transformers' unsort of them was left to this
    function, and the kernel reads each row from where the unsort would have taken it.
    """
    takes = (triton is not None and rows.is_cuda and rows.dim() == 3 and rows.shape[1] == 8
             and rows.dtype == torch.bfloat16 and weights.dtype in (torch.float32, torch.bfloat16)
             and tuple(weights.shape) == tuple(rows.shape[:2]) and not args and not kwargs
             and not _needs_gradients(rows, weights))
    if not takes:
        if perm is not None:
            rows = unsort(rows.reshape(-1, rows.shape[-1]), perm).view(rows.shape)
        return previous(rows, weights, *args, **kwargs)
    rows, weights = rows.contiguous(), weights.contiguous()
    tokens, _, hidden = rows.shape
    out = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=rows.device)
    inverse = None
    if perm is not None:  # as transformers' unsort computes it
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(perm.size(0), device=perm.device)
    if out.numel():
        _weighted_sum_kernel[(tokens, triton.cdiv(hidden, 1024))](
            rows, weights, out, hidden, inverse if inverse is not None else weights,
            ROUND=weights.dtype == torch.bfloat16, HAS_P=inverse is not None, BLOCK=1024, enable_fp_fusion=False,
        )
    return out


def install_fused_weighted_sum(backbone: nn.Module, enabled: bool) -> int:
    """
    Makes backbone's stacked experts modules end with weighted_sum (experts_fused_weighted_sum), and returns the number
    of modules changed. During each module's forward, transformers' _weighted_sum is replaced by weighted_sum, and its
    unsort of the rows, which comes right before it, is left to weighted_sum, which saves a pass over the rows.
    """
    if not enabled:
        return 0
    import transformers.integrations.moe  # noqa: F401

    moe = sys.modules["transformers.integrations.moe"]
    if not hasattr(moe, "_weighted_sum"):
        raise ValueError("experts_fused_weighted_sum needs transformers' integrations/moe.py with _weighted_sum.")
    experts = [m for m in backbone.modules() if "gate_up_proj" in m._parameters and "down_proj" in m._parameters]
    if not experts:
        raise ValueError("experts_fused_weighted_sum needs stacked experts, and the backbone has none.")

    def with_fused_sum(previous: Callable) -> Callable:
        @functools.wraps(previous)
        def forward(*args, **kwargs):
            saved_sum, saved_unsort = moe._weighted_sum, getattr(moe, "_unsort", None)
            pending = []

            def deferred_unsort(rows, perm):
                deferrable = (rows.is_cuda and rows.dim() == 2 and rows.dtype == torch.bfloat16 and not pending
                              and not _needs_gradients(rows) and not torch.compiler.is_compiling())
                if not deferrable:
                    return saved_unsort(rows, perm)
                pending.append((rows, perm))
                return rows

            def fused(rows, weights, *more, **options):
                perm = None
                if pending:
                    deferred, perm = pending.pop()
                    if rows.data_ptr() != deferred.data_ptr() or rows.numel() != deferred.numel():
                        raise RuntimeError("experts_fused_weighted_sum: the rows summed are not the deferred unsort's.")
                return weighted_sum(rows, weights, *more, previous=saved_sum, perm=perm, unsort=saved_unsort,
                                    **options)

            moe._weighted_sum = fused
            if saved_unsort is not None:
                moe._unsort = deferred_unsort
            try:
                out = previous(*args, **kwargs)
                if pending:
                    raise RuntimeError(
                        "experts_fused_weighted_sum: an unsort was deferred, but its rows were not summed."
                    )
                return out
            finally:
                moe._weighted_sum = saved_sum
                if saved_unsort is not None:
                    moe._unsort = saved_unsort

        forward.fused_weighted_sum = True
        return forward

    for module in experts:
        module.forward = with_fused_sum(module.forward)
    return len(experts)


def _is_silu(activation) -> bool:
    return isinstance(activation, nn.SiLU) or type(activation).__name__ == "SiLUActivation"


def gate_takes(module: nn.Module, gate_up_out: torch.Tensor) -> bool:
    """
    Whether gate takes this call of an experts module, which needs contiguous bfloat16 rows on a GPU, a silu
    activation, and no gradients.
    """
    return (
        triton is not None and gate_up_out.is_cuda and gate_up_out.dtype == torch.bfloat16 and gate_up_out.dim() == 2
        and gate_up_out.is_contiguous() and gate_up_out.shape[-1] % 2 == 0 and gate_up_out.numel() > 0
        and _is_silu(getattr(module, "act_fn", None)) and not _needs_gradients(gate_up_out)
    )


def gate(gate_up_out: torch.Tensor) -> torch.Tensor:
    """
    Returns silu(gate) * up for gate, up = gate_up_out.chunk(2, dim=-1), as transformers' default gate of the experts
    computes it, with the same bits, in one pass, where the default takes two.
    """
    rows, width = gate_up_out.shape
    half = width // 2
    out = torch.empty((rows, half), dtype=gate_up_out.dtype, device=gate_up_out.device)
    with torch.cuda.device(gate_up_out.device):
        _gate_kernel[(triton.cdiv(rows, 8), triton.cdiv(half, 256))](
            gate_up_out, out, rows, half, R=8, C=256, num_warps=4, enable_fp_fusion=False,
        )
    return out


def install_fused_gate(backbone: nn.Module, enabled: bool) -> int:
    """
    Makes every stacked experts module of backbone whose gate is transformers' default, silu(gate) * up, compute it
    with gate where gate_takes takes the call (experts_fused_gate), and returns the number of modules changed.
    """
    if not enabled:
        return 0
    import transformers.integrations.moe as moe

    experts = [m for m in backbone.modules() if "gate_up_proj" in m._parameters and "down_proj" in m._parameters]
    experts = [m for m in experts if getattr(type(m), "_apply_gate", None) is moe._default_apply_gate]
    if not experts:
        raise ValueError(
            "experts_fused_gate needs stacked experts with transformers' default gate, and there are none."
        )
    for module in experts:
        previous = type(module)._apply_gate

        def apply_gate(gate_up_out, _module=module, _previous=previous):
            if gate_takes(_module, gate_up_out):
                return gate(gate_up_out)
            return _previous(_module, gate_up_out)

        apply_gate.fused_gate = True
        module._apply_gate = apply_gate
    return len(experts)


def install_fused_layers(backbone: nn.Module, text_config) -> Dict[str, int]:
    """
    Installs the fused steps that the backbone's config turns on (see the module's docstring), and returns the number
    of modules each setting changed.
    """
    return {
        "fused_injection": install_fused_injection(backbone, getattr(text_config, "fused_injection", False)),
        "fused_gated_norm": install_fused_gated_norm(backbone, getattr(text_config, "fused_gated_norm", False)),
        "gdn_contiguous_inputs": install_gdn_contiguous_inputs(
            backbone, getattr(text_config, "gdn_contiguous_inputs", False)
        ),
        "router_topk": install_router_topk(backbone, getattr(text_config, "router_topk", False)),
        "experts_fused_weighted_sum": install_fused_weighted_sum(
            backbone, getattr(text_config, "experts_fused_weighted_sum", False)
        ),
        "experts_fused_gate": install_fused_gate(backbone, getattr(text_config, "experts_fused_gate", False)),
    }
