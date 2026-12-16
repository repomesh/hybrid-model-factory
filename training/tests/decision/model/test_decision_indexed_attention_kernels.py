"""
Tests for the Triton kernels of Qwen4's indexed attention beyond its indexers' budget
(models/decision/indexed_attention_kernels.py) and the settings that use them (models/decision/indexed_attention.py),
against the backbone's expressions, at Qwen4's shapes and at lengths from the first past the budget to 64k tokens.
They need a GPU:

    - scores for each prompt alone, which give a batch of one prompt the backbone's bits and the queries in blocks the
      right shape;
    - one GEMM, the fused relu-sum, and the fused product, each with the backbone's bits on every call;
    - the selection's steps after its top-k in one pass, with ties, padding on either side, and masks with gaps;
    - the top-k over filtered candidates, with ties, signed zeros, NaN, too many candidates, and inputs it refuses;
    - attention over the selected keys, against SDPA with the backbone's dense mask in float32, whose bfloat16 error
      the kernel's may exceed by at most 2 times, for the outputs and for the gradients, with padding on either side,
      lengths that are not multiples of the 4-token groups, unsorted selections, strided inputs, no tensor of
      queries by keys, a gradient check in float64, and queries with nothing selected.
"""

import math
import types

import pytest
import torch
import torch.nn.functional as F

from hmf.model.hybrid_zoo.models.decision import indexed_attention, indexed_attention_kernels as kernels
from hmf.model.hybrid_zoo.models.decision.indexed_attention import bidirectional_compression_indices, scores_by_prompt


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a CUDA GPU")


def _backbone_scores(q, k, head_dim=128):
    """The scores as transformers 5.26's Qwen4 indexer computes them."""
    scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))
    return scores.relu().sum(dim=-2) / math.sqrt(head_dim)


def _indexer_inputs(batch, length, seed=0):
    """Indexer queries [B, L, 4, 128] and group keys [B, L // 4, 128] in bfloat16, as Qwen4's indexer makes them."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(batch, length, 4, 128, device="cuda", generator=generator).to(torch.bfloat16)
    k = torch.randn(batch, length // 4, 128, device="cuda", generator=generator).to(torch.bfloat16)
    return q, k


def _counts(lengths, left_padding=True, dtype=torch.long):
    """The cumulative counts of valid tokens that the backbone gives the selection, for padded prompts."""
    total = max(lengths)
    valid = torch.zeros(len(lengths), total, dtype=torch.long, device="cuda")
    for row, n in enumerate(lengths):
        if left_padding:
            valid[row, total - n:] = 1
        else:
            valid[row, :n] = 1
    return F.pad(valid.cumsum(-1), (1, 0)).to(dtype)


# Scores for each prompt alone


@pytest.mark.parametrize("length", [2049, 2052, 4096, 4099, 8192, 16384, 32768, 65536])
def test_one_prompt_scores_and_selection_are_bit_identical(length):
    q, k = _indexer_inputs(1, length, seed=length)
    with torch.no_grad():
        reference = _backbone_scores(q, k)
        scores = scores_by_prompt(q, k, 128)
        assert torch.equal(scores, reference)
        counts = _counts([length])
        selected = bidirectional_compression_indices(scores, counts, 2048, 4)
        assert torch.equal(selected, bidirectional_compression_indices(reference, counts, 2048, 4))


@pytest.mark.parametrize("lengths,total", [([2049, 2049], 2049), ([4096, 3001, 2050], 4096), ([8192, 8000], 8192)])
def test_batch_scores_are_each_prompts_scores_alone(lengths, total):
    q, k = _indexer_inputs(len(lengths), total, seed=total)
    with torch.no_grad():
        scores = scores_by_prompt(q, k, 128)
        for row in range(len(lengths)):
            assert torch.equal(scores[row:row + 1], _backbone_scores(q[row:row + 1], k[row:row + 1]))


@pytest.mark.parametrize("length,query_chunk", [(2049, 1000), (2049, 1024), (16384, 4096), (65536, 16384)])
def test_query_chunks_give_scores_of_the_same_shape(length, query_chunk):
    # Blocks of queries save memory but may differ from the backbone in the last bits, since cuBLAS chooses its
    # kernel by the number of queries in a call
    q, k = _indexer_inputs(1, length, seed=length + 1)
    with torch.no_grad():
        reference = _backbone_scores(q, k)
        scores = scores_by_prompt(q, k, 128, query_chunk)
    assert scores.shape == reference.shape and torch.isfinite(scores).all()
    torch.testing.assert_close(scores, reference, rtol=1e-3, atol=1e-3)


# One GEMM, the fused relu-sum, and the fused product


@pytest.mark.parametrize("length", [2049, 2052, 6150, 8192, 12345, 16387, 65536])
def test_one_gemm_scores_are_bit_identical_on_every_call(length):
    # The first call of a shape computes both products and returns the backbone's, and later calls use one GEMM only
    # where the two matched, so every call gives the backbone's bits, whichever kernel cuBLAS chooses
    q, k = _indexer_inputs(1, length, seed=length + 2)
    with torch.no_grad():
        reference = _backbone_scores(q, k)
        for _ in range(2):
            assert torch.equal(scores_by_prompt(q, k, 128, one_gemm=True), reference)
    assert any(key[0][1] == length for key in indexed_attention._ONE_GEMM_SAME)


@pytest.mark.parametrize("length", [2049, 2052, 4099, 6150, 8192, 16387, 65536])
@pytest.mark.parametrize("one_gemm", [False, True])
def test_fused_sum_scores_are_bit_identical(length, one_gemm):
    q, k = _indexer_inputs(1, length, seed=length + 3)
    with torch.no_grad():
        reference = _backbone_scores(q, k)
        for _ in range(2):  # one_gemm's first and later calls
            assert torch.equal(scores_by_prompt(q, k, 128, one_gemm=one_gemm, fused_sum=True), reference)


@pytest.mark.parametrize("queries,groups", [(37, 9), (2049, 512), (6150, 1537), (16387, 4096), (65536, 16384)])
def test_fused_scores_give_the_relu_sum_of_the_products(queries, groups):
    # Bit for bit with the products of torch.matmul, which cuBLAS runs on the same tensor-core kernel for these shapes
    generator = torch.Generator(device="cuda").manual_seed(queries + groups)
    q = torch.randn(queries, 4, 128, device="cuda", generator=generator)
    k = torch.randn(groups, 128, device="cuda", generator=generator)
    reference = kernels.relu_sum((q.view(-1, 128) @ k.t()).view(1, queries, 4, groups), 128)
    assert kernels.fused_scores_takes(q, k)
    assert torch.equal(kernels.fused_scores(q, k, 128), reference.view(queries, groups))


@pytest.mark.parametrize("length", [4, 2049, 2052, 6150, 8192, 12345, 16387])
def test_fused_product_scores_are_bit_identical_on_every_call(length):
    generator = torch.Generator(device="cuda").manual_seed(length)
    q = torch.randn(1, length, 4, 128, device="cuda", generator=generator)
    k = torch.randn(1, length // 4, 128, device="cuda", generator=generator)
    plain = scores_by_prompt(q, k, 128, one_gemm=True, fused_sum=True)
    for _ in range(2):  # the first call checks the shape, and the second uses the result of the check
        assert torch.equal(scores_by_prompt(q, k, 128, one_gemm=True, fused_sum=True, fused_gemm=True), plain)


# The selection's steps after its top-k


def _positions_reference(groups, top_scores, counts, group_size, budget, include_tail):
    """The steps of bidirectional_compression_indices after its top-k, as it computes them in PyTorch."""
    total = counts[:, -1:].unsqueeze(-1)
    complete_groups = total // group_size
    groups = groups.masked_fill(top_scores == float("-inf"), -1)
    offsets = torch.arange(group_size, device=groups.device)
    indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)
    if include_tail:
        tail = complete_groups * group_size + offsets[:-1]
        tail = tail.masked_fill(tail >= total, -1).expand(*groups.shape[:2], -1)
        indices = torch.cat((indices, tail), dim=-1)
    positions = torch.searchsorted(counts, indices.flatten(1), right=True, out_int32=True).reshape_as(indices)
    return torch.where(indices >= 0, positions - 1 + counts[0, 0], -1)


@pytest.mark.parametrize("lengths", [[2049], [4096], [8195], [5000, 3001, 2049], [2050, 7]])
@pytest.mark.parametrize("left_padding", [False, True])
@pytest.mark.parametrize("include_tail", [True, False])
@pytest.mark.parametrize("budget", [2048, 1002])
@pytest.mark.parametrize("ties", [False, True])
def test_fused_positions_give_the_same_selection(lengths, left_padding, include_tail, budget, ties):
    for dtype in (torch.int64, torch.int32):
        counts = _counts(lengths, left_padding, dtype)
        total = max(lengths)
        generator = torch.Generator(device="cuda").manual_seed(sum(lengths) + budget)
        scores = torch.randn(len(lengths), total, total // 4, device="cuda", generator=generator)
        if ties:
            scores = scores.round().relu()
        plain = bidirectional_compression_indices(scores, counts, budget, 4, include_tail=include_tail)
        fused = bidirectional_compression_indices(scores, counts, budget, 4, include_tail=include_tail,
                                                  fused_positions=True)
        assert fused.dtype == plain.dtype and torch.equal(fused, plain)


@pytest.mark.parametrize("offset", [0, 5])
def test_fused_positions_where_the_mask_has_gaps(offset):
    # The kernel's guesses fail their check where the mask has gaps, and its binary search gives searchsorted's answer
    total = 3000
    valid = torch.ones(3, total, dtype=torch.long, device="cuda")
    valid[0, 100:180] = 0
    valid[1, ::3] = 0
    valid[2, 2500:] = 0
    counts = F.pad(valid.cumsum(-1), (1, 0)) + offset
    generator = torch.Generator(device="cuda").manual_seed(offset)
    scores = torch.randn(3, total, total // 4, device="cuda", generator=generator)
    top_scores, groups = scores.topk(512, dim=-1)
    for tail in (True, False):
        expected = _positions_reference(groups, top_scores, counts, 4, 2048, tail)
        got = kernels.selection_positions(groups, top_scores, counts, 4, 2048, tail)
        assert got.dtype == expected.dtype and torch.equal(got, expected)


def test_fused_positions_fall_back_off_the_gpu():
    counts = _counts([300, 200], left_padding=False).cpu()
    scores = torch.randn(2, 300, 75)
    groups = scores.topk(8, dim=-1).indices
    assert not kernels.selection_positions_takes(groups, scores[..., :8].contiguous(), counts)
    plain = bidirectional_compression_indices(scores, counts, 32, 4)
    assert torch.equal(bidirectional_compression_indices(scores, counts, 32, 4, fused_positions=True), plain)


# The top-k over filtered candidates


def _topk_reference(scores, complete_groups, k):
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    return scores.masked_fill(candidates >= complete_groups, float("-inf")).topk(k, dim=-1)


def _scores_of_kind(kind, shape, generator):
    x = torch.randn(shape, device="cuda", generator=generator)
    if kind == "relu":
        return (x - 1).relu()
    if kind == "ties":
        return x.mul(2).round()
    if kind == "zeros":
        return torch.where(x > 2, x, torch.where(x > 0, 0.0, -0.0))
    if kind == "nan":
        return x.masked_fill(x > 3, float("nan"))
    return x


@pytest.mark.parametrize("size", [4096, 6000, 16384, 32768])
@pytest.mark.parametrize("kind", ["randn", "relu", "ties", "zeros", "nan"])
@pytest.mark.parametrize("k", [512, 1000])
def test_filtered_topk_gives_the_masked_topk(size, kind, k, monkeypatch):
    monkeypatch.setattr(kernels, "FILTER_MIN_GROUPS", 4096)
    generator = torch.Generator(device="cuda").manual_seed(size + k)
    scores = _scores_of_kind(kind, (3, 40, size), generator)
    complete_groups = torch.tensor([size, size - 777, 3 * size // 4], device="cuda").view(3, 1, 1)
    assert kernels.filtered_topk_takes(scores, k) == (size % 8 == 0 and size // 8 >= k)
    values, groups = kernels.filtered_topk(scores, complete_groups, k)
    expected_values, expected_groups = _topk_reference(scores, complete_groups, k)
    assert torch.equal(groups, expected_groups)
    assert torch.equal(values.view(torch.int32), expected_values.view(torch.int32))


def test_filtered_topk_falls_back_with_too_many_candidates_and_off_the_gpu():
    scores = torch.zeros(2, 5, 8192, device="cuda")  # every score ties, so every score is a candidate
    scores[:, :, ::97] = 1.0
    complete_groups = torch.tensor([8192, 5000], device="cuda").view(2, 1, 1)
    values, groups = kernels.filtered_topk(scores, complete_groups, 512)
    expected_values, expected_groups = _topk_reference(scores, complete_groups, 512)
    assert torch.equal(groups, expected_groups) and torch.equal(values, expected_values)
    cpu = scores.cpu()
    assert not kernels.filtered_topk_takes(cpu, 512)
    assert not kernels.filtered_topk_takes(scores[..., :2048].contiguous(), 512)
    expected = _topk_reference(cpu, complete_groups.cpu(), 512)[1]
    assert torch.equal(kernels.filtered_topk(cpu, complete_groups.cpu(), 512)[1], expected)


@pytest.mark.parametrize("lengths", [[16387], [16384, 9000], [20000, 16400]])
@pytest.mark.parametrize("fused_positions", [False, True])
def test_selection_with_filtered_topk_is_the_same(lengths, fused_positions, monkeypatch):
    monkeypatch.setattr(kernels, "FILTER_MIN_GROUPS", 4096)
    counts = _counts(lengths, left_padding=False)
    generator = torch.Generator(device="cuda").manual_seed(max(lengths))
    scores = (torch.randn(len(lengths), 64, max(lengths) // 4, device="cuda", generator=generator) - 0.5).relu()
    plain = bidirectional_compression_indices(scores, counts, 2048, 4, fused_positions=fused_positions)
    filtered = bidirectional_compression_indices(scores, counts, 2048, 4, fused_positions=fused_positions,
                                                 filtered_topk=True)
    assert torch.equal(filtered, plain)


# Attention over the selected keys


HEADS, KV_HEADS, DIM, BUDGET, GROUP = 16, 2, 256, 2048, 4


def _selection(lengths, total, seed=0, left_padding=True, shuffle=False):
    """The indexer's selection, from bidirectional_compression_indices, for prompts of these lengths padded to total."""
    counts = _counts(lengths, left_padding)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.randn(len(lengths), total, total // GROUP, device="cuda", generator=generator)
    indices = bidirectional_compression_indices(scores, counts, BUDGET, GROUP, include_tail=True)
    if shuffle:
        indices = indices[..., torch.randperm(indices.shape[-1], device="cuda", generator=generator)]
    return indices


def _qkv(batch, total, seed=0, dtype=torch.bfloat16, contiguous=False):
    """Queries, keys, and values as Qwen4's attention makes them, [B, L, H, D] transposed to [B, H, L, D]."""
    generator = torch.Generator(device="cuda").manual_seed(seed + 1)
    shapes = [(batch, total, HEADS, DIM), (batch, total, KV_HEADS, DIM), (batch, total, KV_HEADS, DIM)]
    out = [torch.randn(s, device="cuda", generator=generator).to(dtype).transpose(1, 2) for s in shapes]
    return [x.contiguous() for x in out] if contiguous else out


def _masked_sdpa(q, k, v, indices, scale=None):
    """The backbone's path, namely the dense mask of the selection, then SDPA over every key."""
    from transformers.masking_utils import build_attention_mask_from_topk

    config = types.SimpleNamespace(_attn_implementation="sdpa")
    mask = build_attention_mask_from_topk(config, topk_indices=indices, query_states=q, kv_length=k.shape[-2])
    repeats = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)


def _errors(got, masked, reference):
    """The largest errors of the kernel and of bfloat16 masked SDPA against the float32 reference."""
    return (got.float() - reference).abs().max().item(), (masked.float() - reference).abs().max().item()


# Prompt lengths, the padded length, left padding, a shuffled selection, and contiguous inputs
FORWARD_CASES = [
    ([2049], 2049, True, False, False),
    ([2050, 2051], 2051, True, False, False),
    ([2051, 2049, 2050], 2051, False, False, False),
    ([4096, 3001, 2500], 4096, True, False, False),
    ([4093, 4096], 4096, False, True, True),
    ([4099], 4099, True, True, False),
    ([16384, 9999], 16384, True, False, False),
    ([65536], 65536, True, False, False),
]


@pytest.mark.parametrize("lengths,total,left_padding,shuffle,contiguous", FORWARD_CASES)
def test_selected_attention_forward_matches_masked_sdpa(lengths, total, left_padding, shuffle, contiguous):
    indices = _selection(lengths, total, left_padding=left_padding, shuffle=shuffle)
    q, k, v = _qkv(len(lengths), total, contiguous=contiguous)
    assert contiguous or not q.is_contiguous()
    with torch.no_grad():
        reference = _masked_sdpa(q.float(), k.float(), v.float(), indices)
        masked = _masked_sdpa(q, k, v, indices)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        out = kernels.selected_attention(q, k, v, indices)
        torch.cuda.synchronize()
        extra = torch.cuda.max_memory_allocated() - before
        again = kernels.selected_attention(q, k, v, indices)
    error, masked_error = _errors(out, masked, reference)
    assert out.shape == reference.shape and out.dtype == q.dtype and torch.isfinite(out).all()
    assert error <= 2.0 * masked_error
    assert torch.equal(out, again)
    # The output and the log-sum-exp, and no tensor of queries by keys, which would take L * L bytes as a mask alone
    expected = out.numel() * out.element_size() + q.shape[0] * q.shape[1] * total * 4
    assert extra <= expected + 2**24


# Prompt lengths, the padded length, left padding, and a shuffled selection
BACKWARD_CASES = [
    ([2049], 2049, True, False),
    ([2050, 2051], 2051, True, True),
    ([4096, 3001], 4096, False, False),
]


@pytest.mark.parametrize("lengths,total,left_padding,shuffle", BACKWARD_CASES)
def test_selected_attention_backward_matches_masked_sdpa(lengths, total, left_padding, shuffle):
    indices = _selection(lengths, total, seed=3, left_padding=left_padding, shuffle=shuffle)
    q, k, v = _qkv(len(lengths), total, seed=3)
    generator = torch.Generator(device="cuda").manual_seed(7)
    weight = torch.randn(q.shape, device="cuda", generator=generator)

    def gradients(attention, dtype):
        leaves = [x.detach().to(dtype).requires_grad_() for x in (q, k, v)]
        (attention(*leaves, indices).float() * weight).sum().backward()
        return [x.grad.float() for x in leaves]

    reference = gradients(_masked_sdpa, torch.float32)
    masked = gradients(_masked_sdpa, torch.bfloat16)
    got = gradients(kernels.selected_attention, torch.bfloat16)
    for g, m, r in zip(got, masked, reference):
        error, masked_error = _errors(g, m, r)
        assert torch.isfinite(g).all() and error <= 2.0 * masked_error


def _tiny_case(seed=0, length=12, selected=6, unused=2, heads=4, kv_heads=2, dim=16, dtype=torch.float64):
    """Tiny inputs for a gradient check, in which each query selects distinct random positions, some unused (-1)."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(1, heads, length, dim, dtype=dtype, device="cuda", generator=generator)
    k = torch.randn(1, kv_heads, length, dim, dtype=dtype, device="cuda", generator=generator)
    v = torch.randn(1, kv_heads, length, dim, dtype=dtype, device="cuda", generator=generator)
    rows = [torch.randperm(length, device="cuda", generator=generator)[:selected] for _ in range(length)]
    indices = torch.stack(rows)[None]
    indices = torch.cat((indices, torch.full((1, length, unused), -1, device="cuda", dtype=indices.dtype)), -1)
    return q, k, v, indices


def test_selected_attention_in_float64_matches_and_passes_gradcheck():
    q, k, v, indices = _tiny_case()
    assert torch.allclose(kernels.selected_attention(q, k, v, indices), _masked_sdpa(q, k, v, indices),
                          atol=1e-12, rtol=1e-10)
    leaves = [x.clone().requires_grad_() for x in (q, k, v)]
    assert torch.autograd.gradcheck(
        lambda a, b, c: kernels.selected_attention(a, b, c, indices), leaves, eps=1e-6, atol=1e-7, rtol=1e-5
    )


def test_query_with_nothing_selected_gets_zeros():
    q, k, v, indices = _tiny_case(dtype=torch.bfloat16)
    indices[0, 3] = -1
    out = kernels.selected_attention(q, k, v, indices)
    assert torch.isfinite(out).all() and (out[0, :, 3] == 0).all()


def test_selected_attention_refuses_inputs_it_does_not_take():
    q, k, v, indices = _tiny_case(dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        kernels.selected_attention(q, k.float(), v, indices)
    with pytest.raises(ValueError):
        kernels.selected_attention(q, k, v, indices[:, :5])
    with pytest.raises(ValueError):
        kernels.selected_attention(q[..., :12], k[..., :12], v[..., :12], indices)
