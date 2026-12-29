# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare independent FP64 routing and expert projections via the public API."""

import pytest
import torch

from flag_omni import lightx2v as ops

pytestmark = pytest.mark.ranked_moe


def _inputs(n=17, h=2, e=7, d=37, i=29):
    rng = torch.Generator().manual_seed(293)

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    # Positive storage offset, odd dimensions, and unit-stride violations.
    return (
        rand(n + 1, d, h).bfloat16()[1:].transpose(1, 2),
        rand(h, d, e).transpose(1, 2) / d**0.5,
        rand(h, e) * 0.3,
        (rand(h * e, i * 2, d) / d**0.5).bfloat16(),
        (rand(h * e, d, i) / i**0.5).bfloat16(),
    )


def _routes(x, gate, bias, k, *, score_func, normalize, scale, eps=1e-12):
    # Compute each head's probabilities in float64 before adding selection bias.
    logits = torch.einsum("thd,hed->hte", x.double(), gate.double())
    if score_func == "sigmoid":
        p = 1 / (1 + (-logits).exp())
    else:
        p = (logits - logits.amax(-1, keepdim=True)).exp()
        p /= p.sum(-1, keepdim=True)
    ids = (bias.double()[:, None] + p).argsort(descending=True)[..., :k]
    chosen = torch.take_along_dim(p, ids, dim=2)
    if normalize and k > 1:
        chosen /= chosen.sum(-1, keepdim=True).clamp_min(eps)
    return ids, scale * chosen


def _experts(x, gate, bias, w13, w2, k, **options):
    ids, scores = _routes(x, gate, bias, k, **options)
    out = torch.zeros_like(x, dtype=torch.float64)
    for h in range(x.size(1)):
        for e in range(gate.size(1)):
            rows, choices = (ids[h] == e).nonzero(as_tuple=True)
            j = h * gate.size(1) + e
            projected = x[rows, h].double() @ w13[j].double().T
            g, u = projected.bfloat16().double().unflatten(-1, (-1, 2)).unbind(-1)
            g = g.clamp(max=7.0)
            activation = g / (1 + (-1.702 * g).exp()) * (u.clamp(-7, 7) + 1)
            values = activation.bfloat16().double() @ w2[j].double().T
            out[rows, h] += values.bfloat16().double() * scores[h, rows, choices, None]
    return out.bfloat16()


@pytest.mark.ranked_moe_route
@pytest.mark.parametrize("score", ["softmax", "sigmoid"])
@pytest.mark.parametrize("k,normalize", [(1, True), (2, False), (3, True), (7, True)])
def test_router_contract(k, normalize, score):
    x, gate, bias = _inputs()[:3]
    options = dict(score_func=score, normalize=normalize, scale=1.75)
    ref_ids, expected = _routes(x, gate, bias, k, **options)
    with torch.autocast("cpu"):
        ids, weights = ops.get_op("ranked_moe_route")(x, gate, bias, k, **options)
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    assert ids.is_contiguous() and weights.is_contiguous()
    torch.testing.assert_close(ids.sort().values, ref_ids.sort().values.int())
    torch.testing.assert_close(
        weights.gather(-1, ids.argsort()),
        expected.gather(-1, ref_ids.argsort()).float(),
        atol=3e-7,
        rtol=2e-6,
    )


@pytest.mark.ranked_moe_route
def test_bias_only_for_selection_and_normalization_epsilon():
    x = torch.ones((2, 1, 1), dtype=torch.bfloat16)
    gate = torch.tensor([[[2.0], [-20.0], [-21.0]]])
    bias = torch.tensor([[0.0, 4.0, 3.0]])
    ids, p = ops.ranked_moe_route(x, gate, bias, 2, normalize=True, eps=0.1, scale=2)
    assert torch.equal(ids.sort().values, torch.tensor([[[1, 2], [1, 2]]]))
    expected = torch.tensor([-20.0, -21.0]).sigmoid() * 20
    torch.testing.assert_close(
        p.gather(-1, ids.argsort()), expected.expand_as(p), atol=1e-13, rtol=1e-6
    )
    ids, p = ops.ranked_moe_route(x[:0], gate, bias, 2)
    assert ids.shape == p.shape == (1, 0, 2)


@pytest.mark.parametrize(
    "bad",
    [
        {"topk": 0},
        {"topk": 8},
        {"score_func": "other"},
        {"eps": 0.0},
        {"scale": float("nan")},
        {"normalize": 1},
    ],
)
def test_router_rejects_invalid_options(bad):
    args = _inputs()[:3]
    with pytest.raises(ValueError):
        ops.ranked_moe_route(*args, **{"topk": 2, **bad})


def test_router_rejects_wrong_layout_or_dtype():
    x, gate, bias = _inputs()[:3]
    with pytest.raises(ValueError, match="bias"):
        ops.ranked_moe_route(x, gate, bias.T, 1)
    with pytest.raises(TypeError, match="FP32"):
        ops.ranked_moe_route(x, gate.bfloat16(), bias, 1)
    with pytest.raises(NotImplementedError, match="inference"):
        ops.ranked_moe_route(x, gate.requires_grad_(), bias, 1)


@pytest.mark.ranked_moe_workspace_bytes
@pytest.mark.parametrize("backend", ["mate_grouped", "flagtree"])
def test_workspace_scales_with_tokens_and_guards_admission(backend):
    size = ops.get_op("ranked_moe_workspace_bytes")
    bounds = [
        size(t, 1, 8, 512, 2048, 256, backend=backend)
        for t in (0, 1, 8191, 8192, 8193, 131072)
    ]
    assert bounds == sorted(bounds)
    assert bounds[0] == 0 and 0 < bounds[3] < 2**31 < bounds[-1]
    args = _inputs()
    bound = size(17, 2, 3, 37, 29, 7, backend=backend)
    with pytest.raises(ValueError, match="workspace"):
        ops.ranked_moe(*args, 3, workspace_limit=bound - 1, backend=backend)
    with pytest.raises(NotImplementedError, match="CUDA or MUSA"):
        ops.ranked_moe(*args, 3, workspace_limit=bound, backend=backend)
    with pytest.raises(ValueError, match="dimensions"):
        size(-1, 1, 1, 1, 1, 1)


def test_expert_contract_before_launch():
    x, gate, bias, w13, w2 = _inputs()
    with pytest.raises(ValueError, match="contiguous"):
        ops.ranked_moe(
            x, gate, bias, w13.transpose(1, 2).contiguous().transpose(1, 2), w2, 2
        )
    with pytest.raises(ValueError, match="W13"):
        ops.ranked_moe(x, gate, bias, w13[1:], w2, 2)
    with pytest.raises(TypeError, match="BF16"):
        ops.ranked_moe(x, gate, bias, w13, w2.float(), 2)
    with pytest.raises(ValueError, match="backend"):
        ops.ranked_moe(x, gate, bias, w13, w2, 2, backend="other")


def _check_experts(actual, host, k, options):
    expected = _experts(*host, k, **options)
    assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    # BF16 materialization occurs at three projections, then at the final sum.
    # Use an aggregate bound to avoid relative blow-up at exact cancellation.
    error = torch.linalg.vector_norm(actual.cpu().float() - expected.float())
    assert error <= 2 * torch.finfo(torch.bfloat16).eps * expected.float().norm()


@pytest.mark.parametrize("backend", ["flagtree", "mate_grouped"])
@pytest.mark.parametrize(
    "n,k,score", [(1, 1, "sigmoid"), (33, 3, "softmax"), (129, 4, "sigmoid")]
)
def test_ranked_moe_public_kernel(accelerator, backend, n, k, score, monkeypatch):
    if backend == "mate_grouped" and accelerator.type != "musa":
        pytest.skip("MATE per-token grouped GEMM requires a MUSA accelerator")
    import flag_omni.lightx2v.ops._ranked_experts as kernels

    host = (
        _inputs(n, h=2, e=7, d=128, i=256) if backend == "mate_grouped" else _inputs(n)
    )
    args = tuple(a.to(accelerator) for a in host)
    snapshots = tuple(a.clone() for a in args)
    options = dict(score_func=score, normalize=True, scale=1.25)
    launches = []
    actual_combine = kernels.combine

    def tracked(*args):
        launches.append("flagtree" if len(args) == 3 else "mate_grouped")
        return actual_combine(*args)

    if backend == "mate_grouped":
        from flag_omni.runtime.backend._mthreads.lightx2v import ranked_moe as kernels

    monkeypatch.setattr(kernels, "combine", tracked)
    run = ops.get_op("ranked_moe", device=accelerator)
    actual = run(*args, k, **options, backend=backend)
    _check_experts(actual, host, k, options)
    assert launches == [backend]
    assert all(torch.equal(a, b) for a, b in zip(args, snapshots))
    assert actual.untyped_storage().data_ptr() != args[0].untyped_storage().data_ptr()
    assert (
        run(args[0][:0], *args[1:], k, **options, backend=backend).shape
        == args[0][:0].shape
    )
    assert launches == [backend]


def test_ranked_moe_cuda_graph_refresh(accelerator):
    if accelerator.type != "cuda":
        pytest.skip("This test covers CUDA Graph capture of the portable expert kernel")
    host = _inputs(65, h=1, e=5, d=64, i=128)
    args = tuple(x.to(accelerator) for x in host)
    options = dict(score_func="sigmoid", normalize=True, scale=1.0)
    stream = torch.cuda.Stream(device=accelerator)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            ops.ranked_moe(*args, 2, **options)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = ops.ranked_moe(*args, 2, **options)
    for sign in (-1, 1):
        changed = (host[0] * sign, *host[1:])
        args[0].copy_(changed[0])
        actual.fill_(float("nan"))
        graph.replay()
        _check_experts(actual, changed, 2, options)
