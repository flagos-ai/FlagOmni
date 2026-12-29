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

"""Public mHC contracts with independent, host-free FP64 oracles."""

import pytest
import torch

from flag_omni import lightx2v as ops


def _inputs(t=7, s=4, d=63, m=3, n=3, device="cpu"):
    gen = torch.Generator().manual_seed(31)
    c = s * (2 + s)
    rand = lambda *size: torch.randn(*size, generator=gen)
    # Strided token views with nonzero storage offsets.
    x = rand(t + 1, d, s).bfloat16().to(device)[1:].transpose(1, 2)
    ids = (torch.arange(t * 2) // 4 % 3).to(device)[1::2]
    return (
        x,
        (rand(s * d, m * c) * 0.003).to(device).T,
        (rand(c) * 0.1).to(device),
        1e-6,
        (1 + rand(n * d) * 0.02).to(device),
        1e-5,
        ids,
        m,
        n,
    )


def _pre_gold(x, proj, bias, eps, w, eps2, ids, m, n):
    t, s, d = x.shape
    ids = ids.cpu().long()
    x = x.cpu().double()
    flat = x.flatten(1)
    unit = flat / (flat.square().mean(1, keepdim=True) + eps).sqrt()
    proj = proj.cpu().double().reshape(m, -1, s * d)
    # Project each token with its own group's weight. No tiled routing here.
    logits = (
        torch.stack([proj[int(ids[i]) if m > 1 else 0] @ unit[i] for i in range(t)])
        + bias.cpu().double()
    )
    gate = logits[:, :s].sigmoid().bfloat16().double()
    mixed = (x * gate[:, :, None]).sum(1).bfloat16().double()
    unit = mixed / (mixed.square().mean(1, keepdim=True) + eps2).sqrt()
    weight = w.cpu().double().reshape(n, d)
    y = unit * (weight[ids] if n > 1 else weight)
    return y.bfloat16(), logits[:, s : 2 * s], logits[:, 2 * s :].reshape(t, s, s)


def _mix_gold(x, block, post, res, iters, eps):
    gate = (2 * post.cpu().double().sigmoid()).bfloat16().double()
    matrix = res.cpu().double().softmax(-1) + eps
    for _ in range(iters):
        matrix /= matrix.sum(-2, keepdim=True) + eps
        matrix /= matrix.sum(-1, keepdim=True) + eps
    return (
        torch.bmm(matrix.bfloat16().double(), x.cpu().double())
        + gate[:, :, None] * block.cpu().double()[:, None, :]
    ).bfloat16()


def _compare(actual, gold):
    for value, expected in zip(actual, gold, strict=True):
        value = value.cpu()
        assert value.shape == expected.shape
        if expected.dtype == torch.bfloat16:
            assert value.dtype == torch.bfloat16
            # One BF16 relative spacing, including the intermediate roundings.
            err = (value.double() - expected.double()).square().mean().sqrt()
            scale = expected.double().square().mean().sqrt().clamp_min(1e-20)
            assert err / scale < 0.008
        else:
            assert value.dtype == torch.float32
            torch.testing.assert_close(value.double(), expected, atol=1e-5, rtol=5e-5)


@pytest.mark.mhc_pre_norm
@pytest.mark.parametrize(
    "idx,bad,message",
    [
        (0, torch.empty(7, 4, 63), "BF16 streams"),
        (1, torch.empty(24, 256), "projection"),
        (2, torch.empty(3, 24), "shared"),
        (3, 0.0, "eps"),
        (4, torch.empty(189).bfloat16(), "FP32"),
        (5, float("nan"), "out_norm_eps"),
        (6, torch.zeros(7), "modality IDs"),
        (7, -1, "counts"),
        (8, 2, "output norm"),
    ],
)
def test_pre_contract(idx, bad, message):
    args = list(_inputs())
    args[idx] = bad
    with pytest.raises((ValueError, TypeError), match=message):
        ops.get_op("mhc_pre_norm")(*args)


@pytest.mark.mhc_residual_mix
@pytest.mark.parametrize(
    "idx,bad,message",
    [
        (1, torch.empty(7, 63), "BF16 block"),
        (2, torch.empty(7, 4, dtype=torch.bfloat16), "FP32"),
        (3, torch.empty(7, 16), "residual logits"),
        (4, -1, "sinkhorn_iters"),
        (5, float("inf"), "eps"),
    ],
)
def test_mix_contract(idx, bad, message):
    x = _inputs()[0]
    args = [x, x[:, 0], torch.zeros(7, 4), torch.zeros(7, 4, 4), 20, 1e-12]
    args[idx] = bad
    with pytest.raises((ValueError, TypeError), match=message):
        ops.get_op("mhc_residual_mix")(*args)


@pytest.mark.mhc_pre_norm
@pytest.mark.parametrize(
    "t,s,d,m,n",
    [
        (1, 4, 64, 1, 1),
        (7, 3, 63, 1, 3),
        (11, 4, 64, 3, 1),
        (19, 4, 65, 3, 3),
        (5, 4, 64, 3, 3),
        (17, 4, 6144, 3, 3),
        (2049, 4, 64, 3, 3),
    ],
)
def test_pre_norm(accelerator, t, s, d, m, n):
    args = _inputs(t, s, d, m, n, accelerator)
    original = args[0].clone()
    actual = ops.get_op("mhc_pre_norm", device=accelerator)(*args)
    assert len({a.untyped_storage().data_ptr() for a in (*actual, *args[:3])}) == 6
    assert all(a.is_contiguous() for a in actual)
    _compare(actual, _pre_gold(*args))
    assert all(torch.equal(a, b) for a, b in zip(actual, ops.mhc_pre_norm(*args)))
    assert torch.equal(original, args[0])


@pytest.mark.mhc_residual_mix
@pytest.mark.parametrize(
    "t,iters",
    [
        (1, 0),
        (2047, 1),
        (2048, 20),
        (2049, 20),
        (4097, 20),
    ],
)
def test_mix(accelerator, t, iters):
    x = _inputs(t, device=accelerator)[0]
    gen = torch.Generator().manual_seed(70)
    block = torch.randn(t, 63, generator=gen).bfloat16().to(accelerator)
    post = torch.randn(t, 8, generator=gen).to(accelerator)[:, ::2]
    res = torch.randn(t, 4, 4, generator=gen).to(accelerator).transpose(1, 2)
    args = (x, block, post, res, iters, 1e-12)
    before = x.clone()
    actual = ops.get_op("mhc_residual_mix", device=accelerator)(*args, inplace=True)
    assert torch.equal(actual, ops.mhc_residual_mix(*args))
    assert torch.equal(before, x)
    assert actual.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    _compare((actual,), (_mix_gold(*args),))


@pytest.mark.mhc_pre_norm
@pytest.mark.mhc_residual_mix
def test_zero_inputs_and_empty_rows(accelerator):
    for t in [0, 7]:
        args = _inputs(t, device=accelerator)
        x = args[0].zero_()
        y, p, r = ops.mhc_pre_norm(*args)
        assert [a.shape for a in (y, p, r)] == [(t, 63), (t, 4), (t, 4, 4)]
        assert torch.equal(y, torch.zeros_like(y))
        assert torch.equal(ops.mhc_residual_mix(x, y, p, r, 20, 1e-12), x)


@pytest.mark.mhc_pre_norm
@pytest.mark.mhc_residual_mix
def test_graph_refresh(accelerator):
    if accelerator.type != "cuda":
        pytest.skip("This capture harness uses torch.cuda.CUDAGraph")
    args = _inputs(31, device=accelerator)
    x, ids = args[0], args[6]

    def run():
        y, p, r = ops.mhc_pre_norm(*args)
        return y, p, r, ops.mhc_residual_mix(x, y, p, r, 20, 1e-12, inplace=True)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        outputs = run()
    for sign in (-1, 1):
        x.mul_(sign * 0.75)
        ids.add_(1).remainder_(3)
        for out in outputs:
            out.fill_(float("nan"))
        graph.replay()
        y, p, r = _pre_gold(*args)
        _compare(outputs, (y, p, r, _mix_gold(x, y, p, r, 20, 1e-12)))


@pytest.mark.mhc_pre_norm
@pytest.mark.mhc_residual_mix
def test_bf16_materialization(accelerator):
    # This exact case distinguishes skipping any one of the four casts
    # (pre-gate, mixed input, post-gate or Sinkhorn matrix).
    x = (torch.arange(64).reshape(1, 4, 16) * 7 % 23 - 11).bfloat16()
    bias = (torch.arange(24) * 9 % 31 - 15).float() / 8
    ids = torch.zeros(1, dtype=torch.int32)
    args = (x, torch.zeros(24, 64), bias, 1e-6, torch.ones(16), 1e-5, ids, 1, 1)
    y, post, res = _pre_gold(*args)
    expected = _mix_gold(x, y, post, res, 20, 1e-12)
    inputs = [v.to(accelerator) if torch.is_tensor(v) else v for v in args]
    actual = ops.mhc_pre_norm(*inputs)
    assert torch.equal(actual[0].cpu(), y)
    mixed = ops.mhc_residual_mix(inputs[0], *actual, 20, 1e-12, inplace=True)
    assert torch.equal(mixed.cpu(), expected)
