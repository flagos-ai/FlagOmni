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

"""Dense GQA numerical gold independent of the FlashAttention providers."""

import sys
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from flag_omni import lightx2v
from flag_omni.runtime import full_attention_dispatch

pytestmark = pytest.mark.full_attention


def _tensors(device, nt=17, nk=33, h=8, g=1, d=128):
    gen = torch.Generator().manual_seed(191)

    def sample(rows, heads):
        # Nonzero storage offset and a gap between token rows.
        data = torch.randn((rows + 1, heads + 1, d), generator=gen)
        return data.to(device, torch.bfloat16)[1:, :heads]

    return sample(nt, h), sample(nk, g), sample(nk, g)


def _gold(q, k, v, sinks, nq, nk, scale):
    """CPU FP64, with an extra softmax column for the zero-valued key."""
    gold = torch.zeros(q.shape, dtype=torch.float64)
    q, k, v = [t.cpu().double().transpose(0, 1) for t in (q, k, v)]
    group = q.shape[0] // k.shape[0]
    k, v = [t[:, :nk].repeat_interleave(group, 0) for t in (k, v)]
    score = (q[:, :nq] @ k.transpose(1, 2)) * scale
    lse = score.logsumexp(-1)
    if sinks is not None:
        column = sinks.cpu().double().view(-1, 1, 1).expand(-1, nq, 1)
        # A single +inf sink has probability one. Softmax would subtract
        # inf from itself, so represent its limiting row as [-inf, ..., 0].
        dominant = torch.isposinf(column)
        score = score.masked_fill(dominant, -torch.inf)
        score = torch.cat((score, column.masked_fill(dominant, 0.0)), dim=-1)
    gold[:nq] = (score.softmax(-1)[..., :nk] @ v).transpose(0, 1)
    return gold, lse.T


def _check(actual, expected, nq):
    assert actual.dtype == torch.bfloat16
    assert actual.shape == expected.shape
    actual = actual.cpu().double()
    assert actual[nq:].count_nonzero() == 0
    # BF16 PV and the additional sink multiplication each round separately.
    # Also bound the total relative error so small activations are not ignored.
    torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.015)
    assert (actual - expected).norm() <= 0.008 * expected.norm()


def test_device_selection_is_lazy_and_does_not_accept_cuda_aliases(monkeypatch):
    q, k, v = _tensors("cpu")
    with pytest.raises(NotImplementedError, match="Hopper"):
        lightx2v.full_attention(q, k, v)
    monkeypatch.setattr(full_attention_dispatch, "is_nvidia_sm90", lambda _: False)
    with pytest.raises(NotImplementedError, match="Hopper"):
        full_attention_dispatch.full_attention_backend(torch.device("cuda"), 128)


@pytest.mark.parametrize(
    "bad,error",
    [
        (dict(q_used=-1), ValueError),
        (dict(q_used=18), ValueError),
        (dict(q_used=True), TypeError),
        (dict(kv_used=34), ValueError),
        (dict(kv_used=-1, q_used=0), ValueError),
        (dict(kv_used=0), ValueError),
        (dict(causal=True), ValueError),
        (dict(scale=float("nan")), ValueError),
        (dict(scale=float("inf")), ValueError),
        (dict(scale=0), ValueError),
        (dict(sinks=torch.ones(1, 8)), ValueError),
        (dict(sinks=torch.ones(8, dtype=torch.int32)), TypeError),
    ],
)
def test_invalid_prefix_scale_or_sink_fails_before_dispatch(bad, error):
    with pytest.raises(error):
        lightx2v.full_attention(*_tensors("cpu"), **bad)


def test_invalid_qkv_before_dispatch():
    q, k, v = _tensors("cpu")
    with pytest.raises(ValueError, match="THD"):
        lightx2v.full_attention(q[:, :, ::2], k, v)
    with pytest.raises(ValueError, match="THD"):
        lightx2v.full_attention(q.unsqueeze(0), k, v)
    with pytest.raises(ValueError, match="shapes"):
        lightx2v.full_attention(q, k, v[1:])
    with pytest.raises(TypeError, match="BF16"):
        lightx2v.full_attention(q, k.float(), v)
    with pytest.raises(ValueError, match="GQA"):
        lightx2v.full_attention(*_tensors("cpu", g=3))
    with pytest.raises(ValueError, match="common device"):
        lightx2v.full_attention(q, k, v.to("meta"))
    with pytest.raises(NotImplementedError, match="inference"):
        lightx2v.full_attention(q.requires_grad_(), k, v)


@pytest.mark.parametrize("layout", ["BHT", "HT", "TH"])
def test_mate_offsets_and_lse_layout_on_cpu(monkeypatch, layout):
    from flag_omni.runtime.backend._mthreads.lightx2v.full_attention import attention

    q, k, v = _tensors("cpu")
    lse = torch.arange(q.shape[0] * q.shape[1], dtype=torch.float32).view(q.shape[:2])

    def varlen(x, y, z, **params):
        assert all(t.is_contiguous() for t in (x, y, z))
        for key, size in (("q", 17), ("k", 33)):
            offsets = params[f"cu_seqlens_{key}"]
            assert offsets.dtype == torch.int32
            assert offsets.tolist() == [0, size]
            assert params[f"max_seqlen_{key}"] == size
        assert params["return_softmax_lse"] and not params["causal"]
        assert params["softmax_scale"] == 0.25
        return x.clone(), {"BHT": lse.T[None], "HT": lse.T, "TH": lse}[layout]

    monkeypatch.setitem(
        sys.modules,
        "mate.mha_interface",
        SimpleNamespace(flash_attn_varlen_func=varlen),
    )
    out, actual_lse = attention(q, k, v, 0.25)
    assert torch.equal(out, q) and torch.equal(actual_lse, lse)


@pytest.mark.parametrize(
    "nq,nk,h,g,sink_dtype",
    [
        (1, 1, 8, 1, torch.float32),
        (8, 17, 8, 1, torch.bfloat16),
        (31, 63, 4, 4, None),
        (129, 257, 8, 2, torch.float32),
        (127, 255, 8, 1, torch.float32),
    ],
)
def test_full_attention_against_gold(
    accelerator, monkeypatch, nq, nk, h, g, sink_dtype
):
    op = lightx2v.get_op("full_attention", device=accelerator)
    q, k, v = _tensors(accelerator, nq + 3, nk + 2, h, g)
    sinks = None
    if sink_dtype:
        sinks = torch.linspace(-4, 8, h, dtype=sink_dtype).to(accelerator)
    baseline = tuple(x.clone() for x in (q, k, v))
    hits = []
    provider = full_attention_dispatch.full_attention_backend(accelerator, q.shape[-1])
    vendor = "_nvidia" if accelerator.type == "cuda" else "_mthreads"
    assert vendor in provider.__module__

    def measured(*args):
        out, lse = provider(*args)
        hits.append(lse)
        return out, lse

    monkeypatch.setattr(import_module(provider.__module__), "attention", measured)
    actual = op(q, k, v, sinks=sinks, q_used=nq, kv_used=nk, scale=0.0625)
    expected, lse = _gold(q, k, v, sinks, nq, nk, 0.0625)
    assert len(hits) == 1
    assert hits[0].dtype == torch.float32
    torch.testing.assert_close(hits[0].cpu().double(), lse, atol=2e-5, rtol=1e-5)
    _check(actual, expected, nq)
    for tensor, saved in zip((q, k, v), baseline):
        assert torch.equal(tensor, saved)
        assert (
            tensor.untyped_storage().data_ptr() != actual.untyped_storage().data_ptr()
        )


def test_gold_sink_limits_on_cpu():
    q, k, v = _tensors("cpu")
    sinks = torch.tensor([float("-inf"), float("inf")] * 4)
    gold, _ = _gold(q, k, v, sinks, len(q), len(k), 128**-0.5)
    plain, _ = _gold(q, k, v, None, len(q), len(k), 128**-0.5)
    assert torch.isfinite(gold).all()
    assert gold[:, 1::2].count_nonzero() == 0
    torch.testing.assert_close(gold[:, ::2], plain[:, ::2])


def test_empty_queries_and_sink_limits(accelerator):
    q, k, v = _tensors(accelerator)
    for blank in (q[:0], q):
        result = lightx2v.full_attention(blank, k[:0], v[:0], q_used=0)
        assert result.shape == blank.shape
        assert result.count_nonzero() == 0
    sinks = torch.tensor([float("-inf"), float("inf")] * 4, device=accelerator)
    out = lightx2v.full_attention(q, k, v, sinks=sinks)
    expected, _ = _gold(q, k, v, sinks, len(q), len(k), 128**-0.5)
    _check(out, expected, len(q))
    assert out[:, 1::2].count_nonzero() == 0


@pytest.mark.parametrize("fault", ["execution", "lse shape", "lse dtype", "out dtype"])
def test_provider_failure_is_terminal(monkeypatch, fault):
    from contextlib import nullcontext

    monkeypatch.setattr(torch.cpu, "device", nullcontext, raising=False)
    api = import_module("flag_omni.lightx2v.ops.full_attention")
    calls = []

    def broken(q, k, v, scale):
        calls.append(scale)
        if fault == "execution":
            raise RuntimeError("injected")
        lse = q.new_zeros(q.shape[:2], dtype=torch.float32)
        if fault == "lse shape":
            return q.clone(), lse.T
        if fault == "lse dtype":
            return q.clone(), lse.bfloat16()
        return q.float(), lse

    monkeypatch.setattr(api, "full_attention_backend", lambda device, dim: broken)
    with pytest.raises(RuntimeError, match="injected|LSE|output"):
        lightx2v.full_attention(*_tensors("cpu"))
    assert len(calls) == 1


def test_cuda_graph_replay_uses_new_values(accelerator):
    if accelerator.type != "cuda":
        pytest.skip("The MATE deployment uses eager attention")
    q, k, v = _tensors(accelerator)
    sinks = torch.zeros(8, device=accelerator)

    def apply():
        return lightx2v.full_attention(q, k, v, sinks=sinks, q_used=15, kv_used=30)

    stream = torch.cuda.Stream(device=accelerator)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            apply()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = apply()
    for value in (-1.0, 2.0):
        q.neg_()
        sinks.fill_(value)
        out.fill_(float("nan"))
        graph.replay()
        expected, _ = _gold(q, k, v, sinks, 15, 30, 128**-0.5)
        _check(out, expected, 15)
