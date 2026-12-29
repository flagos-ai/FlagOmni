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

"""Compare portable mHC against the eager FP32 path, including peak allocation."""

import pytest
import torch

from flag_omni import lightx2v as ops


def _measure(device, benchmark, record, x, reference, candidate):
    backend = getattr(torch, device.type)
    benchmark(reference, candidate, shape=x.shape, dtype=x.dtype)
    peaks = {}
    for label, fn in (("reference", reference), ("candidate", candidate)):
        backend.synchronize()
        backend.reset_peak_memory_stats()
        before = backend.memory_allocated()
        value = fn()
        backend.synchronize()
        peaks[label] = backend.max_memory_allocated() - before
        record(f"{label}_peak_bytes", peaks[label])
        del value
    print(f"Incremental peak bytes including outputs {peaks}")
    if len(x) > 2048:
        assert peaks["candidate"] < peaks["reference"]


@pytest.mark.mhc_pre_norm
@pytest.mark.parametrize("t", [17, 2049])
def test_pre_norm(t, accelerator, benchmark, record_property):
    s, d = 4, 6144
    x = torch.randn(t, s, d, device=accelerator, dtype=torch.bfloat16)
    w = torch.randn(72, s * d, device=accelerator) * 0.003
    b = torch.randn(24, device=accelerator)
    scale = torch.randn(3 * d, device=accelerator)
    ends = [0, t // 3, 2 * t // 3, t]
    runs = [slice(lo, hi) for lo, hi in zip(ends, ends[1:])]
    ids = torch.empty(t, device=accelerator, dtype=torch.long)
    for group, rows in enumerate(runs):
        ids[rows] = group

    def reference():
        flat = x.flatten(1).float()
        z = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
        logits = z.new_empty((t, 24))
        for group, rows in enumerate(runs):
            logits[rows] = z[rows] @ w.view(3, 24, -1)[group].T + b
        gate, post, res = logits.split([4, 4, 16], -1)
        pre = gate.sigmoid().bfloat16().float()
        mixed = torch.einsum("ts,tsd->td", pre, x.float()).bfloat16().float()
        norm = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-6)
        y = norm * scale.view(3, d).index_select(0, ids)
        return y.bfloat16(), post.contiguous(), res.view(t, 4, 4).contiguous()

    _measure(
        accelerator,
        benchmark,
        record_property,
        x,
        reference,
        lambda: ops.mhc_pre_norm(x, w, b, 1e-6, scale, 1e-6, ids, 3, 3),
    )


@pytest.mark.mhc_residual_mix
@pytest.mark.parametrize("t", [17, 2049])
def test_residual_mix(t, accelerator, benchmark, record_property):
    s, d = 4, 6144
    x = torch.randn(t, s, d, device=accelerator, dtype=torch.bfloat16)
    block = torch.randn(t, d, device=accelerator, dtype=x.dtype)
    post = torch.randn(t, s, device=accelerator)
    res = torch.randn(t, s, s, device=accelerator)

    def chunk(rows):
        gate = (2 * post[rows].sigmoid()).bfloat16().float()
        m = res[rows].softmax(-1) + 1e-12
        for _ in range(20):
            m = m / (m.sum(-2, keepdim=True) + 1e-12)
            m = m / (m.sum(-1, keepdim=True) + 1e-12)
        return (
            torch.bmm(m.bfloat16().float(), x[rows].float())
            + gate[:, :, None] * block[rows].float()[:, None, :]
        ).bfloat16()

    def reference():
        if t <= 2048:
            return chunk(slice(None))
        y = torch.empty_like(x)
        for start in range(0, t, 2048):
            rows = slice(start, start + 2048)
            y[rows].copy_(chunk(rows))
        return y

    _measure(
        accelerator,
        benchmark,
        record_property,
        x,
        reference,
        lambda: ops.mhc_residual_mix(x, block, post, res, 20, 1e-12),
    )
