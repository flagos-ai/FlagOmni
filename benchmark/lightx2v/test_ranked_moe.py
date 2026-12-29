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

"""Eager PyTorch comparison, including routing, grouping and BF16 projections."""

import pytest
import torch
import torch.nn.functional as F

from flag_omni import lightx2v as ops

pytestmark = [pytest.mark.ranked_moe, pytest.mark.benchmark]


def _eager(x, gate, bias, w13, w2, k):
    # Benchmark a local single-head shard without materializing per-token weights.
    scores = F.linear(x[:, 0].float(), gate[0]).sigmoid()
    selected = (scores + bias).topk(k, sorted=False).indices
    p = F.normalize(scores.gather(1, selected), p=1, dim=-1)
    order = selected.flatten().argsort(stable=True)
    counts = torch.bincount(selected.flatten(), minlength=w13.size(0)).tolist()
    sorted_x = x[:, 0].index_select(0, order // k)
    values = []
    for expert, rows in enumerate(sorted_x.split(counts)):
        gu = F.linear(rows, w13[expert]).float()
        g, u = gu.unflatten(-1, (-1, 2)).unbind(-1)
        g = g.clamp(max=7.0)
        hidden = g * torch.sigmoid(1.702 * g) * (1 + u.clamp(-7, 7))
        values.append(F.linear(hidden.bfloat16(), w2[expert]))
    y = torch.empty_like(sorted_x)
    y[order] = torch.cat(values)
    return (
        (y.float().view(len(x), k, -1) * p[..., None]).sum(1, keepdim=True).bfloat16()
    )


@pytest.mark.parametrize("n", [2048, 8192, 8193])
@pytest.mark.parametrize("backend", ["flagtree", "mate_grouped"])
def test_local_expert_chunk(accelerator, benchmark, n, backend, record_property):
    if backend == "mate_grouped" and accelerator.type != "musa":
        pytest.skip("MATE per-token grouped GEMM requires a MUSA accelerator")
    h, e, d, i, k = 1, 256, 512, 2048, 8
    x = torch.randn(n, h, d, device=accelerator, dtype=torch.bfloat16)
    gate = torch.randn(h, e, d, device=accelerator) / d**0.5
    bias = torch.randn(h, e, device=accelerator) * 0.01
    w13 = torch.randn(h * e, 2 * i, d, dtype=x.dtype, device=accelerator).div_(d**0.5)
    w2 = torch.randn(h * e, d, i, dtype=x.dtype, device=accelerator).div_(i**0.5)
    args = x, gate, bias, w13, w2, k
    size = ops.ranked_moe_workspace_bytes(n, h, k, d, i, e, backend=backend)
    record_property("estimated_workspace_bytes", size)
    record_property("provider", backend)
    benchmark(
        lambda: _eager(*args),
        lambda: ops.ranked_moe(
            *args, normalize=True, backend=backend, workspace_limit=size
        ),
        shape=(n, h, k, d, i, e),
        dtype=x.dtype,
    )
