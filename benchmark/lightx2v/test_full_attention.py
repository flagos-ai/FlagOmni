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

"""Compare the complete sink and padding path against direct vendor dispatch."""

import pytest
import torch

from flag_omni.lightx2v import full_attention


def _direct(q, k, v, sinks, nq, nk, scale):
    if q.device.type == "cuda":
        from flash_attn_interface import flash_attn_func

        out, lse, *_ = flash_attn_func(
            q[None, :nq],
            k[None, :nk],
            v[None, :nk],
            softmax_scale=scale,
            causal=False,
            return_attn_probs=True,
        )
        out, lse = out[0], lse[0].T
    else:
        from mate.mha_interface import flash_attn_varlen_func

        out, lse, *_ = flash_attn_varlen_func(
            q[:nq],
            k[:nk],
            v[:nk],
            cu_seqlens_q=torch.tensor([0, nq], dtype=torch.int32, device=q.device),
            cu_seqlens_k=torch.tensor([0, nk], dtype=torch.int32, device=q.device),
            max_seqlen_q=nq,
            max_seqlen_k=nk,
            softmax_scale=scale,
            causal=False,
            return_softmax_lse=True,
        )
        if lse.ndim == 3:
            lse = lse[0]
        if lse.shape == (q.shape[1], nq):
            lse = lse.T
    out = (out.float() * (lse - sinks[None]).sigmoid().unsqueeze(-1)).to(q.dtype)
    if nq < len(q):
        padded = torch.zeros_like(q)
        padded[:nq] = out
        return padded
    return out


@pytest.mark.full_attention
@pytest.mark.parametrize(
    "capacity,nq,nk", [(129, 127, 255), (4096, 4096, 8192), (113632, 113626, 227258)]
)
def test_full_attention(accelerator, benchmark, capacity, nq, nk):
    gen = torch.Generator(device=accelerator).manual_seed(191)
    inputs = dict(device=accelerator, dtype=torch.bfloat16, generator=gen)
    q = torch.randn((capacity, 8, 128), **inputs)
    k, v = [torch.randn((nk, 1, 128), **inputs) for _ in range(2)]
    sinks = torch.linspace(-4, 8, 8, device=accelerator)
    scale = q.shape[-1] ** -0.5

    def reference():
        return _direct(q, k, v, sinks, nq, nk, scale)

    def candidate():
        return full_attention(q, k, v, sinks=sinks, q_used=nq, kv_used=nk, scale=scale)

    assert torch.equal(reference(), candidate())
    benchmark(reference, candidate, shape=(nq, nk, 8, 1, 128), dtype=q.dtype)
