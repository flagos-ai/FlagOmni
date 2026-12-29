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

"""Hopper single-sequence FlashAttention 3 ABI."""

import torch


def attention(q, k, v, scale):
    from flash_attn_interface import flash_attn_func

    out, lse, *_ = flash_attn_func(
        q[None],
        k[None],
        v[None],
        softmax_scale=scale,
        causal=False,
        return_attn_probs=True,
    )
    if not isinstance(out, torch.Tensor) or out.shape != (1, *q.shape):
        raise RuntimeError("Expected FA3 [1,T,H,D] output")
    if not isinstance(lse, torch.Tensor) or lse.shape != (1, q.shape[1], q.shape[0]):
        raise RuntimeError("Expected FA3 [1,H,T] LSE")
    return out[0], lse[0].transpose(0, 1)
