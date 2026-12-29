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

"""MATE single-sequence variable-length attention ABI."""

import torch


def attention(q, k, v, scale):
    from mate.mha_interface import flash_attn_varlen_func

    # Build offsets on the current stream, without a synchronous host copy.
    offsets = torch.arange(2, device=q.device, dtype=torch.int32)
    out, lse, *_ = flash_attn_varlen_func(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        cu_seqlens_q=offsets * q.shape[0],
        cu_seqlens_k=offsets * k.shape[0],
        max_seqlen_q=q.shape[0],
        max_seqlen_k=k.shape[0],
        softmax_scale=scale,
        causal=False,
        return_softmax_lse=True,
    )
    if not isinstance(out, torch.Tensor) or not isinstance(lse, torch.Tensor):
        raise RuntimeError("Expected MATE output and LSE tensors")
    if lse.ndim == 3 and lse.shape[0] == 1:
        lse = lse[0]
    # The head-major ABI takes precedence for square matrices.
    if lse.shape == (q.shape[1], q.shape[0]):
        lse = lse.transpose(0, 1)
    return out, lse
