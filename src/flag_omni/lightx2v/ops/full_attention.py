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

"""Dense noncausal GQA with a per-head, zero-valued attention sink."""

import logging
import math

import torch

from ...runtime.full_attention_dispatch import full_attention_backend

logger = logging.getLogger(__name__)


def _extent(value, limit, name):
    if value is None:
        value = limit
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value <= min(limit, 2**31 - 1):
        raise ValueError(f"{name} must fit int32 and the supplied token capacity")
    return value


def full_attention(
    q, k, v, *, sinks=None, q_used=None, kv_used=None, scale=None, causal=False
):
    """Return dense BF16 attention over live prefixes, zeroing padded query rows.

    Inputs are strided [tokens, heads, dim], unit last stride, on one device.
    Each KV head serves a contiguous group of query heads. The optional
    [query_heads] BF16/FP32 sinks are logits for a virtual key with value zero.
    The provider must return BF16 attention and natural-log FP32 LSE. Apply
    the sink in FP32 *after* the first BF16 rounding and cast back to BF16.

    Both lengths default to the corresponding tensor capacity. Zero queries
    produce all zeros. Nonempty queries require at least one key. The scale
    defaults to dim**-0.5. Inputs are read-only. No graph state is retained.
    """
    if causal is not False:
        raise ValueError("full_attention requires causal=False")
    tensors = (q, k, v) if sinks is None else (q, k, v, sinks)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("Q, K, V and optional sinks must be tensors")
    if any(t.device != q.device or t.layout != torch.strided for t in tensors):
        raise ValueError("Expected strided tensors on a common device")
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise NotImplementedError("full_attention is inference-only")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise TypeError("Q, K and V must be BF16")
    if any(t.ndim != 3 or t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError("Expected THD layout with unit final stride")
    tokens, heads, dim = q.shape
    if k.shape != v.shape or k.shape[-1] != dim:
        raise ValueError("K/V shapes must match, with the same head dimension as Q")
    if not heads or not k.shape[1] or heads % k.shape[1]:
        raise ValueError("GQA requires positive heads and Hq divisible by Hkv")
    if not dim:
        raise ValueError("Head dimension must be positive")
    if sinks is not None:
        if sinks.shape != (heads,):
            raise ValueError("Expected one sink per query head")
        if sinks.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError("Sink logits must be FP32 or BF16")
    if scale is None:
        scale = dim**-0.5
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Attention scale must be finite and positive")
    nq = _extent(q_used, tokens, "q_used")
    nk = _extent(kv_used, k.shape[0], "kv_used")
    if nq and not nk:
        raise ValueError("Nonempty queries require live keys")

    backend = full_attention_backend(q.device, dim)
    if nq == 0:
        return torch.zeros_like(q)
    logger.debug("L2V FULL_ATTENTION backend=%s", backend.__module__)
    with getattr(torch, q.device.type).device(q.device):
        out, lse = backend(q[:nq], k[:nk], v[:nk], float(scale))
        if (
            out.shape != (nq, heads, dim)
            or out.dtype != q.dtype
            or out.device != q.device
        ):
            raise RuntimeError("Expected same-device BF16 attention output [T,H,D]")
        if (
            lse.shape != (nq, heads)
            or lse.dtype != torch.float32
            or lse.device != q.device
        ):
            raise RuntimeError("Expected same-device FP32 LSE [T,H]")
        if sinks is not None:
            gate = torch.sigmoid(lse - sinks.float().unsqueeze(0))
            out = (out.float() * gate.unsqueeze(-1)).to(q.dtype)
        if nq < tokens:
            padded = torch.zeros_like(q)
            padded[:nq] = out
            return padded
        return out
