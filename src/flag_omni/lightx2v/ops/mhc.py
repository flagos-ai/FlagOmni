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


"""Inference contracts for manifold-constrained hyper-connections."""

import math

import torch

from ...runtime.op_registrar import resolve_kernel


def _check(streams, eps, *others):
    if streams.ndim != 3 or not streams.shape[1] or not streams.shape[2]:
        raise ValueError(
            "Expected [tokens, streams, hidden] with nonzero streams and hidden"
        )
    if streams.dtype != torch.bfloat16:
        raise TypeError("mHC requires BF16 streams")
    if any(x.device != streams.device for x in others):
        raise ValueError("All mHC inputs must be on the same device")
    if any(x.layout != torch.strided for x in (streams, *others)):
        raise ValueError("mHC requires strided tensors")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (streams, *others)):
        raise NotImplementedError("mHC is inference-only")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    return streams.shape


def mhc_pre_norm(
    streams,
    proj_weight,
    bias,
    mhc_eps,
    out_norm_weight,
    out_norm_eps,
    modality_ids,
    mhc_num_modality,
    out_num_modality,
    *,
    tier="baseline",
):
    """Project normalized BF16 streams, then gate, mix and normalize.

    For [T,S,D] streams and C=S*(2+S), projection is [M*C,S*D], bias
    is shared across groups and the final RMS weight contains N*D entries.
    A single group broadcasts. Otherwise per-token IDs must be in range
    for each non-broadcast group. IDs stay on device during graph replay.
    Gate and mixed input round to BF16 before FP32 accumulation and RMS,
    respectively. Return independent BF16 [T,D], FP32 [T,S], FP32 [T,S,S].
    """
    t, s, d = _check(streams, mhc_eps, proj_weight, bias, out_norm_weight, modality_ids)
    if not math.isfinite(out_norm_eps) or out_norm_eps <= 0:
        raise ValueError("out_norm_eps must be finite and positive")
    groups = (mhc_num_modality, out_num_modality)
    if any(type(m) is not int or m <= 0 for m in groups):
        raise ValueError("Modality counts must be positive integers")
    if modality_ids.shape != (t,) or modality_ids.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("Expected int32 or int64 modality IDs of shape [T]")
    c = s * (s + 2)
    if proj_weight.shape != (mhc_num_modality * c, s * d):
        raise ValueError("Expected [M*C,S*D] projection")
    if bias.shape not in ((c,), (1, c)):
        raise ValueError("Expected shared [C] or [1,C] bias")
    if out_norm_weight.shape not in ((out_num_modality * d,), (out_num_modality, d)):
        raise ValueError("Expected [N*D] or [N,D] output norm weight")
    if any(w.dtype != torch.float32 for w in (proj_weight, bias, out_norm_weight)):
        raise TypeError("Projection, bias and output norm weight must be FP32")
    fn = resolve_kernel("mhc_pre_norm", device=streams.device, tier=tier)
    with getattr(torch, streams.device.type).device(streams.device):
        # Check only IDs actually consumed, without a graph-breaking host read.
        limit = min((m for m in groups if m > 1), default=None)
        if t and limit is not None:
            torch._assert_async(
                ((modality_ids >= 0) & (modality_ids < limit)).all(),
                "mHC modality ID outside active groups",
            )
        return fn(
            streams,
            proj_weight,
            bias,
            mhc_eps,
            out_norm_weight,
            out_norm_eps,
            modality_ids,
            mhc_num_modality,
            out_num_modality,
        )


def mhc_residual_mix(
    streams,
    block_out,
    h_post,
    h_res,
    sinkhorn_iters,
    eps,
    *,
    inplace=False,
    tier="baseline",
):
    """Apply post gates and row-softmax Sinkhorn mixing with bounded scratch.

    The portable contract always allocates new BF16 [T,S,D] storage. The
    caller's inplace hint permits but never requires input reuse. Both gates
    round to BF16 before FP32 products, accumulation and residual addition.
    """
    t, s, d = _check(streams, eps, block_out, h_post, h_res)
    if type(inplace) is not bool:
        raise TypeError("inplace must be boolean")
    if type(sinkhorn_iters) is not int or sinkhorn_iters < 0:
        raise ValueError("sinkhorn_iters must be a nonnegative integer")
    if block_out.shape != (t, d) or h_post.shape != (t, s) or h_res.shape != (t, s, s):
        raise ValueError("Expected [T,D] block, [T,S] post and [T,S,S] residual logits")
    if block_out.dtype != torch.bfloat16:
        raise TypeError("Expected a BF16 block output")
    if h_post.dtype != torch.float32 or h_res.dtype != torch.float32:
        raise TypeError("Expected FP32 post and residual logits")
    fn = resolve_kernel("mhc_residual_mix", device=streams.device, tier=tier)
    with getattr(torch, streams.device.type).device(streams.device):
        return fn(streams, block_out, h_post, h_res, sinkhorn_iters, eps)
