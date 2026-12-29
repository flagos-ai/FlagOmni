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

"""Shared FP32 reduction, modulation and parameter layouts for adaptive norms."""

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ._common import _DTYPES


@triton.jit
def _zero_modulation(
    norm, scale, shift, PARAM_TYPE: tl.constexpr, OUT_TYPE: tl.constexpr
):
    # Diffusers rounds both subexpressions before the final addition.
    factor = (1.0 + scale).to(PARAM_TYPE).to(tl.float32)
    product = (norm * factor).to(OUT_TYPE).to(tl.float32)
    return product + shift


@triton.jit
def _adaptive_norm(
    X,
    Scale,
    Shift,
    Gate,
    Table,
    Y,
    GateOut,
    seq,
    stride_xb,
    stride_xt,
    stride_sb,
    stride_st,
    stride_hb,
    stride_ht,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    RMS: tl.constexpr,
    NORMALIZED: tl.constexpr,
    BROADCAST: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b, t = row // seq, row % seq
    c = tl.arange(0, BLOCK)
    mask = c < D
    x = tl.load(X + b * stride_xb + t * stride_xt + c, mask, 0.0).to(tl.float32)
    if not RMS and not NORMALIZED:
        # Reduce differences rather than the common offset. Constant rows
        # then have exactly zero mean residual, including padded widths.
        anchor = tl.load(X + b * stride_xb + t * stride_xt).to(tl.float32)
        delta = tl.where(mask, x - anchor, 0.0)
        x = tl.where(mask, delta - tl.sum(delta, 0) / D, 0.0)
    if NORMALIZED:
        norm = x
    else:
        variance = tl.sum(x * x, 0) / D
        norm = x * tl.rsqrt(variance + eps)
    scale = tl.load(Scale + b * stride_sb + t * stride_st + c, mask, 0.0).to(tl.float32)
    shift = tl.load(Shift + b * stride_hb + t * stride_ht + c, mask, 0.0).to(tl.float32)
    if Table is not None:
        # Each branch reads one contiguous [shift, scale, gate] bias triplet.
        shift += tl.load(Table + c, mask, 0.0).to(tl.float32)
        scale += tl.load(Table + D + c, mask, 0.0).to(tl.float32)
        # Match the table addition in its promoted dtype before FP32 modulation.
        shift = shift.to(GateOut.dtype.element_ty).to(tl.float32)
        scale = scale.to(GateOut.dtype.element_ty).to(tl.float32)
        # Only one writer per gate for batch-broadcast conditioning.
        if (not BROADCAST) or t == 0:
            g_row = b if BROADCAST else row
            gate = tl.load(Gate + b * stride_sb + t * stride_st + c, mask, 0.0)
            bias = tl.load(Table + 2 * D + c, mask, 0.0)
            tl.store(
                GateOut + g_row * D + c, gate.to(tl.float32) + bias.to(tl.float32), mask
            )
    if not RMS and Table is None:
        value = _zero_modulation(
            norm, scale, shift, Scale.dtype.element_ty, Y.dtype.element_ty
        )
    else:
        value = norm * (1.0 + scale) + shift
    tl.store(Y + row * D + c, value, mask)


@triton.jit
def _modulate_global(
    Y,
    Params,
    Table,
    Gate,
    N: tl.constexpr,
    D: tl.constexpr,
    START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    batch = row // N
    base = START * D + col
    offset = batch * (6 * D) + base
    mask = col < D
    out = Y + row * D + col
    norm = tl.load(out, mask, 0.0).to(tl.float32)
    shift = tl.load(Params + offset, mask, 0.0).to(tl.float32)
    scale = tl.load(Params + offset + D, mask, 0.0).to(tl.float32)
    if Table is None:
        result = _zero_modulation(
            norm, scale, shift, Params.dtype.element_ty, Y.dtype.element_ty
        )
    else:
        shift += tl.load(Table + base, mask, 0.0).to(tl.float32)
        scale += tl.load(Table + base + D, mask, 0.0).to(tl.float32)
        shift = shift.to(Gate.dtype.element_ty).to(tl.float32)
        scale = scale.to(Gate.dtype.element_ty).to(tl.float32)
        result = norm * (1.0 + scale) + shift
        if row % N == 0:
            gate = tl.load(Params + offset + 2 * D, mask, 0.0).to(tl.float32)
            gate += tl.load(Table + base + 2 * D, mask, 0.0).to(tl.float32)
            tl.store(Gate + batch * D + col, gate, mask)
    tl.store(out, result, mask)


def _global_norm(x, params, eps, table=None, start=0):
    """Read contiguous global triplets directly, with no per-parameter views."""
    b, n, d = x.shape
    y = F.layer_norm(x, (d,), eps=eps)
    gate = None
    if table is not None:
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        gate = torch.empty(
            (b, 1, d),
            device=x.device,
            dtype=torch.promote_types(table.dtype, params.dtype),
        )
    # Overwrite only the newly allocated LayerNorm output. Preserve the
    # independent roundings in the upstream expression (no contraction).
    _modulate_global[(b * n,)](
        y,
        params,
        table,
        gate,
        n,
        d,
        start,
        triton.next_power_of_2(d),
        num_warps=4 if d <= 4096 else 8,
        enable_fp_fusion=False,
    )
    return y if gate is None else (y, gate)


def _validate(x, eps, *params):
    if x.ndim != 3 or x.stride(-1) != 1 or not 0 < x.shape[-1] <= 16384:
        raise ValueError("Expected [B,N,D] with unit last stride and 1 <= D <= 16384")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    for param in (x, *params):
        if param is not None and param.dtype not in _DTYPES:
            raise TypeError("Expected FP16, BF16 or FP32")


def _condition(p, b, n, d):
    if p.shape == (b, d):
        p = p.unsqueeze(1)
    if p.shape not in ((b, 1, d), (b, n, d)) or p.stride(-1) != 1:
        raise ValueError("Expected [B,D], [B,1,D] or [B,N,D] with unit last stride")
    return p


def _norm(x, scale, shift, eps, *, rms=False, table=None, gate=None):
    b, n, d = x.shape
    if rms:
        scale = _condition(scale, b, n, d)
        shift = _condition(shift, b, n, d)
    # Under CUDA autocast LayerNorm returns FP32. AdaLN-Single always
    # casts it back to x.dtype, while Zero keeps the promoted result.
    zero = not rms and table is None
    # Rounding native LayerNorm to FP16/BF16 magnifies even tiny reduction
    # differences near a rounding boundary. Preserve that exact boundary.
    normalized = not rms and x.dtype != torch.float32
    if normalized:
        source = F.layer_norm(x, (d,), eps=eps)
        if not zero:
            source = source.to(x.dtype)
    else:
        source = x
    dtype = torch.promote_types(source.dtype, scale.dtype) if zero else x.dtype
    # Each program owns one row. Reuse only a fresh LayerNorm result.
    if normalized and source.dtype == dtype:
        y = source
    else:
        y = torch.empty(x.shape, dtype=dtype, device=x.device)
    gate_out = None
    if gate is not None:
        dtype = torch.promote_types(table.dtype, gate.dtype)
        gate_out = torch.empty(gate.shape, dtype=dtype, device=x.device)
    if b * n == 0:
        if gate is not None:
            return y, gate + table[2]
        return y
    broadcast = scale.ndim == 2 or scale.shape[1] == 1
    shared_shift = broadcast if not rms else shift.shape[1] == 1
    _adaptive_norm[(b * n,)](
        source,
        scale,
        shift,
        gate,
        table,
        y,
        gate_out,
        n,
        source.stride(0),
        source.stride(1),
        scale.stride(0),
        0 if broadcast else scale.stride(1),
        shift.stride(0),
        0 if shared_shift else shift.stride(1),
        eps,
        D=d,
        BLOCK=triton.next_power_of_2(d),
        RMS=rms,
        NORMALIZED=normalized,
        BROADCAST=broadcast,
        num_warps=4 if d <= 4096 else 8,
        enable_fp_fusion=rms,
    )
    return (y, gate_out) if gate is not None else y


def _six(p, b, n, d):
    if p.shape == (b, 6 * d):
        p = p.view(b, 1, 6, d)
    elif p.shape == (b, 6, d):
        p = p.unsqueeze(1)
    if p.shape not in ((b, 1, 6, d), (b, n, 6, d)) or p.stride(-1) != 1:
        raise ValueError("Expected projection [B,6D], [B,6,D] or [B,N,6,D]")
    return p.unbind(2)
