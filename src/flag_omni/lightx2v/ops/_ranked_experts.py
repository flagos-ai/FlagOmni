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

"""Stable expert grouping, two tiled BF16 projections and FP32 combine."""

import torch
import triton
import triton.language as tl


@triton.jit
def _row_tile(
    block, tiles, offset, E: tl.constexpr, STEPS: tl.constexpr, BM: tl.constexpr
):
    lo = 0
    hi = E
    for _ in tl.static_range(STEPS):
        mid = (lo + hi + 1) // 2
        ok = tl.load(tiles + mid) <= block
        lo = tl.where(ok, mid, lo)
        hi = tl.where(ok, hi, mid - 1)
    rows = tl.load(offset + lo) + (block - tl.load(tiles + lo)) * BM + tl.arange(0, BM)
    return lo, rows, rows < tl.load(offset + lo + 1)


@triton.jit
def clamp_gate_up(g, u):
    # Comparisons preserve NaNs in the same way as torch.clamp.
    return tl.where(g > 7.0, 7.0, g), tl.where(
        u > 7.0, 7.0, tl.where(u < -7.0, -7.0, u)
    )


@triton.jit
def _gu(
    X,
    W,
    order,
    off,
    cum,
    Y,
    S,
    H: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    INTER: tl.constexpr,
    K: tl.constexpr,
    STEPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    p = tl.program_id(0)
    if p >= tl.load(cum + H * E):
        return
    expert, r, valid = _row_tile(p, cum, off, H * E, STEPS, BM)
    token = (tl.load(order + r, valid, other=0) // K) % S
    head = expert // E
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    g = tl.zeros((BM, BN), tl.float32)
    u = tl.zeros((BM, BN), tl.float32)
    for t in range(tl.cdiv(D, BK)):
        k = t * BK + kk
        x = tl.load(
            X + ((token[:, None].to(tl.int64) * H + head) * D + k[None, :]),
            valid[:, None] & (k[None, :] < D),
            0.0,
        )
        wp = W + ((expert.to(tl.int64) * 2 * INTER + 2 * col[:, None]) * D + k[None, :])
        mask = (col[:, None] < INTER) & (k[None, :] < D)
        wg = tl.load(wp, mask, 0.0)
        wu = tl.load(wp + D, mask, 0.0)
        g += tl.dot(x, tl.trans(wg))
        u += tl.dot(x, tl.trans(wu))
    # Match the BF16 linear intermediate feeding FP32 SwiGLU7.
    g = g.to(tl.bfloat16).to(tl.float32)
    u = u.to(tl.bfloat16).to(tl.float32)
    g, u = clamp_gate_up(g, u)
    out = (g * tl.sigmoid(g * 1.702)) * (u + 1.0)
    tl.store(
        Y + r[:, None].to(tl.int64) * INTER + col[None, :],
        out,
        valid[:, None] & (col[None, :] < INTER),
    )


@triton.jit
def _down(
    A,
    W,
    order,
    off,
    cum,
    Y,
    H: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    INTER: tl.constexpr,
    STEPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    p = tl.program_id(0)
    if p >= tl.load(cum + H * E):
        return
    expert, r, valid = _row_tile(p, cum, off, H * E, STEPS, BM)
    target = tl.load(order + r, valid, other=0)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for t in range(tl.cdiv(INTER, BK)):
        k = t * BK + kk
        a = tl.load(
            A + r[:, None].to(tl.int64) * INTER + k[None, :],
            valid[:, None] & (k[None, :] < INTER),
            0.0,
        )
        w = tl.load(
            W + ((expert.to(tl.int64) * D + col[:, None]) * INTER + k[None, :]),
            (col[:, None] < D) & (k[None, :] < INTER),
            0.0,
        )
        acc += tl.dot(a, tl.trans(w))
    # Store unweighted BF16, to reduce workspace. The final FP32 sum applies probabilities.
    tl.store(
        Y + target[:, None].to(tl.int64) * D + col[None, :],
        acc,
        valid[:, None] & (col[None, :] < D),
    )


@triton.jit
def _gather_top(
    Y,
    prob,
    Rows,
    Out,
    S,
    H: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    KPAD: tl.constexpr,
    BD: tl.constexpr,
):
    hs = tl.program_id(0)
    h = hs // S
    s = hs % S
    total = tl.zeros((BD,), tl.float32)
    di = tl.program_id(1) * BD + tl.arange(0, BD)
    for block in range(tl.cdiv(K, KPAD)):
        ki = block * KPAD + tl.arange(0, KPAD)
        ranks = hs.to(tl.int64) * K + ki
        if Rows is not None:
            ranks = tl.load(Rows + ranks, ki < K, 0).to(tl.int64)
        vals = tl.load(
            Y + (ranks[:, None] * D + di[None, :]),
            (ki[:, None] < K) & (di[None, :] < D),
            0.0,
        ).to(tl.float32)
        p = tl.load(prob + hs.to(tl.int64) * K + ki, ki < K, 0.0).to(tl.float32)
        total += tl.sum(vals * p[:, None], axis=0)
    tl.store(
        Out + ((s.to(tl.int64) * H + h) * D + di),
        total,
        di < D,
    )


def grouping(idx, experts, bm):
    h = idx.shape[0]
    groups = h * experts
    heads = torch.arange(h, device=idx.device, dtype=torch.int32)
    keys = (idx + experts * heads[:, None, None]).reshape(-1)
    order = torch.argsort(keys, stable=True).int()
    counts = torch.zeros(groups, device=idx.device, dtype=torch.int32)
    counts.scatter_add_(0, keys.long(), torch.ones_like(keys))
    zero = counts.new_zeros(1)
    off = torch.cat((zero, counts.cumsum(0, dtype=torch.int32)))
    cum = torch.cat((zero, ((counts + bm - 1) // bm).cumsum(0, dtype=torch.int32)))
    return order, off, cum


def combine(x, y, p, rows=None):
    s, h, d = x.shape
    k = p.shape[-1]
    out = torch.empty_like(x)
    _gather_top[(s * h, triton.cdiv(d, 64))](
        y, p, rows, out, s, h, d, k, min(64, triton.next_power_of_2(k)), 64, num_warps=4
    )
    return out


def projected_experts(x, w13, w2, idx, prob):
    bm, bn, bk = 32, 64, 64
    s, h, d = x.shape
    k = idx.shape[-1]
    fh, twice_i, _ = w13.shape
    e = fh // h
    i = twice_i // 2
    n = s * h * k
    order, off, cum = grouping(idx, e, bm)
    # No host-side per-expert counts or host sync to size a grid.
    ub = triton.cdiv(n, bm) + fh
    a = x.new_empty(n, i)
    y = x.new_empty(n, d)
    _gu[(ub, triton.cdiv(i, bn))](
        x,
        w13,
        order,
        off,
        cum,
        a,
        s,
        h,
        e,
        d,
        i,
        k,
        fh.bit_length(),
        bm,
        bn,
        bk,
        num_warps=4,
        num_stages=1,
    )
    _down[(ub, triton.cdiv(d, bn))](
        a,
        w2,
        order,
        off,
        cum,
        y,
        h,
        e,
        d,
        i,
        fh.bit_length(),
        bm,
        bn,
        bk,
        num_warps=4,
        num_stages=1,
    )
    return combine(x, y, prob)
