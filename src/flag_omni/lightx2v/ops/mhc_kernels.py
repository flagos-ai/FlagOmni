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

"""Portable mHC. Per-token FP32 reductions, explicit BF16 boundaries."""

import torch
import triton
import triton.language as tl

# Only small gates and inverse norms need scratch for contiguous inputs. Bound
# even the copies needed for strided inputs by processing independent row slabs.
_ROWS = 2048


@triton.jit
def _rms(X, W, Ids, Y, D: tl.constexpr, GROUPS: tl.constexpr, EPS, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    total = tl.zeros((B,), tl.float32)
    for i in range(tl.cdiv(D, B)):
        c = i * B + tl.arange(0, B)
        x = tl.load(X + row * D + c, c < D, 0).to(tl.float32)
        total += x * x
    inv = tl.rsqrt(tl.div_rn(tl.sum(total, 0), D) + EPS)
    if GROUPS == 0:
        tl.store(Y + row, inv)
    else:
        group = 0
        if GROUPS > 1:
            group = tl.load(Ids + row).to(tl.int64)
        for i in range(tl.cdiv(D, B)):
            c = i * B + tl.arange(0, B)
            x = tl.load(X + row * D + c, c < D, 0).to(tl.float32)
            w = tl.load(W + group * D + c, (c < D) & (group >= 0) & (group < GROUPS), 0)
            tl.store(Y + row * D + c, (x * inv) * w, c < D)


@triton.jit
def _project(
    X,
    Inv,
    W,
    Bias,
    Ids,
    Pre,
    Post,
    Res,
    T,
    K: tl.constexpr,
    S: tl.constexpr,
    GROUPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Grouping on device handles mixed tiles and replay with changed IDs.
    # Scale the activations before the dot, never the accumulated logits.
    C: tl.constexpr = S * (S + 2)
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    cols = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
    inv = tl.load(Inv + rows, rows < T, 0)
    ids = tl.zeros((BM,), tl.int64)
    if GROUPS > 1:
        ids = tl.load(Ids + rows, rows < T, -1).to(tl.int64)
    logits = tl.zeros((BM, BN), tl.float32)
    for group in range(GROUPS):
        active = (rows < T) & (ids == group)
        if tl.sum(active.to(tl.int32), 0) > 0:
            acc = tl.zeros((BM, BN), tl.float32)
            for i in range(tl.cdiv(K, BK)):
                k = i * BK + tl.arange(0, BK)
                x = tl.load(
                    X + rows[:, None] * K + k[None, :],
                    (rows[:, None] < T) & (k[None, :] < K),
                    0,
                ).to(tl.float32)
                w = tl.load(
                    W + (group * C + cols[None, :]) * K + k[:, None],
                    (cols[None, :] < C) & (k[:, None] < K),
                    0,
                )
                acc = tl.dot(x * inv[:, None], w, acc, input_precision="ieee")
            logits = tl.where(active[:, None], acc, logits)
    logits += tl.load(Bias + cols, cols < C, 0)[None, :]
    valid = (rows[:, None] < T) & (cols[None, :] < C)
    off = rows[:, None] * S + cols[None, :]
    tl.store(Pre + off, tl.sigmoid(logits), valid & (cols[None, :] < S))
    tl.store(
        Post + off - S,
        logits,
        valid & (cols[None, :] >= S) & (cols[None, :] < 2 * S),
    )
    tl.store(
        Res + rows[:, None] * S * S + cols[None, :] - 2 * S,
        logits,
        valid & (cols[None, :] >= 2 * S),
    )


@triton.jit
def _balance(
    Post,
    Res,
    Gate,
    Mat,
    Iters,
    EPS,
    S: tl.constexpr,
    BS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BS)
    p = tl.load(Post + row * S + i, i < S, 0)
    tl.store(Gate + row * S + i, 2.0 * tl.sigmoid(p), i < S)
    mask = (i[:, None] < S) & (i[None, :] < S)
    off = row * S * S + i[:, None] * S + i[None, :]
    logits = tl.load(Res + off, mask, -float("inf"))
    z = tl.exp(logits - tl.max(logits, 1)[:, None])
    m = tl.where(mask, tl.div_rn(z, tl.sum(z, 1)[:, None]) + EPS, 0.0)
    for _ in range(Iters):
        m = tl.div_rn(m, tl.sum(m, 0)[None, :] + EPS)
        m = tl.div_rn(m, tl.sum(m, 1)[:, None] + EPS)
    tl.store(Mat + off, m, mask)


@triton.jit
def _mix(
    X,
    Mat,
    Gate,
    Block,
    Y,
    D: tl.constexpr,
    S: tl.constexpr,
    OUT: tl.constexpr,
    BS: tl.constexpr,
    BD: tl.constexpr,
    ADD: tl.constexpr,
):
    # BF16 coefficients and inputs. Only the final output rounds again.
    row = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    s = tl.arange(0, BS)
    mixed = tl.zeros((BS, BD), tl.float32)
    for j in range(S):
        m = tl.load(Mat + (row * OUT + s) * S + j, s < OUT, 0).to(tl.float32)
        x = tl.load(X + (row * S + j) * D + d, d < D, 0).to(tl.float32)
        mixed += m[:, None] * x[None, :]
    if ADD:
        g = tl.load(Gate + row * S + s, s < S, 0).to(tl.float32)
        b = tl.load(Block + row * D + d, d < D, 0).to(tl.float32)
        mixed += g[:, None] * b[None, :]
    tl.store(
        Y + (row * OUT + s[:, None]) * D + d[None, :],
        mixed,
        (s[:, None] < OUT) & (d[None, :] < D),
    )


def pre_norm(streams, proj, bias, eps, weight, out_eps, ids, groups, out_groups):
    tokens, s, d = streams.shape
    y = streams.new_empty((tokens, d))
    post = streams.new_empty((tokens, s), dtype=torch.float32)
    res = streams.new_empty((tokens, s, s), dtype=torch.float32)
    if not tokens:
        return y, post, res
    proj, bias, weight = proj.contiguous(), bias.contiguous(), weight.contiguous()
    count = min(tokens, _ROWS)
    inv = streams.new_empty((count,), dtype=torch.float32)
    pre = streams.new_empty((count, s))
    for start in range(0, tokens, _ROWS):
        rows = slice(start, start + _ROWS)
        x, mod = streams[rows].contiguous(), ids[rows].contiguous()
        t = x.shape[0]
        _rms[(t,)](
            x,
            None,
            None,
            inv,
            s * d,
            0,
            eps,
            min(2048, triton.next_power_of_2(s * d)),
            enable_fp_fusion=False,
        )
        _project[(triton.cdiv(t, 16), triton.cdiv(s * (s + 2), 32))](
            x,
            inv,
            proj,
            bias,
            mod,
            pre,
            post[rows],
            res[rows],
            t,
            s * d,
            s,
            groups,
            16,
            32,
            64,
        )
        _mix[(t, triton.cdiv(d, 256))](
            x,
            pre,
            None,
            None,
            y[rows],
            d,
            s,
            1,
            1,
            256,
            False,
            enable_fp_fusion=False,
        )
        # The mixed tensor in y has already rounded to BF16.
        _rms[(t,)](
            y[rows],
            weight,
            mod,
            y[rows],
            d,
            out_groups,
            out_eps,
            min(2048, triton.next_power_of_2(d)),
            enable_fp_fusion=False,
        )
    return y, post, res


def residual_mix(streams, block, post, res, iterations, eps):
    tokens, s, d = streams.shape
    out = torch.empty_like(streams, memory_format=torch.contiguous_format)
    if not tokens:
        return out
    count = min(tokens, _ROWS)
    gate = streams.new_empty((count, s))
    mat = streams.new_empty((count, s, s))
    bs = triton.next_power_of_2(s)
    for start in range(0, tokens, _ROWS):
        rows = slice(start, start + _ROWS)
        t = streams[rows].shape[0]
        _balance[(t,)](
            post[rows].contiguous(),
            res[rows].contiguous(),
            gate,
            mat,
            iterations,
            eps,
            s,
            bs,
            num_warps=1,
            enable_fp_fusion=False,
        )
        _mix[(t, triton.cdiv(d, 256))](
            streams[rows].contiguous(),
            mat,
            gate,
            block[rows].contiguous(),
            out[rows],
            d,
            s,
            s,
            bs,
            256,
            True,
            enable_fp_fusion=False,
        )
    return out
