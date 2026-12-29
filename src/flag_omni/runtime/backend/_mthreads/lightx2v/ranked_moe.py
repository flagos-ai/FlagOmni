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

"""MATE grouped BF16 projections with masked 128-row packing."""

import torch
import triton
import triton.language as tl

from flag_omni.lightx2v.ops._ranked_experts import (
    _row_tile,
    clamp_gate_up,
    combine,
    grouping,
)


@triton.jit
def _gather_pad(
    X,
    Order,
    Off,
    Cum,
    Rows,
    A,
    Owner,
    S,
    H: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    STEPS: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    b = tl.program_id(0)
    di = tl.program_id(1) * BD + tl.arange(0, BD)
    row = tl.arange(0, BM)
    dst = b * BM + row
    if b >= tl.load(Cum + H * E):
        if tl.program_id(1) == 0:
            tl.store(Owner + dst, -1)
        tl.store(A + dst[:, None].to(tl.int64) * D + di[None, :], 0.0, di[None, :] < D)
        return
    exp, ss, valid = _row_tile(b, Cum, Off, H * E, STEPS, BM)
    orig = tl.load(Order + ss, valid, other=0)
    token = (orig // K) % S
    head = exp // E
    x = tl.load(
        X + ((token[:, None].to(tl.int64) * H + head) * D + di[None, :]),
        valid[:, None] & (di[None, :] < D),
        0.0,
    )
    tl.store(A + dst[:, None].to(tl.int64) * D + di[None, :], x, di[None, :] < D)
    if tl.program_id(1) == 0:
        tl.store(Owner + dst, tl.where(valid, exp, -1))
        tl.store(Rows + orig, dst, valid)


@triton.jit
def _act(GU, Act, R, INTER: tl.constexpr, BS: tl.constexpr):
    p = tl.program_id(0).to(tl.int64) * BS + tl.arange(0, BS)
    mask = p < R.to(tl.int64) * INTER
    g = tl.load(GU + 2 * p, mask, 0.0).to(tl.float32)
    u = tl.load(GU + 2 * p + 1, mask, 0.0).to(tl.float32)
    g, u = clamp_gate_up(g, u)
    tl.store(Act + p, (u + 1.0) * g * tl.sigmoid(1.702 * g), mask)


def projected_experts(x, w13, w2, idx, p, *, grouped):
    s, h, d = x.shape
    k = idx.shape[2]
    groups = w13.shape[0]
    e = groups // h
    i = w13.shape[1] // 2
    n = s * h * k
    bm = 128
    ub = triton.cdiv(n, bm) + groups
    nr = ub * bm
    order, off, cum = grouping(idx, e, bm)
    ids = torch.empty(nr, device=x.device, dtype=torch.int32)
    rows = ids.new_empty(n)
    a = x.new_empty(nr, d)
    _gather_pad[(ub, triton.cdiv(d, 64))](
        x,
        order,
        off,
        cum,
        rows,
        a,
        ids,
        s,
        h,
        e,
        d,
        k,
        groups.bit_length(),
        128,
        64,
        num_warps=4,
    )
    gu = x.new_empty(nr, 2 * i)
    grouped(a, w13, gu, ids, 128)
    act = x.new_empty(nr, i)
    _act[(triton.cdiv(nr * i, 512),)](gu, act, nr, i, 512, num_warps=4)
    del gu, a
    y = x.new_empty(nr, d)
    grouped(act, w2, y, ids, 128)
    return combine(x, y, p, rows)
