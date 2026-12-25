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

from functools import lru_cache

import torch
import torch.nn.functional as F

from ._common import _portable


def causal_mix_ffn(
    x,
    up_weight,
    depth_weight,
    down_weight,
    temporal_weight,
    *,
    grid,
    chunk_index=None,
    up_bias=None,
    depth_bias=None,
    down_bias=None,
    frame_valid_mask=None,
    tier="baseline",
):
    """SANA-Video chunk-causal Mix-FFN on [B,T*H*W,C], grid=(T,H,W).

    The default uses one chunk per frame, so no frame reads the future.
    Explicit starts permit within-chunk lookahead. Pass () for one whole clip.
    """
    return _portable(
        "causal_mix_ffn",
        x,
        up_weight,
        depth_weight,
        down_weight,
        temporal_weight,
        grid,
        chunk_index,
        up_bias,
        depth_bias,
        down_bias,
        frame_valid_mask,
        tier=tier,
    )


@lru_cache(maxsize=1)
def _kernels():
    """Create the JIT functions on the first accelerator call."""
    import triton
    import triton.language as tl

    @triton.jit
    def _depth_glu(
        X,
        Weight,
        Bias,
        Out,
        H: tl.constexpr,
        W: tl.constexpr,
        E: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # Each channel tile owns both halves of the GLU for one spatial pixel.
        pid = tl.program_id(0).to(tl.int64)
        pixel = pid // tl.cdiv(E, BLOCK)
        c = pid % tl.cdiv(E, BLOCK) * BLOCK + tl.arange(0, BLOCK)
        y, x = pixel // W % H, pixel % W
        a = tl.full((BLOCK,), 0.0, tl.float32)
        g = tl.full((BLOCK,), 0.0, tl.float32)
        for i in tl.static_range(9):
            dy, dx = i // 3 - 1, i % 3 - 1
            valid = (
                (c < E) & (y + dy >= 0) & (y + dy < H) & (x + dx >= 0) & (x + dx < W)
            )
            offset = (pixel + dy * W + dx) * (2 * E) + c
            va = tl.load(X + offset, valid, 0.0).to(tl.float32)
            vg = tl.load(X + offset + E, valid, 0.0).to(tl.float32)
            wa = tl.load(Weight + c * 9 + i, c < E, 0.0).to(tl.float32)
            wg = tl.load(Weight + (c + E) * 9 + i, c < E, 0.0).to(tl.float32)
            a += va * wa
            g += vg * wg
        if Bias is not None:
            a += tl.load(Bias + c, c < E, 0.0).to(tl.float32)
            g += tl.load(Bias + c + E, c < E, 0.0).to(tl.float32)
        # Match the two low-precision boundaries of depthwise conv -> SiLU -> mul.
        a = a.to(X.dtype.element_ty).to(tl.float32)
        g = g.to(X.dtype.element_ty).to(tl.float32)
        act = (g * tl.sigmoid(g)).to(X.dtype.element_ty).to(tl.float32)
        tl.store(Out + pixel * E + c, a * act, c < E)

    @triton.jit
    def _pack_time(
        X,
        Mask,
        Packed,
        T: tl.constexpr,
        HW: tl.constexpr,
        C: tl.constexpr,
        K: tl.constexpr,
        STARTS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # Flatten [channel, kernel_time] in the native Conv2d weight order. No
        # input transposes, chunk concatenation or per-chunk GPU launches.
        idx = tl.program_id(0).to(tl.int64) % tl.cdiv(C * K, BLOCK) * BLOCK + tl.arange(
            0, BLOCK
        )
        pixel = tl.program_id(0).to(tl.int64) // tl.cdiv(C * K, BLOCK)
        batch_frame = pixel // HW
        t = batch_frame % T
        if STARTS is None:
            # Equivalent to range(T), without unrolling a loop over every frame.
            left, right = tl.maximum(t - 1, 0), t + 1
        else:
            left, right = 0, T
            for j in tl.static_range(1, len(STARTS)):
                # Read the tail of the previous chunk and none of the next one.
                left = tl.where(t >= STARTS[j], STARTS[j - 1], left)
                right = tl.where(
                    (t < STARTS[j]) & (right > STARTS[j]), STARTS[j], right
                )
        dt = idx % K - K // 2
        valid = (idx < C * K) & (t + dt >= left) & (t + dt < right)
        if Mask is not None:
            valid = valid & tl.load(Mask + batch_frame + dt, valid, 0)
        src = (pixel + dt * HW) * C + idx // K
        values = tl.load(X + src, valid, 0.0)
        tl.store(Packed + pixel * (C * K) + idx, values, idx < C * K)

    return _depth_glu, _pack_time


def _matrix(w):
    if w.ndim == 4 and w.shape[2:] == (1, 1):
        return w[:, :, 0, 0]
    if w.ndim != 2:
        raise ValueError("Expected a matrix or a 1x1 convolution weight")
    return w


def _impl(
    x,
    up_weight,
    depth_weight,
    down_weight,
    temporal_weight,
    grid,
    chunk_index,
    up_bias,
    depth_bias,
    down_bias,
    frame_valid_mask,
):
    if len(grid) != 3 or any(type(s) is not int or s <= 0 for s in grid):
        raise ValueError("grid must contain positive integer T,H,W")
    t, h, w = grid
    if x.ndim != 3 or x.shape[1] != t * h * w or not x.is_contiguous():
        raise ValueError("Expected contiguous [B,T*H*W,C] input matching grid")
    b, n, c = x.shape
    up, down = _matrix(up_weight), _matrix(down_weight)
    e = down.shape[1]
    if min(e, c) <= 0 or down.shape != (c, e) or up.shape != (2 * e, c):
        raise ValueError("Expected up [2E,C] and down [C,E] projections")
    if depth_weight.shape != (2 * e, 1, 3, 3):
        raise ValueError("Expected depthwise [2E,1,3,3] weights")
    if (
        temporal_weight.ndim != 4
        or temporal_weight.shape[:2] != (c, c)
        or temporal_weight.shape[3] != 1
    ):
        raise ValueError("Expected temporal [C,C,K,1] weights")
    k = temporal_weight.shape[2]
    if k % 2 == 0:
        raise ValueError("Temporal kernel size must be odd")
    for bias, size in ((up_bias, 2 * e), (depth_bias, 2 * e), (down_bias, c)):
        if bias is not None and bias.shape != (size,):
            raise ValueError("Bias must match output channels")
    params = (up, down, depth_weight, temporal_weight, up_bias, depth_bias, down_bias)
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32) or any(
        p is not None and p.dtype != x.dtype for p in params
    ):
        raise TypeError("Expected matching FP16, BF16 or FP32 input and weights")
    starts = None
    if chunk_index is not None:
        starts = tuple(chunk_index)
        if any(type(s) is not int or s < 0 or s >= t for s in starts):
            raise ValueError("Chunk starts must be integer frame indices in [0,T)")
        starts = tuple(sorted({0, *starts}))
        if len(starts) == t:
            starts = None
    if frame_valid_mask is not None:
        if frame_valid_mask.shape != (b, t) or frame_valid_mask.dtype != torch.bool:
            raise ValueError("Expected boolean frame_valid_mask [B,T]")
        frame_valid_mask = frame_valid_mask.contiguous()
    if b == 0:
        dtype = (
            torch.get_autocast_dtype("cuda")
            if x.is_cuda and torch.is_autocast_enabled()
            else x.dtype
        )
        return torch.empty_like(x, dtype=dtype)

    import triton

    _depth_glu, _pack_time = _kernels()
    # Reuse the backend GEMMs for dense input/output projections.
    features = F.silu(F.linear(x, up, up_bias))
    hidden = x.new_empty((b * n, e))
    block = min(256, triton.next_power_of_2(e))
    _depth_glu[(b * n * triton.cdiv(e, block),)](
        features,
        depth_weight.contiguous(),
        None if depth_bias is None else depth_bias.contiguous(),
        hidden,
        h,
        w,
        e,
        block,
        num_warps=4,
    )
    del features
    spatial = F.linear(hidden, down, down_bias)
    del hidden
    packed = x.new_empty((b * n, c * k))
    _pack_time[(triton.cdiv(c * k, 512) * b * n,)](
        spatial,
        frame_valid_mask,
        packed,
        t,
        h * w,
        c,
        k,
        starts,
        512,
    )
    out = torch.addmm(spatial, packed, temporal_weight.reshape(c, c * k).t())
    if frame_valid_mask is not None:
        out.view(b, t, h * w, c).masked_fill_(~frame_valid_mask[:, :, None, None], 0.0)
    return out.view(b, n, c)
