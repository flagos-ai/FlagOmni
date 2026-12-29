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

from ._common import _DTYPES, _portable, _project


def film_conditioning_1d(
    x, scale, bias=None, *, cond_weight=None, cond_bias=None, tier="baseline"
):
    """Compute scale*x + bias on [B,C,T].

    Omit bias for packed [B,2C] parameters. With cond_weight, the second
    argument is a global condition passed through Mish and a linear layer.
    """
    return _portable(
        "film_conditioning_1d", x, scale, bias, cond_weight, cond_bias, tier=tier
    )


@lru_cache(maxsize=1)
def _kernel():
    """Create the JIT functions on the first accelerator call."""
    import triton
    import triton.language as tl

    @triton.jit
    def _film(
        X,
        Scale,
        Bias,
        Y,
        count,
        sb,
        sc,
        bb,
        bc,
        C: tl.constexpr,
        T: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        idx = offsets // T
        batch, channel = idx // C, idx % C
        mask = offsets < count
        x = tl.load(X + offsets, mask, 0.0).to(tl.float32)
        if Bias is None:
            pos = batch * (2 * C) + channel
            a = tl.load(Scale + pos, mask, 0.0).to(tl.float32)
            b = tl.load(Scale + pos + C, mask, 0.0).to(tl.float32)
        else:
            a = tl.load(Scale + batch * sb + channel * sc, mask, 0.0).to(tl.float32)
            b = tl.load(Bias + batch * bb + channel * bc, mask, 0.0).to(tl.float32)
        product = a * x
        if Scale.dtype.element_ty == X.dtype.element_ty:
            product = product.to(X.dtype.element_ty).to(tl.float32)
        tl.store(Y + offsets, product + b, mask)

    return _film


def _impl(x, scale, bias, cond_weight, cond_bias):
    if x.ndim != 3 or not x.is_contiguous() or min(x.shape[1:]) == 0:
        raise ValueError("Expected contiguous [B,C,T] with positive C,T")
    b, c, t = x.shape
    if cond_weight is not None and bias is not None:
        raise ValueError("Pass a global condition or separate scale and bias")
    scale = _project(scale, cond_weight, cond_bias, b, 2 * c, F.mish)
    if bias is None:
        if scale.shape not in ((b, 2 * c), (b, 2 * c, 1), (b, 2, c), (b, 2, c, 1)):
            raise ValueError(
                "Expected packed [B,2C] or [B,2,C] with optional trailing 1"
            )
        scale = scale.contiguous()
        strides = (0, 0, 0, 0)
    else:
        if any(p.shape not in ((b, c), (b, c, 1)) for p in (scale, bias)):
            raise ValueError("FiLM scale and bias must have shape [B,C] or [B,C,1]")
        strides = (*scale.stride()[:2], *bias.stride()[:2])
    if (
        x.dtype not in _DTYPES
        or scale.dtype not in _DTYPES
        or (bias is not None and bias.dtype not in _DTYPES)
    ):
        raise TypeError("Expected FP16, BF16 or FP32")
    out = torch.empty_like(x)
    if x.numel():
        _film = _kernel()
        _film[((x.numel() + 1023) // 1024,)](
            x,
            scale,
            bias,
            out,
            x.numel(),
            *strides,
            C=c,
            T=t,
            BLOCK=1024,
            enable_fp_fusion=False,
        )
    return out
