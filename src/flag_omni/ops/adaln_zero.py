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

import torch
import torch.nn.functional as F

from ._common import _portable, _project


def adaln_zero(x, condition, weight=None, bias=None, eps=1e-6, *, tier="baseline"):
    """Apply SiLU + Linear or consume six preprojected parameters, then AdaLN.

    Returns (normalized, gate_msa, shift_mlp, scale_mlp, gate_mlp).
    """
    return _portable("adaln_zero", x, condition, weight, bias, eps, tier=tier)


def _impl(x, condition, weight, bias, eps):
    from . import _norm_common as norm

    norm._validate(x, eps, condition, weight, bias)
    b, n, d = x.shape
    condition = _project(condition, weight, bias, b, 6 * d, F.silu)
    # Keep global conditions as [B,D] views throughout. The fused kernel
    # broadcasts by stride, avoiding six reshapes on the small-batch path.
    if (
        condition.ndim == 2
        and condition.shape == (b, 6 * d)
        and condition.stride(1) == 1
    ):
        if (
            x.dtype != torch.float32
            and condition.dtype == x.dtype
            and condition.is_contiguous()
            and b * n
        ):
            y = norm._global_norm(x, condition, eps)
            return (y, *condition.chunk(6, dim=1)[2:])
        parts = condition.chunk(6, dim=1)
    elif condition.shape == (b, 6, d) and condition.stride(-1) == 1:
        parts = condition.unbind(1)
    else:
        parts = norm._six(condition, b, n, d)
    shift, scale, gate, shift_ff, scale_ff, gate_ff = parts
    return norm._norm(x, scale, shift, eps), gate, shift_ff, scale_ff, gate_ff
