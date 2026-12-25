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

from ._common import _portable, _project


def ada_rms_norm(
    x,
    scale,
    shift=None,
    eps=1e-6,
    *,
    gate=None,
    cond_weight=None,
    cond_bias=None,
    tier="baseline",
):
    """Modulate [B,N,D] with supplied coefficients or a raw openpi condition.

    With cond_weight [3D,C], pass a [B,C] embedding as the second argument.
    The linear projection yields scale, shift and a gate returned with the output.
    """
    return _portable(
        "ada_rms_norm", x, scale, shift, eps, gate, cond_weight, cond_bias, tier=tier
    )


def _impl(x, scale, shift, eps, gate, cond_weight, cond_bias):
    from ._norm_common import _condition, _norm, _validate

    _validate(x, eps, scale, shift, gate, cond_weight, cond_bias)
    if cond_weight is not None:
        if shift is not None or gate is not None:
            raise ValueError("Cannot supply shift or gate with cond_weight")
        params = _project(
            scale, cond_weight, cond_bias, x.size(0), 3 * x.size(-1), None
        )
        scale, shift, gate = params.unsqueeze(1).chunk(3, dim=-1)
    elif shift is None or cond_bias is not None:
        raise ValueError("Supply scale and shift or a condition with cond_weight")
    if gate is not None:
        gate = _condition(gate, *x.shape)
    y = _norm(x, scale, shift, eps, rms=True)
    return y if gate is None else (y, gate.to(x.dtype))
