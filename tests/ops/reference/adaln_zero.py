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

import torch.nn.functional as F


def adaln_zero(x, cond, weight=None, bias=None, eps=1e-6):
    if weight is not None:
        cond = F.linear(F.silu(cond), weight, bias)
    p = cond.reshape(*cond.shape[:-1], 6, x.size(-1)) if cond.ndim == 2 else cond
    shift, scale, gate, ff_shift, ff_scale, ff_gate = p.unbind(-2)
    if scale.ndim == 2:
        scale, shift = scale[:, None], shift[:, None]
    y = F.layer_norm(x, (x.shape[-1],), eps=eps)
    return (
        y * (1 + scale) + shift,
        gate,
        ff_shift,
        ff_scale,
        ff_gate,
    )
