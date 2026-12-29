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


def ada_rms_norm(x, scale, shift=None, eps=1e-6, *, cond_weight=None, cond_bias=None):
    gate = None
    if cond_weight is not None:
        params = F.linear(scale, cond_weight, cond_bias)
        scale, shift, gate = params[:, None].chunk(3, dim=-1)
    x32 = x.float()
    y = x32 * (x32.square().mean(-1, keepdim=True) + eps).rsqrt()
    out = (y * (1 + scale.float()) + shift.float()).to(x.dtype)
    return out if gate is None else (out, gate.to(x.dtype))
