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


def film_conditioning_1d(x, scale, bias=None, *, cond_weight=None, cond_bias=None):
    if cond_weight is not None:
        scale = F.linear(F.mish(scale), cond_weight, cond_bias)
    if bias is None:
        scale, bias = scale.reshape(x.size(0), 2, x.size(1)).unbind(1)
    return scale.view(*x.shape[:2], 1) * x + bias.view(*x.shape[:2], 1)
