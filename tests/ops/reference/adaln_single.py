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


def adaln_single(x, projection, table, branch="msa", eps=1e-6):
    if projection.ndim == 2:
        projection = projection.view(x.size(0), 1, 6, x.size(-1))
    elif projection.ndim == 3:
        projection = projection.unsqueeze(1)
    p = projection + table
    start = 0 if branch == "msa" else 3
    shift, scale, gate = p[:, :, start : start + 3].unbind(2)
    y = F.layer_norm(x, (x.size(-1),), eps=eps).to(x.dtype)
    return (y.float() * (1 + scale.float()) + shift.float()).to(x.dtype), gate
