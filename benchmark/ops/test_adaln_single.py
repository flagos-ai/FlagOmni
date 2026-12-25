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

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.adaln_single


def adaln_single(x, projection, table, *, weight=None, bias=None):
    """LightX2V arithmetic for the attention branch with optional projection."""
    if weight is not None:
        projection = F.linear(F.silu(projection), weight, bias).view(
            x.size(0), 1, 6, x.size(-1)
        )
    shift, scale, gate, *_ = (projection + table).unbind(2)
    norm = F.layer_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)
    result = norm.float() * (1 + scale.float()) + shift.float()
    return result.to(x.dtype), gate


@pytest.mark.parametrize(
    "b,n,d,dtype,token",
    [
        (2, 256, 1024, torch.float16, False),
        (1, 4096, 2048, torch.bfloat16, False),
        (1, 1024, 2048, torch.bfloat16, True),
    ],
)
def test_adaln_single(compare, rand, b, n, d, dtype, token):
    args = (
        rand(b, n, d, dtype=dtype),
        rand(b, n if token else 1, 6, d, dtype=dtype),
        rand(6, d, dtype=dtype),
    )
    compare(adaln_single, args, path="shared")


def test_adaln_single_projection(compare, rand):
    dtype = torch.bfloat16
    b, n, d = 2, 256, 1024
    args = (
        rand(b, n, d, dtype=dtype),
        rand(b, d, dtype=dtype),
        rand(6, d, dtype=dtype),
    )
    kw = dict(
        weight=rand(6 * d, d, dtype=dtype) * d**-0.5, bias=rand(6 * d, dtype=dtype)
    )
    compare(adaln_single, args, kw, path="projection")
