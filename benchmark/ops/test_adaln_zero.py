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

pytestmark = pytest.mark.adaln_zero


def adaln_zero(x, condition, weight, bias):
    """Diffusers eager baseline, including SiLU and the six-way projection."""
    params = F.linear(F.silu(condition), weight, bias)
    shift, scale, gate, ff_shift, ff_scale, ff_gate = params.chunk(6, dim=1)
    norm = F.layer_norm(x, (x.shape[-1],), eps=1e-6)
    y = norm * (1 + scale[:, None]) + shift[:, None]
    return y, gate, ff_shift, ff_scale, ff_gate


@pytest.mark.parametrize(
    "b,n,d,dtype",
    [
        (2, 256, 1024, torch.bfloat16),
        (1, 1024, 2048, torch.float32),
        (1, 4096, 3072, torch.bfloat16),
    ],
)
def test_adaln_zero(compare, rand, b, n, d, dtype):
    args = (
        rand(b, n, d, dtype=dtype),
        rand(b, d, dtype=dtype),
        rand(6 * d, d, dtype=dtype) * d**-0.5,
        rand(6 * d, dtype=dtype),
    )
    compare(
        adaln_zero,
        args,
        path="projection",
        tol=0.0 if dtype == torch.bfloat16 else 2e-5,
    )
