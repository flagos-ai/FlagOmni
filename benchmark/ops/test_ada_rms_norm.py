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

from tests.ops.reference.ada_rms_norm import ada_rms_norm as reference

pytestmark = pytest.mark.ada_rms_norm


@pytest.mark.parametrize("b,n,d", [(1, 16, 1024), (8, 64, 2048), (2, 4096, 2048)])
def test_ada_rms_norm(compare, rand, b, n, d):
    x = rand(b, n, d, dtype=torch.bfloat16)
    scale, shift = rand(b, 1, 2, d, dtype=torch.bfloat16).unbind(2)
    compare(reference, (x, scale, shift), path="coefficients")


@pytest.mark.parametrize("b,n,d", [(1, 16, 1024), (8, 64, 2048)])
def test_ada_rms_norm_projection(compare, rand, b, n, d):
    dtype = torch.bfloat16
    args = (rand(b, n, d, dtype=dtype), rand(b, d, dtype=dtype))
    kw = dict(
        cond_weight=rand(3 * d, d, dtype=dtype) * d**-0.5,
        cond_bias=rand(3 * d, dtype=dtype),
    )
    compare(reference, args, kw, path="projection")
