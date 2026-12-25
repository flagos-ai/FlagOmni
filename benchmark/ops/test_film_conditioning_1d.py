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

from tests.ops.reference.film_conditioning_1d import film_conditioning_1d as reference

pytestmark = pytest.mark.film_conditioning_1d


@pytest.mark.parametrize(
    "b,c,t,dtype",
    [
        (1, 256, 16, torch.float16),
        (32, 512, 32, torch.float32),
        (128, 1024, 32, torch.float16),
    ],
)
@pytest.mark.parametrize("path", ["coefficients", "projection"])
def test_film_conditioning_1d(compare, rand, b, c, t, dtype, path):
    x = rand(b, c, t, dtype=dtype)
    if path == "coefficients":
        compare(reference, (x, rand(b, 2 * c, dtype=dtype)), path=path)
    else:
        cond = rand(b, 256, dtype=dtype)
        kw = dict(
            cond_weight=rand(2 * c, 256, dtype=dtype) / 16,
            cond_bias=rand(2 * c, dtype=dtype),
        )
        compare(reference, (x, cond), kw, path=path)
