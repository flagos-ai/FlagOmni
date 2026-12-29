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

from flag_omni import ops
from tests.ops.reference.film_conditioning_1d import film_conditioning_1d as reference

from ._utils import check

pytestmark = pytest.mark.film_conditioning_1d


@pytest.mark.parametrize(
    "c,t,dtype",
    [
        (256, 16, torch.float16),
        (1024, 32, torch.float32),
        (35, 13, torch.bfloat16),
        (7, 1, torch.float16),
    ],
)
def test_film(rand, c, t, dtype):
    x = rand(3, c, t, dtype=dtype)
    params = rand(3, 2, c, 1, dtype=dtype)
    a, b = params.unbind(1)
    target = reference(x, a, b)
    check(ops.film_conditioning_1d(x, a, b), target)
    check(ops.film_conditioning_1d(x, params.flatten(1)), target)
    check(ops.film_conditioning_1d(x, params), target)
    check(ops.film_conditioning_1d(x, torch.zeros_like(a), b), b.expand_as(x))


def test_film_condition_encoder(rand):
    x = rand(4, 256, 16, dtype=torch.float16)
    cond = rand(4, 128, dtype=torch.float16)
    w, b = rand(512, 128, dtype=torch.float16) / 12, rand(512, dtype=torch.float16)
    packed = torch.nn.functional.linear(torch.nn.functional.mish(cond), w, b)
    check(
        ops.film_conditioning_1d(x, cond, cond_weight=w, cond_bias=b),
        reference(x, packed),
    )


def test_invalid_inputs(rand):
    x = rand(2, 7, 32)
    with pytest.raises(ValueError, match="FiLM"):
        ops.film_conditioning_1d(x, rand(2, 8), rand(2, 7))


def test_registered_cpu_guard():
    x = torch.empty(1, 2, 4)
    with pytest.raises(NotImplementedError, match="CUDA or MUSA"):
        ops.get_op("film_conditioning_1d")(x, x, x)
