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
from tests.ops.reference.adaln_zero import adaln_zero as reference

from ._utils import check, layer_norm_fp64

pytestmark = pytest.mark.adaln_zero


@pytest.mark.parametrize(
    "d,dtype", [(1024, torch.bfloat16), (5120, torch.float32), (319, torch.float16)]
)
def test_zero_projected(rand, d, dtype):
    x = rand(2, 13, d, dtype=dtype)
    cond = rand(2, 64, dtype=dtype)
    w = rand(6 * d, 64, dtype=dtype) * 0.125
    bias = rand(6 * d, dtype=dtype)
    check(ops.adaln_zero(x, cond, w, bias), reference(x, cond, w, bias))
    # Zero-initialized projection produces zero gates and unmodulated LN.
    w.zero_()
    check(ops.adaln_zero(x, cond, w), reference(x, cond, w))


@pytest.mark.parametrize("per_token", [True, False])
def test_zero_precomputed(rand, per_token):
    x = rand(2, 23, 257)
    p = rand(2, 23, 6, 257) if per_token else rand(2, 6 * 257)
    check(ops.get_op("adaln_zero")(x, p), reference(x, p))


def test_zero_variance_and_empty_tokens(rand):
    x = torch.full_like(rand(2, 6, 1024), 2.0)
    p = x.new_zeros(2, 6 * 1024)
    for value in (x, x[:, :0]):
        check(ops.adaln_zero(value, p), reference(value, p))


def test_invalid_inputs(rand):
    x = rand(2, 7, 32)
    with pytest.raises(ValueError, match="projection"):
        ops.adaln_zero(x, rand(2, 5, 32))


def test_registered_cpu_guard():
    x = torch.empty(1, 2, 4)
    with pytest.raises(NotImplementedError, match="CUDA or MUSA"):
        ops.get_op("adaln_zero")(x, x)


@pytest.mark.parametrize("d", [1024, 1280, 3072, 5120])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_constant_rows(accelerator, d, dtype):
    values = torch.tensor(
        [1.1, -3.14159, 101.1, 1000.123], device=accelerator, dtype=dtype
    )
    x = values[:, None, None].expand(-1, 2, d).contiguous()
    p = x.new_zeros(x.size(0), 6 * d)
    actual = ops.adaln_zero(x, p)[0]
    torch.testing.assert_close(actual, torch.zeros_like(x), rtol=0, atol=0)


@pytest.mark.parametrize("d,offset", [(1280, 1.1), (3072, -101.1), (5120, 1000.123)])
def test_tiny_variance(rand, d, offset):
    x = rand(2, 3, d) * 1e-4 + offset
    p = x.new_zeros(2, 6 * d)
    actual = ops.adaln_zero(x, p)[0]
    check(actual, layer_norm_fp64(x))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_diffusers_low_precision(rand, dtype):
    b, n, d = 2, 256, 1024
    x = rand(b, n, d, dtype=dtype)
    p = rand(b, 6 * d, dtype=dtype)
    for condition in (
        p,
        p.view(b, 6, d),
        p.view(b, 1, 6, d),
        rand(b, n, 6, d, dtype=dtype),
    ):
        actual = ops.adaln_zero(x, condition)
        expected = reference(x, condition)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_autocast_projection(rand, accelerator):
    if accelerator.type != "cuda":
        pytest.skip("CUDA autocast contract")
    d = 1024
    cond, w, bias = rand(2, 128), rand(6 * d, 128) / 12, rand(6 * d)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for dtype in (torch.bfloat16, torch.float32):
            x = rand(2, 17, d, dtype=dtype)
            check(ops.adaln_zero(x, cond, w, bias), reference(x, cond, w, bias))
