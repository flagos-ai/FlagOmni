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
from tests.ops.reference.adaln_single import adaln_single as reference

from ._utils import check, layer_norm_fp64

pytestmark = pytest.mark.adaln_single


@pytest.mark.parametrize(
    "n,d,dtype,token",
    [
        (16, 1024, torch.bfloat16, False),
        (77, 1280, torch.float16, True),
        (4, 95, torch.float32, True),
        (2, 5120, torch.bfloat16, False),
    ],
)
def test_single_both_branches(rand, n, d, dtype, token):
    x = rand(2, n, d, dtype=dtype)
    p = rand(2, n, 6, d, dtype=dtype) if token else rand(2, 6 * d, dtype=dtype)
    for branch in ("msa", "mlp"):
        for table in (rand(6, d, dtype=dtype), rand(1, 6, d, dtype=dtype)):
            check(
                ops.adaln_single(x, p, table, branch),
                reference(x, p, table, branch),
            )


def test_single_condition_projection(rand):
    x = rand(2, 19, 384, dtype=torch.bfloat16)
    emb = rand(2, 128, dtype=torch.bfloat16)
    w, b = rand(2304, 128, dtype=torch.bfloat16) / 12, rand(2304, dtype=torch.bfloat16)
    table = rand(6, 384, dtype=torch.bfloat16)
    shared = torch.nn.functional.linear(torch.nn.functional.silu(emb), w, b)
    check(
        ops.adaln_single(x, emb, table, weight=w, bias=b),
        reference(x, shared, table),
    )


def test_zero_variance_and_empty_tokens(rand):
    x = torch.full_like(rand(2, 6, 1024), 2.0)
    p = x.new_zeros(2, 6 * 1024)
    table = x.new_zeros(6, 1024)
    for value in (x, x[:, :0]):
        check(ops.adaln_single(value, p, table), reference(value, p, table))


def test_invalid_inputs(rand):
    x = rand(2, 7, 32)
    with pytest.raises(ValueError, match="branch"):
        ops.adaln_single(x, rand(2, 6, 32), rand(6, 32), "invalid")


def test_registered_cpu_guard():
    x = torch.empty(1, 2, 4)
    with pytest.raises(NotImplementedError, match="CUDA or MUSA"):
        ops.get_op("adaln_single")(x, x, x)


@pytest.mark.parametrize("d", [1024, 1280, 3072, 5120])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_constant_rows(accelerator, d, dtype):
    values = torch.tensor(
        [1.1, -3.14159, 101.1, 1000.123], device=accelerator, dtype=dtype
    )
    x = values[:, None, None].expand(-1, 2, d).contiguous()
    p = x.new_zeros(x.size(0), 6 * d)
    actual = ops.adaln_single(x, p, x.new_zeros(6, d))[0]
    torch.testing.assert_close(actual, torch.zeros_like(x), rtol=0, atol=0)


@pytest.mark.parametrize("d,offset", [(1280, 1.1), (3072, -101.1), (5120, 1000.123)])
def test_tiny_variance(rand, d, offset):
    x = rand(2, 3, d) * 1e-4 + offset
    p = x.new_zeros(2, 6 * d)
    actual = ops.adaln_single(x, p, x.new_zeros(6, d))[0]
    check(actual, layer_norm_fp64(x))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_autocast_table_promotion(rand, accelerator, dtype, input_dtype):
    if accelerator.type != "cuda":
        pytest.skip("CUDA autocast contract")
    d = 1280
    x, cond = rand(2, 16, d, dtype=input_dtype), rand(2, 128)
    weight, bias, table = rand(6 * d, 128) / 12, rand(6 * d), rand(6, d)
    with torch.autocast("cuda", dtype=dtype):
        projected = torch.nn.functional.linear(
            torch.nn.functional.silu(cond), weight, bias
        )
        for branch in ("msa", "mlp"):
            actual = ops.adaln_single(x, cond, table, branch, weight=weight, bias=bias)
            assert actual[0].dtype == input_dtype and actual[1].dtype == torch.float32
            check(actual, reference(x, projected, table, branch))
        for value in (x, x[:, :0]):
            check(
                ops.adaln_single(value, projected, table),
                reference(value, projected, table),
            )
