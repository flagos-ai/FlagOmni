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
from tests.ops.reference.ada_rms_norm import ada_rms_norm as reference

from ._utils import check

pytestmark = pytest.mark.ada_rms_norm


@pytest.mark.parametrize(
    "n,d,dtype,global_cond",
    [
        (16, 1024, torch.bfloat16, True),
        (64, 2048, torch.bfloat16, False),
        (7, 319, torch.float32, True),
        (1, 47, torch.float16, False),
    ],
)
def test_adaptive_rms(rand, n, d, dtype, global_cond):
    x = rand(2, n * 2, d, dtype=dtype)[:, ::2, :]
    scale, shift, gate = rand(
        2, 1 if global_cond else n, 3, d, dtype=torch.float32
    ).unbind(2)
    actual = ops.ada_rms_norm(x, scale, shift, gate=gate, eps=1e-5)
    check(actual, (reference(x, scale, shift, 1e-5), gate.to(dtype)))
    check(
        ops.ada_rms_norm(x, scale[:, 0], shift[:, 0]),
        reference(x, scale[:, :1], shift[:, :1]),
    )


def test_zero_variance_and_empty_tokens(rand):
    # A nonzero constant has a different RMS and standard deviation.
    x = torch.full_like(rand(2, 6, 1024), 2.0)
    zero = torch.zeros_like(x[:, 0])
    for value in (x, x[:, :0]):
        check(
            ops.ada_rms_norm(value, zero, zero),
            reference(value, zero[:, None], zero[:, None]),
        )


def test_invalid_inputs(rand):
    x = rand(2, 7, 32)
    with pytest.raises(ValueError, match="eps"):
        ops.ada_rms_norm(x, x, x, eps=0)
    with torch.enable_grad(), pytest.raises(NotImplementedError, match="inference"):
        ops.ada_rms_norm(x.requires_grad_(), x, x)


def test_registered_cpu_guard():
    x = torch.empty(1, 2, 4)
    with pytest.raises(NotImplementedError, match="CUDA or MUSA"):
        ops.get_op("ada_rms_norm")(x, x, x)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias", [True, False])
def test_openpi_condition_projection(rand, dtype, bias):
    d = 1024
    x, cond = rand(2, 16, d, dtype=dtype), rand(2, 128, dtype=dtype)
    kwargs = dict(
        cond_weight=rand(3 * d, 128, dtype=dtype) / 12,
        cond_bias=rand(3 * d, dtype=dtype) if bias else None,
    )
    actual = ops.ada_rms_norm(x, cond, **kwargs)
    assert actual[1].shape == (2, 1, d)
    check(actual, reference(x, cond, **kwargs))
    with pytest.raises(ValueError, match="shift"):
        ops.ada_rms_norm(x, cond, x, **kwargs)
