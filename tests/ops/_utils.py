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

import torch


def check(actual, expected):
    if isinstance(expected, tuple):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            check(a, e)
        return
    # FP32 statistics, then one output rounding. Allow one low-precision ULP.
    tol = {torch.float32: 2e-5, torch.float16: 1e-3, torch.bfloat16: 8e-3}[
        expected.dtype
    ]
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


def layer_norm_fp64(x, eps=1e-6):
    """Independent numerical oracle for high-offset, low-variance inputs."""
    values = x.double()
    centered = values - values.mean(dim=-1, keepdim=True)
    return (centered * (centered.square().mean(dim=-1, keepdim=True) + eps).rsqrt()).to(
        x.dtype
    )
