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

from functools import partial

import pytest
import torch

from flag_omni import ops


@pytest.fixture
def rand(accelerator):
    generator = torch.Generator(device=accelerator).manual_seed(52)

    def draw(*shape, dtype):
        return torch.randn(shape, device=accelerator, dtype=dtype, generator=generator)

    return draw


@pytest.fixture
def compare(benchmark, request, record_property):
    """Check the benchmark inputs against eager PyTorch before timing."""
    tier = request.config.getoption("--tier")

    def measure(reference, args, kwargs=None, *, path, tol=None):
        name = reference.__name__
        x = args[0]
        kwargs = kwargs or {}
        candidate = partial(ops.get_op(name, tier=tier), *args, **kwargs)
        baseline = partial(reference, *args, **kwargs)
        if tol is None:
            tol = {torch.float32: 2e-5, torch.float16: 0.001, torch.bfloat16: 0.008}[
                x.dtype
            ]
        actual, expected = candidate(), baseline()
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        pairs = (
            zip(actual, expected) if isinstance(actual, tuple) else [(actual, expected)]
        )
        error = max((a.float() - e.float()).abs().max().item() for a, e in pairs)
        record_property("path", path)
        record_property("max_abs", error)
        record_property("tolerance", tol)
        print(f"{name} {tuple(x.shape)} {x.dtype} max_abs={error:.8g}")
        del pairs, actual, expected
        benchmark(baseline, candidate, shape=x.shape, dtype=x.dtype)

    return measure
