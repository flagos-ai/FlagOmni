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

from tests.ops.reference.causal_mix_ffn import causal_mix_ffn as reference
from tests.ops.reference.causal_mix_ffn import ffn_args

pytestmark = pytest.mark.causal_mix_ffn


@pytest.mark.parametrize(
    "t,h,c,e",
    [
        (4, 32, 1152, 1152),
        (2, 32, 2240, 2240),
        (2, 64, 1152, 1152),
        (2, 128, 1152, 1152),
    ],
)
def test_causal_mix_ffn(compare, accelerator, t, h, c, e):
    args, kwargs = ffn_args(accelerator, torch.bfloat16, (t, h, h), c, e, (0, t // 2))
    compare(reference, args, kwargs, path="chunked", tol=0.025)


def test_causal_mix_ffn_default(compare, accelerator):
    args, kwargs = ffn_args(accelerator, torch.bfloat16, (4, 32, 32), 1152, 1152, ())
    del kwargs["chunk_index"]
    compare(reference, args, kwargs, path="frame", tol=0.025)
