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
import torch.nn.functional as F

from ._common import _portable, _project


def adaln_single(
    x,
    projection,
    table,
    branch="msa",
    eps=1e-6,
    *,
    weight=None,
    bias=None,
    tier="baseline",
):
    """Return modulated LayerNorm and gate for the msa or mlp triplet.

    Pass a shared projection, or an embedding and the shared SiLU/Linear
    projection weights. Reuse the projection across layers for inference.
    """
    return _portable(
        "adaln_single", x, projection, table, branch, eps, weight, bias, tier=tier
    )


def _impl(x, projection, table, branch, eps, weight, bias):
    from ._norm_common import _global_norm, _norm, _six, _validate

    _validate(x, eps, projection, table, weight, bias)
    b, n, d = x.shape
    if table.shape not in ((6, d), (1, 6, d)) or not table.is_contiguous():
        raise ValueError("Expected contiguous bias table [6,D] or [1,6,D]")
    if branch not in ("msa", "mlp"):
        raise ValueError("branch must be msa or mlp")
    projection = _project(projection, weight, bias, x.shape[0], 6 * d, F.silu)
    start = 0 if branch == "msa" else 3
    if (
        x.dtype != torch.float32
        and b * n
        and projection.is_contiguous()
        and projection.shape in ((b, 6 * d), (b, 6, d), (b, 1, 6, d))
    ):
        return _global_norm(x, projection, eps, table, start)
    shift, scale, gate = _six(projection, *x.shape)[start : start + 3]
    return _norm(x, scale, shift, eps, table=table.view(6, d)[start:], gate=gate)
