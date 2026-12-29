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

"""LightX2V operators; import does not install hooks or load advanced kernels."""

from ..runtime.op_registrar import all_registered_ops, get_op
from .ops.api import (
    packed_swiglu,
    qk_norm_rope,
    residual_rms_norm,
    rms_norm,
    rotary_tables,
    scaled_residual,
)
from .ops.full_attention import full_attention
from .ops.mhc import mhc_pre_norm, mhc_residual_mix
from .ops.ranked_moe import ranked_moe, ranked_moe_route, ranked_moe_workspace_bytes

__all__ = [
    "all_registered_ops",
    "get_op",
    "full_attention",
    "ranked_moe",
    "ranked_moe_route",
    "ranked_moe_workspace_bytes",
    "mhc_pre_norm",
    "mhc_residual_mix",
    "reference_blend",
    "rms_norm",
    "rotary_tables",
    "packed_swiglu",
    "qk_norm_rope",
    "scaled_residual",
    "residual_rms_norm",
    "sage_attention",
]


def reference_blend(sample, prediction, timestep, sigmas, step_index):
    """Call the reference-blend API without importing Triton at package import."""
    if sample.device.type not in ("cuda", "musa"):
        raise NotImplementedError("Reference blend requires CUDA or MUSA")
    from .ops.reference_blend import reference_blend as implementation

    return implementation(sample, prediction, timestep, sigmas, step_index)


def sage_attention(*args, **kwargs):
    """Call the SageAttention API without importing optional kernels at package import."""
    from .ops.sage_attention.api import sage_attention as implementation

    return implementation(*args, **kwargs)
