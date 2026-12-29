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

"""Generic < vendor < architecture resolution, without eager optional imports."""

from functools import lru_cache
from importlib import import_module

from .capabilities import is_nvidia_sm90

_SHARED_OPERATORS = {
    "ada_rms_norm",
    "adaln_single",
    "adaln_zero",
    "causal_mix_ffn",
    "film_conditioning_1d",
}

_OPERATORS = {
    "full_attention": ("lightx2v.ops.full_attention", "full_attention"),
    "ranked_moe": ("lightx2v.ops.ranked_moe", "ranked_moe"),
    "ranked_moe_route": ("lightx2v.ops.ranked_moe", "ranked_moe_route"),
    "ranked_moe_workspace_bytes": (
        "lightx2v.ops.ranked_moe",
        "ranked_moe_workspace_bytes",
    ),
    "mhc_pre_norm": ("lightx2v.ops.mhc_kernels", "pre_norm"),
    "mhc_residual_mix": ("lightx2v.ops.mhc_kernels", "residual_mix"),
    "sage_attention": ("lightx2v.ops.sage_attention.api", "sage_attention"),
    "rotary_tables": (
        "runtime.backend._nvidia.lightx2v.hopper.rotary_tables",
        "rotary_position_tables",
    ),
    "reference_blend": ("lightx2v.ops.reference_blend", "reference_blend"),
    "rms_norm": ("lightx2v.ops.rms_norm.baseline", "rms_norm_baseline"),
    "packed_swiglu": ("lightx2v.ops.fusions.swiglu", "swiglu"),
    "qk_norm_rope": ("lightx2v.ops.fusions.qk_norm_rope", "qk_norm_rope"),
    "scaled_residual": ("lightx2v.ops.fusions.residual", "residual"),
    "residual_rms_norm": ("lightx2v.ops.fusions.residual_norm", "residual_norm"),
}


def all_shared_ops():
    return sorted(_SHARED_OPERATORS)


def _check_shared(name, device, tier):
    if name not in _SHARED_OPERATORS:
        raise ValueError(f"Unknown shared operator: {name}")
    if tier not in ("auto", "baseline"):
        raise ValueError("Shared operators support only the auto and baseline tiers")
    if device is not None and device.type not in ("cuda", "musa"):
        raise NotImplementedError("Shared operators require CUDA or MUSA")


def get_shared_op(name, *, device=None, tier=None):
    """Look up a public function without importing model adapters or Triton."""
    _check_shared(name, device, "baseline" if tier is None else tier)
    return _load(f"ops.{name}", name)


def all_registered_ops():
    return sorted(_OPERATORS)


@lru_cache(maxsize=32)
def _load(module, symbol):
    # Exceptions are not cached and no fallback is attempted after execution.
    return getattr(import_module("flag_omni." + module), symbol)


def resolve_kernel(name, *, device=None, tier="baseline"):
    """Resolve before allocation/launch. Only RMS has distinct advanced kernels.

    VAE fusions currently share their ordinary-Triton implementation across all
    feature budgets. This is reuse, not an unmeasured vendor optimization.
    """
    if name in _SHARED_OPERATORS:
        _check_shared(name, device, tier)
        return _load(f"ops.{name}", "_impl")
    if name not in _OPERATORS:
        raise ValueError(f"Unknown LightX2V operator: {name}")
    if tier not in ("auto", "baseline", "tle", "sm90"):
        raise ValueError("tier must be auto, baseline, tle, or sm90")
    if name in ("mhc_pre_norm", "mhc_residual_mix") and tier not in (
        "baseline",
        "auto",
    ):
        raise ValueError("Only the portable mHC tier is available")
    if device is None:
        if tier != "baseline":
            raise ValueError("A device is required for capability-based selection")
    elif device.type not in ("cuda", "musa") and not (
        device.type == "privateuseone" and name in ("mhc_pre_norm", "mhc_residual_mix")
    ):
        raise NotImplementedError("LightX2V kernels require a CUDA or MUSA device")
    if name == "rotary_tables" and not is_nvidia_sm90(device):
        raise NotImplementedError(
            "Native-order H3 FP64 frequency tables are validated on SM90 only"
        )
    if name == "rms_norm":
        if tier == "auto":
            if device is not None and device.type == "cuda":
                tier = "sm90" if is_nvidia_sm90(device) else "baseline"
            else:
                tier = "baseline"
        if tier == "sm90":
            if not is_nvidia_sm90(device):
                raise NotImplementedError(
                    "The SM90 RMS implementation requires CUDA SM90"
                )
            return _load(
                "runtime.backend._nvidia.lightx2v.hopper.rms_norm", "rms_norm_sgl"
            )
        if tier == "tle":
            if device is None or device.type != "musa":
                raise NotImplementedError(
                    "The packaged TLE RMS backend targets MUSA S5000"
                )
            return _load("runtime.backend._mthreads.lightx2v.tle", "rms_norm_tle")
    return _load(*_OPERATORS[name])


def get_op(name, *, device=None, tier=None):
    """Return a validated public API, never an unchecked private kernel wrapper."""
    from functools import partial

    if name not in _OPERATORS:
        raise ValueError(f"Unknown LightX2V operator: {name}")
    if name in (
        "full_attention",
        "ranked_moe",
        "ranked_moe_route",
        "ranked_moe_workspace_bytes",
    ):
        if (
            name in ("full_attention", "ranked_moe")
            and device is not None
            and device.type not in ("cuda", "musa", "privateuseone")
        ):
            raise NotImplementedError(f"{name} requires CUDA or MUSA")
        if tier is not None:
            raise ValueError(f"{name} does not accept a kernel tier")
        from .. import lightx2v

        return getattr(lightx2v, name)
    if name.startswith("sage_attention"):
        if tier is not None:
            raise ValueError(
                "SageAttention selects its backend automatically; pass "
                "pv_dtype and optional quantization metadata to sage_attention"
            )
        if device is not None and device.type not in ("cuda", "musa"):
            raise NotImplementedError("SageAttention requires CUDA or MUSA")
        from .. import lightx2v

        return getattr(lightx2v, name)
    if name in ("mhc_pre_norm", "mhc_residual_mix"):
        if tier not in (None, "auto", "baseline"):
            raise ValueError("Only the portable mHC tier is available")
        if device is not None and device.type not in ("cuda", "musa", "privateuseone"):
            raise NotImplementedError("mHC requires CUDA or MUSA")
        from .. import lightx2v

        return getattr(lightx2v, name)
    if tier is None:
        tier = "baseline"
    if tier not in ("auto", "baseline", "tle", "sm90"):
        raise ValueError("tier must be auto, baseline, tle, or sm90")
    if device is not None and device.type not in ("cuda", "musa"):
        raise NotImplementedError("LightX2V kernels require CUDA or MUSA")
    if name == "reference_blend":
        from ..lightx2v import reference_blend

        return reference_blend
    from ..lightx2v.ops import api

    return partial(getattr(api, name), tier=tier)
