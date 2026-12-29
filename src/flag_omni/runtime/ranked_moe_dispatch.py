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

"""Resolve the requested expert provider before launching the router."""

from functools import partial
from inspect import signature

from .op_registrar import _load


def expert_kernel(device, backend):
    if backend == "mate_grouped":
        if device.type not in ("musa", "privateuseone"):
            raise NotImplementedError("MATE grouped experts require MUSA")
        import triton

        if triton.runtime.driver.active.get_current_target().arch != 31:
            raise NotImplementedError("MATE grouped experts require MUSA MP31")
        from mate.deep_gemm import m_grouped_bf16_gemm_nt_contiguous

        if not callable(m_grouped_bf16_gemm_nt_contiguous):
            raise NotImplementedError("Missing MATE contiguous BF16 grouped GEMM")
        # The per-token ABI accepts (A, B, output, row owners, alignment).
        signature(m_grouped_bf16_gemm_nt_contiguous).bind(None, None, None, None, 128)
        kernel = _load(
            "runtime.backend._mthreads.lightx2v.ranked_moe", "projected_experts"
        )
        return partial(kernel, grouped=m_grouped_bf16_gemm_nt_contiguous)
    if backend == "flagtree":
        if device.type not in ("cuda", "musa", "privateuseone"):
            raise NotImplementedError("Triton ranked experts require CUDA or MUSA")
        return _load("lightx2v.ops._ranked_experts", "projected_experts")
    raise ValueError(f"Unknown expert provider: {backend}")
