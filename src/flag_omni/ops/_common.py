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

"""Input checks, dispatch and conditioning projections shared by public operators."""

import torch
import torch.nn.functional as F

from ..runtime.op_registrar import resolve_kernel

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _portable(name, x, *args, tier):
    device = x.device
    if device.type not in ("cuda", "musa"):
        raise NotImplementedError("A CUDA or MUSA tensor is required")
    grad_enabled = torch.is_grad_enabled()
    for arg in (x, *args):
        if isinstance(arg, torch.Tensor):
            if arg.device != device:
                raise ValueError("All inputs must reside on the same device")
            if grad_enabled and arg.requires_grad:
                raise NotImplementedError("Shared operators are inference-only")
    fn = resolve_kernel(name, device=device, tier=tier)
    if device.type == "cuda" and torch.cuda.current_device() == device.index:
        return fn(x, *args)
    with getattr(torch, device.type).device(device):
        return fn(x, *args)


def _project(condition, weight, bias, batch, outputs, activation):
    if weight is None:
        if bias is not None:
            raise ValueError("bias requires a projection weight")
        return condition
    if (
        condition.ndim != 2
        or condition.shape[0] != batch
        or weight.shape != (outputs, condition.shape[1])
    ):
        raise ValueError("Expected condition [B,C] and projection weight [outputs,C]")
    if bias is not None and bias.shape != (outputs,):
        raise ValueError("Expected one projection bias per output")
    autocast = condition.is_cuda and torch.is_autocast_enabled()
    if not autocast and (
        condition.dtype != weight.dtype
        or (bias is not None and bias.dtype != weight.dtype)
    ):
        raise TypeError("Expected matching projection input, weight and bias dtypes")
    if activation is not None:
        condition = activation(condition)
    return F.linear(condition, weight, bias)
