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

"""Select the unquantized dense provider before execution."""

from .capabilities import is_nvidia_sm90


def full_attention_backend(device, dim):
    if device.type == "cuda":
        if not is_nvidia_sm90(device):
            raise NotImplementedError("Full attention on CUDA requires Hopper FA3")
        from .backend._nvidia.lightx2v.hopper.full_attention import attention

        if dim % 8 or dim > 256:
            raise ValueError("FA3 requires head dimension divisible by 8 and <= 256")
        return attention
    if device.type in ("musa", "privateuseone"):
        from .backend._mthreads.lightx2v.full_attention import attention

        return attention
    raise NotImplementedError("Full attention requires Hopper FA3 or MUSA MATE")
