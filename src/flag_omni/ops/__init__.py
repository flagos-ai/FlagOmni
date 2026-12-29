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

"""Framework-independent operators with lazy kernel imports."""

from ..runtime.op_registrar import all_shared_ops as all_registered_ops
from ..runtime.op_registrar import get_shared_op as get_op
from .ada_rms_norm import ada_rms_norm
from .adaln_single import adaln_single
from .adaln_zero import adaln_zero
from .causal_mix_ffn import causal_mix_ffn
from .film_conditioning_1d import film_conditioning_1d

__all__ = [
    "all_registered_ops",
    "get_op",
    "ada_rms_norm",
    "adaln_single",
    "adaln_zero",
    "causal_mix_ffn",
    "film_conditioning_1d",
]
