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

"""Check the shared namespace and its lazy import boundary on CPU."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from flag_omni import ops


def test_registry_matches_shared_exports():
    path = Path(__file__).resolve().parents[2] / "conf" / "operators.yaml"
    entries = yaml.safe_load(path.read_text())["ops"]
    shared = sorted(e["id"] for e in entries if e["from"] == ["shared"])
    assert shared == ops.all_registered_ops()
    assert set(ops.__all__) == {"get_op", "all_registered_ops", *shared}
    for name in shared:
        public = ops.get_op(name)
        assert public is getattr(ops, name)
        assert public.__module__ == f"flag_omni.ops.{name}"
    with pytest.raises(ValueError, match="Unknown"):
        ops.get_op("rms_norm")
    with pytest.raises(ValueError, match="tier"):
        ops.get_op("ada_rms_norm", tier="sm90")


def test_shared_lookup_is_lazy_and_independent():
    script = """
import sys
from flag_omni import ops
for name in ops.all_registered_ops():
    assert callable(ops.get_op(name))
assert "flag_omni.lightx2v" not in sys.modules
assert "triton" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)
