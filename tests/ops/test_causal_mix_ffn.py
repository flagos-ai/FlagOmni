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

from flag_omni import ops
from tests.ops.reference.causal_mix_ffn import causal_mix_ffn as reference
from tests.ops.reference.causal_mix_ffn import ffn_args

from ._utils import check

pytestmark = pytest.mark.causal_mix_ffn


@pytest.mark.parametrize(
    "grid,c,e,starts,dtype,mask",
    [
        ((5, 7, 9), 17, 29, (0, 1, 3), torch.float32, True),
        ((1, 4, 4), 8, 32, (), torch.float32, False),
        ((6, 8, 9), 64, 128, (2, 3, 5), torch.float16, True),
        ((4, 32, 32), 1152, 1152, (0, 2), torch.bfloat16, False),
        ((3, 4, 4), 2240, 256, (1, 2), torch.bfloat16, True),
    ],
)
def test_causal_mix_ffn(accelerator, grid, c, e, starts, dtype, mask, monkeypatch):
    # F.linear and conv2d have different TF32 reductions. Compare both to
    # FP32 under the same math policy, restoring both flags after this test.
    if dtype == torch.float32 and accelerator.type == "cuda":
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    b = 2 if c < 100 else 1
    args, kwargs = ffn_args(accelerator, dtype, grid, c, e, starts, batch=b, bias=mask)
    if mask:
        valid = torch.ones((b, grid[0]), dtype=torch.bool, device=accelerator)
        valid[0, 1] = False
        kwargs["frame_valid_mask"] = valid
        kwargs["down_bias"] = args[0].new_full((c,), 0.125)
    y = ops.causal_mix_ffn(*args, **kwargs)
    target = reference(*args, **kwargs)
    tol = {torch.float32: 3e-5, torch.float16: 0.003, torch.bfloat16: 0.025}[dtype]
    torch.testing.assert_close(y, target, rtol=tol, atol=tol)
    if mask:
        assert torch.count_nonzero(y[0].view(grid[0], -1)[1]) == 0


def test_no_future_chunk_leak(accelerator):
    args, kwargs = ffn_args(accelerator, torch.float32, (5, 3, 3), 16, 32, (0, 2, 4))
    x = args[0]
    original = ops.causal_mix_ffn(*args, **kwargs)
    x[:, 18:].add_(3.0)
    changed = ops.causal_mix_ffn(*args, **kwargs)
    assert torch.equal(original[:, :18], changed[:, :18])
    assert not torch.equal(original[:, 18:], changed[:, 18:])


@pytest.mark.parametrize("k,starts", [(1, ()), (3, (0, 1, 2, 3)), (5, (0, 2))])
def test_temporal_window(rand, accelerator, k, starts, monkeypatch):
    if accelerator.type == "cuda":
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    args, kw = ffn_args(accelerator, torch.float32, (4, 3, 3), 12, 16, starts, batch=2)
    args = (*args[:-1], rand(12, 12, k, 1) * 0.1)
    kw["down_bias"] = rand(12)
    check(ops.causal_mix_ffn(*args, **kw), reference(*args, **kw))
    with pytest.raises(ValueError, match="Chunk"):
        ops.causal_mix_ffn(*args, **dict(kw, chunk_index=[4]))


def test_invalid_inputs(rand):
    x = rand(2, 7, 32)
    with pytest.raises(ValueError, match="grid"):
        ops.causal_mix_ffn(x, x, x, x, x, grid=(1, 1, 6))


def test_registered_cpu_guard():
    x = torch.empty(1, 2, 4)
    with pytest.raises(NotImplementedError, match="CUDA or MUSA"):
        ops.get_op("causal_mix_ffn")(x, x, x, x, x, grid=(1, 1, 2))


@pytest.mark.parametrize("k", [3, 5])
def test_default_is_frame_causal(accelerator, k, rand, monkeypatch):
    if accelerator.type == "cuda":
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    args, kw = ffn_args(accelerator, torch.float32, (5, 3, 3), 16, 32, ())
    del kw["chunk_index"]
    x = args[0]
    args = (*args[:-1], rand(16, 16, k, 1) * 0.1)
    current = ops.causal_mix_ffn(*args, **kw)
    check(current, reference(*args, **kw))
    check(current, ops.causal_mix_ffn(*args, chunk_index=range(5), **kw))
    for cut in range(1, 5):
        future = x.clone()
        future[:, cut * 9 :] += 2.0
        changed = ops.causal_mix_ffn(future, *args[1:], **kw)
        assert torch.equal(current[:, : cut * 9], changed[:, : cut * 9])
    check(
        ops.causal_mix_ffn(*args, chunk_index=(), **kw),
        reference(*args, chunk_index=(), **kw),
    )


def test_autocast_empty_batch(accelerator):
    if accelerator.type != "cuda":
        pytest.skip("CUDA autocast contract")
    args, kw = ffn_args(accelerator, torch.float32, (2, 3, 3), 16, 32, ())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = ops.causal_mix_ffn(*args, **kw)
        empty = ops.causal_mix_ffn(args[0][:0], *args[1:], **kw)
        assert empty.dtype == output.dtype and empty.shape[0] == 0
