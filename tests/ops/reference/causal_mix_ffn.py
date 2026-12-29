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


def causal_mix_ffn(
    x,
    up_weight,
    depth_weight,
    down_weight,
    temporal_weight,
    *,
    grid,
    chunk_index=None,
    up_bias=None,
    depth_bias=None,
    down_bias=None,
    frame_valid_mask=None,
):
    # ChunkGLUMBConvTemp with SiLU/SiLU and no normalization. Compute
    # temporal convolutions on independent slices to expose boundary leaks.
    b, _, c = x.shape
    t, h, w = grid
    x = x.reshape(b * t, h, w, c).permute(0, 3, 1, 2)
    x = F.silu(F.conv2d(x, up_weight.reshape(-1, c, 1, 1), up_bias))
    x = F.conv2d(x, depth_weight, depth_bias, padding=1, groups=x.size(1))
    value, gate = x.chunk(2, dim=1)
    x = F.conv2d(value * F.silu(gate), down_weight.reshape(c, -1, 1, 1), down_bias)
    x = x.reshape(b, t, c, h * w).transpose(1, 2)
    if frame_valid_mask is not None:
        x = x * frame_valid_mask[:, None, :, None]
    boundaries = (
        list(range(t + 1)) if chunk_index is None else sorted({0, *chunk_index, t})
    )
    radius = temporal_weight.size(2) // 2
    pieces = []
    for i, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])):
        left = max(boundaries[i - 1], lo - radius) if i else 0
        source = x[:, :, left:hi]
        part = F.conv2d(source, temporal_weight, padding=(radius, 0))
        pieces.append(part[:, :, lo - left :])
    out = x + torch.cat(pieces, dim=2)
    if frame_valid_mask is not None:
        out = out * frame_valid_mask[:, None, :, None]
    return out.permute(0, 2, 3, 1).reshape(b, -1, c)


def ffn_args(device, dtype, grid, c, e, starts, *, batch=1, bias=True):
    t, h, w = grid
    gen = torch.Generator(device=device).manual_seed(167)

    def draw(*shape, scale=1.0):
        return torch.randn(*shape, device=device, dtype=dtype, generator=gen) * scale

    args = (
        draw(batch, t * h * w, c),
        draw(2 * e, c, 1, 1, scale=c**-0.5),
        draw(2 * e, 1, 3, 3, scale=1 / 3),
        draw(c, e, 1, 1, scale=e**-0.5),
        draw(c, c, 3, 1, scale=(3 * c) ** -0.5),
    )
    kwargs = dict(grid=grid, chunk_index=starts)
    if bias:
        kwargs.update(up_bias=draw(2 * e, scale=0.1), depth_bias=draw(2 * e, scale=0.1))
    return args, kwargs
