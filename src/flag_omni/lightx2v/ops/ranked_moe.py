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

"""Rank independent expert groups with an FP32 router and BF16 SwiGLU7."""

import logging
import math

import torch
import torch.nn.functional as F

from ...runtime.ranked_moe_dispatch import expert_kernel

logger = logging.getLogger(__name__)


def _check_router(tokens, gate, bias, topk, score_func, normalize, scale, eps):
    if tokens.ndim != 3 or gate.ndim != 3:
        raise ValueError("Expected tokens [T,H,D] and gate [H,E,D]")
    if tokens.device.type not in ("cpu", "cuda", "musa", "privateuseone"):
        raise NotImplementedError("The routing API requires CPU, CUDA or MUSA")
    tensors = (tokens, gate, bias)
    if any(t.device != tokens.device for t in tensors):
        raise ValueError("Router inputs must be on the same device")
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise NotImplementedError("Ranked MoE is inference-only")
    if (
        tokens.dtype != torch.bfloat16
        or gate.dtype != torch.float32
        or bias.dtype != torch.float32
    ):
        raise TypeError("Expected BF16 tokens and FP32 gate and bias")
    _, h, d = tokens.shape
    e = gate.shape[1]
    if min(h, d, e) <= 0 or gate.shape != (h, e, d) or bias.shape != (h, e):
        raise ValueError("Expected nonempty gate [H,E,D] and bias [H,E]")
    if type(topk) is not int or not 1 <= topk <= e <= 2**31 - 1:
        raise ValueError("Expected 1 <= topk <= experts <= INT32_MAX")
    if score_func not in ("sigmoid", "softmax") or not isinstance(normalize, bool):
        raise ValueError("Expected sigmoid or softmax scoring and bool normalize")
    if not math.isfinite(scale) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected finite scale and positive finite eps")


def ranked_moe_route(
    tokens,
    gate,
    bias,
    topk,
    *,
    score_func="sigmoid",
    normalize=False,
    scale=1.0,
    eps=1e-12,
):
    """Return local INT32 expert IDs and FP32 weights, both [H,T,K].

    The BF16 tokens [T,H,D], FP32 gate [H,E,D] and FP32 bias [H,E] can
    be strided. Bias affects selection only. As in torch.topk(sorted=False),
    the order and choice among tied experts are unspecified. A single selected
    expert keeps its unnormalized score even when normalize is true.
    """
    logger.debug("L2V RANKED_MOE_ROUTE")
    _check_router(tokens, gate, bias, topk, score_func, normalize, scale, eps)
    return _route(tokens, gate, bias, topk, score_func, normalize, scale, eps)


def _route(tokens, gate, bias, topk, score_func, normalize, scale, eps):
    # Keep the ATen FP32 router, including its tie behavior and rounding.
    if not tokens.shape[0]:
        shape = (tokens.shape[1], 0, topk)
        return (
            tokens.new_empty(shape, dtype=torch.int32),
            tokens.new_empty(shape, dtype=torch.float32),
        )
    with torch.autocast(tokens.device.type, enabled=False):
        logits = torch.bmm(tokens.float().transpose(0, 1), gate.transpose(1, 2))
        scores = logits.softmax(-1) if score_func == "softmax" else logits.sigmoid()
        ids = torch.topk(scores + bias[:, None], topk, dim=-1, sorted=False).indices
        weights = scores.gather(-1, ids)
        if normalize and topk > 1:
            weights = F.normalize(weights, p=1, dim=-1, eps=eps)
        return ids.int().contiguous(), (weights * scale).contiguous()


def ranked_moe_workspace_bytes(
    tokens, heads, topk, head_dim, inter, experts, *, backend="flagtree"
):
    """Estimate transient bytes for one chunk, without device imports or reads.

    Covers the FP32 router, grouping and BF16 projection buffers. Input/output
    storage, allocator rounding and vendor-internal scratch are not included.
    No persistent workspace, token limit or deployment budget is imposed.
    """
    dims = (tokens, heads, topk, head_dim, inter, experts)
    if any(type(d) is not int for d in dims) or tokens < 0 or min(dims[1:]) < 1:
        raise ValueError(
            "Expected nonnegative token count and positive integer dimensions"
        )
    if topk > experts or backend not in ("mate_grouped", "flagtree"):
        raise ValueError("Invalid topk or ranked MoE backend")
    if not tokens:
        return 0
    rows = tokens * heads * topk
    groups = heads * experts
    # FP32 cast + logits, scores and biased selection; allow for top-k indices.
    router = tokens * heads * (4 * head_dim + 16 * experts) + rows * 56
    grouping = rows * 56 + (groups + 1) * 24
    if backend == "mate_grouped":
        # Padded X, GU, Act, Y and INT32 owner for every possible 128-row tile.
        padded = ((rows + 127) // 128 + groups) * 128
        projections = padded * (4 * head_dim + 6 * inter + 4)
    else:
        projections = rows * (2 * inter + 2 * head_dim)
    return max(router, grouping + projections)


def ranked_moe(
    tokens,
    gate,
    bias,
    w13,
    w2,
    topk,
    *,
    score_func="sigmoid",
    normalize=False,
    scale=1.0,
    eps=1e-12,
    backend="flagtree",
    workspace_limit=None,
):
    """Route and run one local, unquantized multi-head expert shard.

    Router arguments follow ranked_moe_route. Contiguous BF16 expert weights
    are [H*E,2*I,D] (interleaved gate/value pairs) and [H*E,D,I]. Returns
    independent contiguous BF16 [T,H,D]. All temporaries are call-local on
    the current stream. The caller owns chunking and optional byte admission.
    No cross-device exchange, shared experts or residual are performed.
    """
    logger.debug("L2V RANKED_MOE backend=%s", backend)
    _check_router(tokens, gate, bias, topk, score_func, normalize, scale, eps)
    t, h, d = tokens.shape
    e = gate.shape[1]
    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError("Expected three-dimensional expert weights")
    i = w2.shape[2]
    if w13.shape != (h * e, 2 * i, d) or w2.shape != (h * e, d, i):
        raise ValueError("Expected W13 [H*E,2I,D] and W2 [H*E,D,I]")
    if any(w.device != tokens.device or not w.is_contiguous() for w in (w13, w2)):
        raise ValueError("Expected contiguous expert weights on the token device")
    if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise TypeError("Expert weights must be BF16")
    if torch.is_grad_enabled() and (w13.requires_grad or w2.requires_grad):
        raise NotImplementedError("Ranked MoE is inference-only")
    required = ranked_moe_workspace_bytes(t, h, topk, d, i, e, backend=backend)
    if workspace_limit is not None:
        if type(workspace_limit) is not int or workspace_limit < 0:
            raise ValueError("Invalid expert workspace limit")
        if required > workspace_limit:
            raise ValueError(
                f"Ranked MoE needs {required} bytes of estimated workspace"
            )
    rows = t * h * topk
    if h * e >= 2**30 or rows >= 2**30 or max(d, i) > 65535 * 64:
        raise ValueError("Expert grouping or launch exceeds kernel index range")
    if backend == "mate_grouped":
        padded = ((rows + 127) // 128 + h * e) * 128
        if padded >= 2**31 or padded * i > 512 * (2**31 - 1):
            raise ValueError("MATE padded expert layout exceeds kernel index range")
    if tokens.device.type not in ("cuda", "musa", "privateuseone"):
        raise NotImplementedError("Ranked experts require CUDA or MUSA")
    if backend == "mate_grouped" and tokens.device.type == "cuda":
        raise NotImplementedError("MATE grouped experts require MUSA")
    if not t:
        return tokens.new_empty(tokens.shape)
    with getattr(torch, tokens.device.type).device(tokens.device):
        execute = expert_kernel(tokens.device, backend)
        x = tokens.contiguous()
        ids, weights = _route(x, gate, bias, topk, score_func, normalize, scale, eps)
        return execute(x, w13, w2, ids, weights)
