# Conditioning and chunk-causal Mix-FFN

These five portable inference operators are exported from `flag_omni.ops`.
They use the current device stream, accept CUDA or MUSA tensors, and have
no model hooks or weight cache. The tests in this change target FlagTree on
CUDA. The implementations use Triton for the fused computation and PyTorch
for dense projections, native low-precision LayerNorm and the temporal matrix
product.

Use `ops.all_registered_ops()` to list the shared operators and
`ops.get_op(name)` to retrieve a public function. These lookups do not load
a model framework or compile a kernel. The shared implementations support
the `baseline` and `auto` tiers.

## Files by operator

Each implementation contains its public function and the operator-specific
computation. The adaptive norms use the same Triton reduction in
[`_norm_common.py`](../src/flag_omni/ops/_norm_common.py).
[`_common.py`](../src/flag_omni/ops/_common.py) handles device checks,
dispatch and linear projections.

| Operator | Implementation | PyTorch reference | Accuracy | Performance |
| --- | --- | --- | --- | --- |
| `ada_rms_norm` | [Source](../src/flag_omni/ops/ada_rms_norm.py) | [Reference](../tests/ops/reference/ada_rms_norm.py) | [Tests](../tests/ops/test_ada_rms_norm.py) | [Benchmark](../benchmark/ops/test_ada_rms_norm.py) |
| `adaln_single` | [Source](../src/flag_omni/ops/adaln_single.py) | [Reference](../tests/ops/reference/adaln_single.py) | [Tests](../tests/ops/test_adaln_single.py) | [Benchmark](../benchmark/ops/test_adaln_single.py) |
| `adaln_zero` | [Source](../src/flag_omni/ops/adaln_zero.py) | [Reference](../tests/ops/reference/adaln_zero.py) | [Tests](../tests/ops/test_adaln_zero.py) | [Benchmark](../benchmark/ops/test_adaln_zero.py) |
| `causal_mix_ffn` | [Source](../src/flag_omni/ops/causal_mix_ffn.py) | [Reference](../tests/ops/reference/causal_mix_ffn.py) | [Tests](../tests/ops/test_causal_mix_ffn.py) | [Benchmark](../benchmark/ops/test_causal_mix_ffn.py) |
| `film_conditioning_1d` | [Source](../src/flag_omni/ops/film_conditioning_1d.py) | [Reference](../tests/ops/reference/film_conditioning_1d.py) | [Tests](../tests/ops/test_film_conditioning_1d.py) | [Benchmark](../benchmark/ops/test_film_conditioning_1d.py) |

## Adaptive normalization

Use `x[B,N,D]` with a unit final stride and `1 <= D <= 16384`. Inputs are
FP16, BF16 or FP32. Epsilon defaults to 1e-6. The normalization has no
learned affine weight. FP32 AdaLN reduces differences from a row anchor so
constant rows have an exactly zero residual even at non-power-of-two widths.
For FP16 and BF16 AdaLN, native PyTorch LayerNorm preserves the same rounding
as the upstream implementations. The Triton modulation kernels can reuse the
fresh result buffer. They do not overwrite the inputs.

- `ada_rms_norm(x, scale, shift=None, eps=1e-6, *, gate=None, cond_weight=None, cond_bias=None)` computes
  `x * rsqrt(mean(x²) + eps) * (1 + scale) + shift`. Conditions can have shape
  `[B,D]`, `[B,1,D]` or `[B,N,D]`. Passing a gate returns a pair with the gate
  in the input dtype, preserving a singleton token axis for broadcast.
  RMS statistics and affine modulation use FP32. For the complete conditional
  path, call `ops.ada_rms_norm(x, cond, cond_weight=w, cond_bias=b)` with
  `cond[B,C]`, `w[3D,C]` and optional `b[3D]`. One linear projection
  supplies scale, shift and gate in that order. The result is a pair of
  tensors with shapes `[B,N,D]` and `[B,1,D]`. Do not pass separate
  shift or gate tensors in this mode.
  See [openpi](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py#L66-L104).
- `adaln_zero(x, condition, weight=None, bias=None, eps=1e-6)` supports raw
  `[B,C]` conditions with weights `[6D,C]` and optional bias `[6D]` or a
  precomputed projection. It returns the modulated LayerNorm result,
  attention gate, MLP shift, MLP scale and MLP gate. Global auxiliary outputs
  have shape `[B,D]` for 2D/3D projection inputs. A 4D projection retains
  the token axis. The caller owns parameter initialization and residuals.
  The factor `1 + scale` rounds to the scale dtype. The product rounds to
  the promoted LayerNorm and scale dtype before the shift is added.
  CUDA autocast can yield FP32 LayerNorm output and a low-precision projection.
  See [Diffusers](https://github.com/huggingface/diffusers/blob/e4de37173a69081565cd9f93feb7861351122423/src/diffusers/models/normalization.py#L130-L170).
- `adaln_single(x, projection, table, branch="msa", eps=1e-6, *, weight=None, bias=None)`
  adds a contiguous per-layer `[6,D]` or `[1,6,D]` table using PyTorch dtype
  promotion. A BF16 projection plus an FP32 table gives FP32 coefficients and
  gate, including under CUDA autocast. The LayerNorm result is cast to the
  input dtype before FP32 modulation. Returns the modulated result in the
  input dtype and the `msa` or `mlp` gate of shape `[B,1,D]` or `[B,N,D]`.
  See [LingBot-VA](https://github.com/ModelTC/LightX2V/blob/986a70b09a0a425c3d49dfcdcfec0e6ecc569c87/lightx2v/models/networks/wan/infer/lingbot_va/transformer_infer.py#L19-L35).

Both AdaLN APIs accept `[B,6D]`, `[B,6,D]`, `[B,1,6,D]` or `[B,N,6,D]`
projections in shift, scale, gate order for attention followed by MLP.
Providing weights computes `linear(silu(condition), weight, bias)` in the call.
Pass a precomputed projection to avoid repeating work across blocks.

```python
import torch
import torch.nn.functional as F
from flag_omni import ops

with torch.inference_mode():
    x = torch.randn(2, 64, 1024, device="cuda", dtype=torch.bfloat16)
    condition = torch.randn_like(x[:, 0])
    weight = x.new_empty(6144, 1024).normal_(std=0.02)
    shared = F.linear(F.silu(condition), weight)
    table = x.new_zeros(6, 1024)
    normalized, gate = ops.adaln_single(x, shared, table)
```

## One-dimensional FiLM

`film_conditioning_1d(x, scale, bias=None, *, cond_weight=None, cond_bias=None)`
uses contiguous `x[B,C,T]` and computes `scale*x + bias`. Pass separate
`[B,C]` or `[B,C,1]` parameters, or packed scale then bias of shape
`[B,2C]` or `[B,2,C]` with an optional trailing singleton. With a
`[2C,H]` condition weight, the second argument is a `[B,H]` embedding
and the operator applies Mish then Linear first. See the scale-predicting
path of [Diffusion Policy](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/model/diffusion/conditional_unet1d.py#L29-L64).

## Chunk-causal Mix-FFN

`causal_mix_ffn(x, up_weight, depth_weight, down_weight, temporal_weight,
*, grid, chunk_index=None, up_bias=None, depth_bias=None, down_bias=None,
frame_valid_mask=None)` implements the SiLU/SiLU configuration of
[SANA-Video ChunkGLUMBConvTemp](https://github.com/NVlabs/Sana/blob/edd85c306b0ed33615e83069bc57dfa016b801da/diffusion/model/nets/basic_modules.py#L273-L355)
on a single device. Input and output are contiguous `[B,T*H*W,C]` with
`grid=(T,H,W)`. All weights and biases match the input dtype.

| Weight | Shape | Operation |
| --- | --- | --- |
| up | [2E,C] | Pointwise projection and SiLU |
| depth | [2E,1,3,3] | Depthwise spatial convolution and gated product |
| down | [C,E] | Pointwise output projection |
| temporal | [C,C,K,1] | Odd-width temporal convolution plus residual |

The up and down projections also accept 1×1 convolution weights. The spatial
kernel rounds at the depthwise and gate activation boundaries. The time kernel
packs windows in weight order for a dense addmm, with a temporary buffer
of `B*T*H*W*C*K` elements. The optional boolean `[B,T]` mask zeros invalid
frames before temporal aggregation and on output.

**Default behavior change.** Omitting `chunk_index` or passing `None`
selects one chunk per frame, equivalent to `range(T)`. A frame can see
only itself and the previous chunk, never a future frame. Pass `()`
explicitly to retain the previous whole-clip bidirectional behavior.

Explicit chunk starts are static Python frame indices, including an implicit zero.
For `T=5, chunk_index=(0,2,4)`, frames 0 and 1 share context but cannot
read frame 2. The left halo reaches into the previous chunk only.
Different explicit boundaries can trigger JIT specialization. There is no distributed context exchange or persistent KV state.

## Validation

From the checkout, in an environment with PyTorch, FlagTree and pytest:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
python -m pytest tests/ops/ tests/runtime/test_shared_ops.py -q --require-accelerator
python -m pytest benchmark/ops/ -qs --require-accelerator --warmup 25 --iter 100
```

To run one operator independently, set `op` to any name in the table.

```bash
op=ada_rms_norm
python -m pytest "tests/ops/test_${op}.py" -q --require-accelerator
python -m pytest "benchmark/ops/test_${op}.py" -qs --require-accelerator --warmup 25 --iter 100
```

## Accuracy and timing

Each accuracy file uses the reference in `tests/ops/reference/`. The AdaLN
tests additionally compare FP32 near-constant inputs to an independent
FP64 oracle and require an exactly zero result for constant unmodulated rows.
The usual absolute and relative tolerances are both 2e-5 for FP32, 1e-3
for FP16 and 8e-3 for BF16. The Mix-FFN convolution tests allow up to
3e-5, 0.003 and 0.025 respectively. BF16 AdaLN-Zero benchmark outputs
must match the eager implementation exactly.

Every timing test checks the benchmark inputs before timing with
`triton.testing.do_bench`. The AdaLN benchmarks define separate eager
baselines using the upstream dtypes and operation order. The FP64 oracle
is only for numerical tests. Timings cover the public API and exclude
compilation and input generation.

| Operator | Timed paths |
| --- | --- |
| AdaRMSNorm | Supplied scale and shift, or linear projection including gate |
| AdaLN-Zero | SiLU and six-way projection through modulated LayerNorm and auxiliary outputs |
| AdaLN-Single | Shared projection plus table, or the same path including SiLU and linear projection |
| 1D FiLM | Packed coefficients, or a 256-wide condition through Mish and linear projection |
| Mix-FFN | Full spatial and temporal computation with explicit chunks or default frame causality |

JUnit properties include the path, measured latencies, speedup, tolerance
and maximum absolute error. Compare identical paths and shapes. These are
operator timings and do not measure model throughput.
