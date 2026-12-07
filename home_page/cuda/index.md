---
title: GPUs
layout: default
---

# GPUs

LibTorch evaluates supported `Float32`, `Float`, `Half` and `BFloat16` tensor operations on NVIDIA
and AMD GPUs. TorchLean owns the differentiation tape, chooses the local backward operations, and
manages their saved tensors. Model shapes and graph construction use the same Lean API as CPU
execution. We test it with CUDA 13.5, 13.4, 13.0, 12.9 and 12.6 on an A100, and we ran its GPU
checks with ROCm 7.2 on an [AMD Instinct MI355X](#amd-gpus).

## Build and Run

Select a CUDA-enabled LibTorch SDK of torch 2.13 or later and build:

```bash
export TORCHLEAN_LIBTORCH_HOME=/opt/libtorch
scripts/lake.sh -Kcuda=true build
```

The [CUDA installation steps]({{ '/installation/#nvidia-cuda' | relative_url }}) get one from pip
(the torch package directory is the SDK), and the
[ROCm steps]({{ '/installation/#amd-rocm' | relative_url }}) do the same on an AMD GPU.

Run a small CUDA example with a built-in dataset:

```bash
scripts/lake.sh -Kcuda=true exe torchlean quickstart_mlp --device cuda --steps 100
```

Run the maintained numerical and native-boundary suite:

```bash
TORCHLEAN_REQUIRE_CUDA=1 scripts/lake.sh -Kcuda=true test
```

Run the CUDA sanitizer suite when changing the native adapter:

```bash
scripts/checks/cuda.sh sanitize --all-tools
```

## What the GPU Backend Covers

Our adapter calls ATen for elementwise arithmetic, reductions, matrix products, convolutions,
pooling, shape operations, and FFTs. Lean composes attention from matrix products and softmax
(including attention's local VJP), and spectral layers from FFT, frequency mixing, and inverse FFT.
The tape owns their saved buffers, while LibTorch supplies the numerical primitives without
recording an autograd graph. Model examples select this path with `--device cuda`.

Each registered operator with a CUDA implementation has an entry in `LibTorch.OpKernel.ofOp`, which
the CUDA tape records through. For some pointwise operators we also generate the kernel ourselves,
from the operator's scalar rule at `Float32` and `Float`: `LibTorch.OpKernel.generated` has
`reciprocal`, `leakyReLU`, `elu`, `softplus` with its linear tail, `clamp`, `sign`, `safeInv`,
`safeDiv`, `addcmul`, `addcdiv`, `lerp`, `fma` and the cast of a Boolean condition. ELU and
softplus take their exponential and logarithm from the vendor's math library. A session takes
ATen's entry where the backend [admits it](#admission-of-atens-kernels), and otherwise the
generated one. The pointwise operators left with neither are the ones whose rule needs something
the kernel language doesn't have: a transcendental function (such as `erf`, `gelu` or `tan`), a
square root (`rsqrt`, `hypot`), a rounding to an integer (`floor`, `round`, `fmod`), or a NaN test
or sign bit (`fmax`, `fmin`, `copysign`). `TorchLeanTest.CUDA.Generated` lists them with their
reasons.

A CUDA session refuses an operator without an entry, such as `fmax`, instead of moving its tensors
to the CPU, and the message says which tables lack it and which kernels the backend refused. For
`max`, `min` and `clamp`, the entries compute the IEEE 754-2019 maximum and minimum as the CPU tape
does (these propagate a NaN and order `-0` below `+0`), and their gradients follow the CPU rules.

Attention materializes full score and probability matrices, so its memory use is quadratic in
sequence length. It does not select a fused attention implementation.

We can also run our own Lean calculations on GPU, including arithmetic in configured binary formats
such as binary128. Supported calculations record values and gradients on the same tape without
narrowing them (the [custom computations
example]({{ '/examples/custom-computations/' | relative_url }}) shows how to try this and which
operations we can record). These formats don't extend the dtype support of LibTorch's model
operators.

Our own operators run on the GPU too. `custom_op` takes an operator's formula on one scalar, and
when the body sticks to `+`, `-`, `*`, `/`, negation, `fma`, comparisons and `if`, it generates the
operator's GPU kernel with a proof that the kernel computes the formula, along with its gradient
and tangent kernels. NVRTC compiles these kernels on NVIDIA GPUs and hipRTC on AMD ones. In the
[custom operator example]({{ '/examples/custom-computations/#define-your-own-operator' | relative_url }}),
`gate`, declared as `x * y + x`, runs as a generated kernel with `--device cuda`.

## AMD GPUs

With `-Krocm=true` and a ROCm build of torch ([installation]({{ '/installation/#amd-rocm' | relative_url }})),
the same backend runs on AMD GPUs: ATen from the ROCm torch for the model operators, and our
generated kernels compiled with hipRTC. ROCm's torch presents AMD GPUs as `cuda` devices, so the
`--device cuda` flags and `.cuda` device values above work unchanged.

The kernels compile with `-ffp-contract=off`, keep subnormals, and use correctly rounded division
and square root. Before anything else runs, `scripts/amd/device_check.py` compiles a few kernels
with hipRTC and compares them with the CPU. On the MI355X (gfx950, ROCm 7.2.4) they matched bit for
bit: float32 sums, products, fused multiply-adds, division and square root with subnormals, float64
sums and division, and binary16 and bfloat16 sums, products and quotients. HIP's `__fsqrt_rn` isn't
correctly rounded there, so the kernels don't use it.

On the same GPU, 36 of the 37 GPU checks we ran passed, among them the replayed training steps,
mixed-precision steps, the tree kernels and a GPT-2-small block against its proved rounding bound.
The one that didn't is the `numerics` check: at logits whose cross-entropy is the least subnormal
number, ROCm's ATen kernel returns zero, where TorchLean's semantics keep the subnormal.
Cross-entropy is too basic a loss to refuse over a tail that small, so sessions on AMD GPUs still
use that kernel, and a cross-entropy loss there can differ from TorchLean's semantics in its
subnormal tail.
[`scripts/amd/README.md`](https://github.com/lean-dojo/TorchLean/blob/main/scripts/amd/README.md)
explains how to run the same checks on an AMD machine.

The ROCm torch wheel's `libdrm_amdgpu` prints `(null): No such file or directory` once per GPU when
an executable under the build's `bin/` can't find its table of GPU names, `amdgpu.ids`. The message
is harmless, and pointing `AMDGPU_ASIC_ID_TABLE_PATHS` at the wheel's `share/libdrm` makes it go
away.

### Admission of ATen's kernels

A recorded run of a backend's GPU checks can refuse one of ATen's kernels, and sessions on that
backend then stop using it. `Backend.Admission.runs` keeps these runs: the GPU runtime and its
release as the bridge reports them (such as `HIP 7.2` or `CUDA 13.0`), the torch release, the
device, the date, how many checks passed, and the kernels its failed checks refuse, each with the
check and what it found. An operator whose kernel is refused runs on its generated entry if it has
one, and otherwise fails to select a kernel, with the check and what it found in the message. A
backend with no run of its own takes the refusals of its runtime's runs and warns once that it has
no checked run.

Neither recorded run refuses anything. The A100 run (CUDA 13.0, torch 2.13.0) passed all 38 of its
checks, and the MI355X run records its cross-entropy failure (above) without refusing the kernel,
so sessions on NVIDIA and AMD GPUs keep ATen's entries. Of the CUDA builds we test, only CUDA 13.0
with torch 2.13.0 has a recorded run. To check a new runtime, torch release or native entry, run
the checks of `gpu_checks list` on it and record the run.

## Determinism

Floating-point addition is not associative, so a reduction's evaluation order can affect its result.
Request strict deterministic algorithms through the typed LibTorch controls:

```lean
import TorchLean.CUDA.LibTorch.Controls

def enableDeterminism : IO Unit :=
  TorchLean.LibTorch.setDeterministic true
```

`setDeterministic : Bool → IO Unit` checks the native setting and disables convolution
benchmarking. A subsequent operation fails if the SDK cannot meet the request.

You can also select the same policy at process startup:

```bash
TORCHLEAN_CUDA_DETERMINISTIC_REDUCTIONS=1 \
  scripts/lake.sh -Kcuda=true exe torchlean quickstart_mlp --device cuda --steps 100
```

Deterministic execution does not establish bitwise agreement with a particular FloatLib reference
or across different torch releases and devices, and apart from the sum of a whole tensor it fixes
no particular order of addition.

When we want a fixed order, `TorchLean.LibTorch.setReproducibleMatmul true`, or
`reproducibleMatmul := true` in `Session.Config`, computes matrix products with our own kernel
instead of ATen's (cuBLAS on NVIDIA GPUs), in binary32 and binary64. Each entry adds the sums of
32-wide blocks of the inner dimension from left to right, each block a chain of fused multiply-adds
from zero. On any GPU whose fused multiply-add and addition follow IEEE 754, a finite or infinite
entry's bits then depend only on its row and column, not on the shape of the call. On an A100 the
[order reveal]({{ '/examples/numerical-runtime/#which-order-does-a-native-sum-use' | relative_url }})
finds exactly `blocked 32`, and that order has a proved error bound. It's slower than cuBLAS.
With `reproducibleConv := true` as well, convolutions run as matrix products of their windows
through the same kernel.

The
[GPU chapter]({{ '/blueprint/Floating-Point-and-Native-Boundaries/From-A-Tensor-Operation-To-A-GPU-Kernel/' | relative_url }})
explains the numerical contracts and what the CUDA tests establish. For provider selection, VJP
ownership, and assurance policies, read
[Inside the Backend Planner]({{ '/blueprint/Runtime___-Autograd___-and-Interop/Inside-The-Backend-Planner/' | relative_url }}).
