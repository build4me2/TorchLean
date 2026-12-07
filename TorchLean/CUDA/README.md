# `TorchLean/CUDA`

This layer is TorchLean's GPU boundary: the `@[extern]` declarations of the LibTorch bridge, the
compiler that turns supported Lean scalar functions into CUDA source, and the folds that run
recursive functions over trees level by level. It depends on the tensor layer, FloatLib and
Mathlib. The C++ side of the bridge is in [`csrc/libtorch`](../../csrc/libtorch/README.md).

## An example

```lean
import TorchLean.CUDA.Kernel.Elab
import TorchLean.CUDA.Kernel.Launch
open TorchLean Kernel

def square : Kernel.Program Float32 := Program.of (fun (x : Float32) => x * x)

-- The CUDA source that the runtime compiler compiles for `square`. Printing it needs no GPU.
#eval do
  let launch ← IO.ofExcept (Launch.ofScalar square.scalar 1 square.expression)
  IO.println launch.source
```

## Building and using it

`scripts/lake.sh -Kcuda=true build` links the LibTorch CUDA backend, and
`scripts/lake.sh -Krocm=true -Klibtorch_home=<ROCm torch package> build` the same backend for AMD
GPUs against a ROCm build of torch; `scripts/libtorch_build.py` builds both. Without either option
the build links the stub compiled from `csrc/libtorch/unavailable.c`, which reports the backend as
not linked and rejects GPU computation. Status and memory queries work in both builds. A file
imports the module it uses, such as `TorchLean.CUDA.Kernel.Elab` for `Program.of` and
`TorchLean.CUDA.Tree.Elab` for `Fold.of`.

- [`Kernel/`](Kernel/README.md): the certified custom-computation compiler and its runtime
  compilation (NVRTC on NVIDIA, hipRTC on AMD).
- [`LibTorch/`](LibTorch/README.md): CUDA buffers, runtime controls and the LibTorch kernel FFI.
- [`Tree/`](Tree/README.md): recursive functions over inductive types as folds, hylomorphisms and
  unfolds over leveled arenas, on the GPU or the host.

## Documentation

[docs/KERNEL.md](../../docs/KERNEL.md) describes the compiler and its proofs, and
[docs/TRUST_BOUNDARIES.md](../../docs/TRUST_BOUNDARIES.md) lists what the native code is trusted
for. The site's [custom computations example][site] runs Lean functions on the GPU.

[site]: https://lean-dojo.github.io/TorchLean/examples/custom-computations/
