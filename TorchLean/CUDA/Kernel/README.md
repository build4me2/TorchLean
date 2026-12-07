# `TorchLean/CUDA/Kernel`

The compiler behind custom tensor computations. `Program.of` recognizes a supported Lean scalar
function while Lean elaborates it, keeps the function with a typed expression and a proof that the
two agree, and lowers the expression to CUDA source, which NVRTC (on NVIDIA) or hipRTC (on AMD)
compiles at run time.

## An example

A program's gradient is another program, so a custom operation gets its derivative without a
hand-written backward pass:

```lean
import TorchLean.CUDA.Kernel.Elab
import TorchLean.CUDA.Kernel.Gradient
import TorchLean.NN.Kernel.Tensor

open TorchLean Kernel

def quotient : Kernel.Program Float32 :=
  Program.of (fun (read : Kernel.Reader Float32) (i : UInt64) => (do
    let a ← read 0 i
    let b ← read 1 i
    pure (a * b / (a * a + 1)) : Except Kernel.Error Float32))

-- The gradient in input 0 of 16 outputs, with the cotangent as input 2.
def gradientInA (a b cot : Tensor Float32 [16]) : IO (Tensor Float32 [16]) :=
  (quotient.gradient 2 0 16).run (.cons a (.cons b (.cons cot .nil))) [16]
```

At `a = -2`, `b = 2` and a cotangent of one, the entry of `gradientInA` is `-0.24000001`, and the
real gradient is `b (1 - a²) / (a² + 1)² = -0.24`. Read as reals, the gradient kernels of a
program compute the adjoint of the derivative of its map at every length, at every point near
which its outputs evaluate and where its expression is `Regular`, with no zero divisor and no tie
in a comparison (`Expr.map_gradient_eq_adjoint_withInputs` in `Map.lean`). The divisor `a² + 1` of
`quotient` is never zero, and the adjoint for `(a, b) ↦ a b / (a² + 1)` is `b (1 - a²) / (a² + 1)²`
in input 0 and `a / (a² + 1)` in input 1 times the cotangent
(`adjoint_fderiv_mul_div_mul_self_add_one_apply`). `run` takes `(device := .cuda)` to run the same
program on the GPU.

## Building and using it

`scripts/lake.sh build TorchLean.CUDA` builds the compiler, and `scripts/lake.sh -Kcuda=true build`
or `-Krocm=true` links the runtime compilation. The modules:

- `Elab.lean`: `Program.of`.
- `Program.lean` and `Expr.lean`: a program, its typed expression and the proof that they agree.
- `Target.lean`, `Emit.lean` and `Emit/`: the lowering to CUDA source and its proofs.
  `Thread.lean` and `Block.lean` describe kernels that compute several outputs per thread or
  share values across a block.
- `Launch.lean`: a generated kernel in a scalar format, run from host bytes or on resident buffers.
- `Scalar.lean`: the scalar encodings, and `Raw.lean`: scalars held as their words, NaN payloads
  included.
- `Tangent.lean`, `Gradient.lean` and `Map.lean`: the derivative programs and their proofs.
- `Table.lean`: unary functions computed inside a kernel by checked table searches.
- `Matmul.lean` and `Matmul/`: the reproducible matrix product as a kernel.

`f.run`, `f.zipWith` and `Program.run` are in [`TorchLean/NN/Kernel`](../../NN/Kernel/README.md),
and recursion over trees is in [`TorchLean/CUDA/Tree`](../Tree/README.md).

## Documentation

[docs/KERNEL.md](../../../docs/KERNEL.md) describes the precision and the source the compiler
accepts, the derivatives, the tables, and what is proved about the generated kernels. The site's
[custom computations example][site] walks through writing one.

[site]: https://lean-dojo.github.io/TorchLean/examples/custom-computations/
