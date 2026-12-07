# `TorchLean/Tensor`

TorchLean's tensor layer: one shape-indexed `Tensor` type that proofs and CPU execution share, the
reference definitions of the operators and layers written on it, and the theorems about them. It
depends on FloatLib and Mathlib and imports no other TorchLean layer.

## An example

```lean
import TorchLean.Tensor.LinearAlgebra
import TorchLean.Tensor.Literal
open TorchLean

def left : Tensor Nat [2, 2] := [[1, 2], [3, 4]]
def right : Tensor Nat [2, 2] := [[10, 20], [30, 40]]

#eval left + right
-- [[11, 22], [33, 44]]
```

The shape is part of the type, and Lean rejects a ragged literal or a literal of another shape
while it elaborates the definition.

## Building and using it

`scripts/lake.sh build TorchLean.Tensor` builds the layer. Tensor-only code imports the modules it
uses and opens `TorchLean`. `TorchLean.Tensor.LinearAlgebra` brings construction, conversion,
arithmetic, reductions and factorizations, `TorchLean.Tensor.Literal` the bracket literals, and
`TorchLean.Tensor.Einops.Elab.Transform`, `TorchLean.Tensor.Einops.Elab.Einsum` and
`TorchLean.Tensor.Einops.Elab.Pack` the shape-pattern operations, which `open scoped
TorchLean.Einops` turns on. Spec code imports the modules it builds on, such as
`TorchLean.Tensor.Layers.Linear`, and model code the modules of [`TorchLean/NN`](../NN/README.md).

- `Rep.lean`, `Storage.lean` and `Datatype.lean`: the tensor type, its buffers and its coordinates.
- `Op/`: the operator table, with each operator's rule, wire codec and certificates.
- `Layers/`: forward and backward specs of common layers.
- `Reduce/`: reductions and the orders a reduction adds in.
- `Context.lean`, `ConfiguredBinary.lean` and `HalfPrecision.lean`: the scalar backends.
- `Einops/` and [`Tactic/`](Tactic/README.md): the shape-pattern operations and the tensor tactics.

## Documentation

[docs/TENSOR.md](../../docs/TENSOR.md) describes the tensor type, construction and conversion,
indexing, the shape-pattern operations, reductions and their orders, linear algebra, the scalar
backends, the operator table, the layers, and every directory and file. The guide's pages
[Tensors That Remember Their Shapes][shapes] and [The Operator Table][table] walk through them.

[shapes]: https://lean-dojo.github.io/TorchLean/blueprint/Building-Models/Tensors-That-Remember-Their-Shapes/
[table]: https://lean-dojo.github.io/TorchLean/blueprint/Semantics-and-Graphs/The-Operator-Table/
