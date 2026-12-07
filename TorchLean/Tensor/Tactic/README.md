# `TorchLean/Tensor/Tactic`

TorchLean's tensor proof tactics. `verify` proves a property from a checker's result and the
checker's soundness theorem, `einops` proves tensor identities, `tensor_shape` proves the
output-shape equation of a general tensor operator, `except_cases` splits a successful `Except`
computation, and `reduce_order` proves the coverage and the depth bound of a reduction order.
The `autograd`, `op_deriv` and `converges` tactics are in
[`TorchLean/NN/Tactic`](../../NN/Tactic/README.md).

## An example

```lean
import TorchLean.Tensor.Tactic.Verify.Lowering

open TorchLean TorchLean.Einops

example {R : Type} [Storage R] [Add R] [Mul R] [OfNat R 0] [OfNat R 1]
    (checked : Einops.Einsum) (inputs : checked.InputTensors R) :
    Lowering.einsum checked inputs = Semantics.denoteEinsum checked inputs := by
  verify
```

`verify` applies the theorems registered for checked einsum plans, so the executable plan and the
independent tensor denotation agree on every input.

## Building and using it

`scripts/lake.sh build TorchLean.Tensor` builds the tactics. A proof imports the module of its
tactic:

- `Verify.lean`: `verify`, `verify?`, which shows the rules and checks used, and the `@[verify]`
  attribute that registers a checker's soundness theorem. `Verify/Lowering.lean` registers the
  theorems for checked einsum plans.
- `Einops.lean` and `Einops/`: `einops`. `Einops/Report.lean` adds `einops?`, which explains a
  tensor transformation without closing the goal.
- `TensorShape.lean`: `tensor_shape` and the `@[tensor_shape_simps]` attribute.
- `Except.lean`: `except_cases`.
- `ReduceOrder.lean`: `reduce_order`, which proves `order.Covers n` and `(order.tree n).depth ≤ k`
  for a composition of `ReduceOrder`s, and the command `#reduce_order order n`, which shows the
  tree, its depth, its coverage and the error factor `(1 + u)^d - 1` at four binary formats.
- `Init.lean`: the Aesop rule set `Verify` that `verify` uses and `instantiateOuterLets`, the
  expression helper of the einops tactics.

The tactics run no external solver, and `verify` fails unless a registered theorem and checked
evidence close every goal.

## Documentation

The [tactics section of docs/TENSOR.md](../../../docs/TENSOR.md#tactics) describes each tactic with
examples, among them a CROWN query proved safe by `verify`.
