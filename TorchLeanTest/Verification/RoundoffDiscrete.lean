/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

meta import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage

/-!
# A discrete reading of the bits of a value

`TorchLean.Roundoff.discreteTheorem` reads a discrete route from the real values of its inputs, and
has no reading of a route that uses an input otherwise. The bits of a native `Float32` are such a
use: `+0` and `-0` have one real value and two words. The check expects no reading of the bits
`x.toModel.toBits`, written with the projection function `Float32.toModel` or with the raw
projection of the structure, nor of the bits of a field of the result of a function field `get`
of a structure `Box`, whose type mentions no `Float32`.
-/

namespace TorchLeanTest.Verification.RoundoffDiscrete

/-- A structure holding a native value. -/
structure Sample where
  /-- The value. -/
  value : Float32

/-- A structure holding a function to a `Sample`. -/
structure Box where
  /-- The sample. -/
  get : Unit → Sample

meta section

open Lean Meta Elab Command TorchLean.Roundoff

run_cmd liftTermElabM do
  let model (x : Expr) := mkApp (mkConst ``Float32.Model.toBits) x
  let field (b : Expr) :=
    mkApp (mkConst ``Sample.value) (mkApp2 (mkConst ``Box.get) b (mkConst ``Unit.unit))
  for (type, bits) in [(mkConst ``Float32, fun x => model (mkApp (mkConst ``Float32.toModel) x)),
      (mkConst ``Float32, fun x => model (.proj ``Float32 0 x)),
      (mkConst ``Box, fun b => mkApp (mkConst ``Float32.toBits) (field b))] do
    let computation ← withLocalDeclD `x type fun x => mkLambdaFVars #[x] (bits x)
    if let .ok (type, _, _) ← discreteTheorem computation then
      throwError "the bits of a value were read from its real value: {type}"

end

end TorchLeanTest.Verification.RoundoffDiscrete
