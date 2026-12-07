/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

meta import TorchLean.Verify.RuntimeApprox.Roundoff.Coverage
import TorchLean.Tensor.Op.Table

/-!
# What the roundoff coverage reads from an analysis

The first check classifies the analysis of a zero budget as conditional when its reference branches
on a rounded value, through `<`, `>`, `=` or `isNaN` of `x * x`, and as not conditional when it
compares an input with another input or with `-1`. The second classifies a reference that passes
data to a function of the statement, as a contract's model takes an exponent, as depending on the
rounding when the data holds `x * y` and not when it holds the input `x`. The third reads the
computed value of an absolute bound under its absolute value, no bound after another conjunct
`x ≠ 0`, no bound in a difference without an absolute value, and the finiteness of the value that
the computed value decodes before a mixed bound. The last checks that the meaning of a constant,
which the record of a route's analysis keys on, follows the meanings of the constants it uses and
the body of a definition.
-/

meta section

namespace TorchLeanTest.Verification.RoundoffMeaning

open Lean Elab Command TorchLean.Roundoff TorchLean.Roundoff.Meaning
open FloatLib.Floats.Formats.BinaryInterchange

-- A zero budget against a reference that keeps a rounded branch is not an a priori bound.
run_cmd liftTermElabM do
  let check (termSyntax : Syntax) (conditional : Bool) : TermElabM Unit := do
    let computation ← Term.elabTerm termSyntax none
    let proof ← generateProof computation false
    let entry ← describeTheorem
      { family := `Audit, operator := `selection, route := some { kind := .value },
        scalar := "configured", mode := "absolute", status := .conditional }
      2 (← Meta.inferType proof) proof #[]
    unless (entry.status == .conditional) == conditional do
      throwError "the rounded branch was classified incorrectly: {entry.reference}"
  check (← `(fun (x y : FloatLib.Floats.Binary32) =>
    FloatLib.Floats.ExecFloat.Binary.toReal (if x < y then x else y))) false
  check (← `(fun (x y : FloatLib.Floats.Binary32) =>
    FloatLib.Floats.ExecFloat.Binary.toReal (if x < -1 then x else y))) false
  check (← `(fun (x y : FloatLib.Floats.Binary32) =>
    FloatLib.Floats.ExecFloat.Binary.toReal (if x * x < y then x else y))) true
  check (← `(fun (x y : FloatLib.Floats.Binary32) =>
    FloatLib.Floats.ExecFloat.Binary.toReal (if x * x > y then x else y))) true
  check (← `(fun (x y : FloatLib.Floats.Binary32) =>
    FloatLib.Floats.ExecFloat.Binary.toReal (if x * x = y then x else y))) true
  check (← `(fun (x y : FloatLib.Floats.Binary32) =>
    FloatLib.Floats.ExecFloat.Binary.toReal
      (if FloatLib.Floats.ExecFloat.Binary.isNaN (x * x) then x else y))) true

-- Data computed from a rounded value that a reference passes to a model keeps the rounding.
run_cmd liftTermElabM do
  let check (termSyntax : Syntax) (computed : Bool) : TermElabM Unit := do
    Meta.lambdaTelescope (← Term.elabTerm termSyntax none) fun _ reference => do
      unless (← isDependentOnComputedValue reference) == computed do
        throwError "the data of {reference} was classified incorrectly"
  check (← `(fun (model : Real → Int → Real) (exponent : FloatLib.Floats.Binary32 → Int)
    (x : FloatLib.Floats.Binary32) => model 0 (exponent x))) false
  check (← `(fun (model : Real → Int → Real) (exponent : FloatLib.Floats.Binary32 → Int)
    (x y : FloatLib.Floats.Binary32) => model 0 (exponent (x * y)))) true

-- The computed value of an absolute bound is under its absolute value, a bound after another
-- conjunct is no bound, and a difference without an absolute value is no bound. The finiteness of
-- the computed value before a mixed bound is that of the value it decodes.
run_cmd liftTermElabM do
  let check (statement : Term) (finite : Option Bool) : TermElabM Unit := do
    let statement ← instantiateMVars (← Term.elabTermAndSynthesize statement none)
    Meta.forallTelescope statement fun arguments body => do
      match boundParts? body, finite with
      | none, none => pure ()
      | some parts, some finite =>
        let computed := (Roundoff.decodedValue? parts.computed).getD parts.computed
        unless computed == arguments[0]! && parts.reference == arguments[1]! &&
            parts.finite?.isSome == finite do
          throwError "the parts of {body} are read incorrectly"
      | _, _ => throwError "{body} is read incorrectly as a bound or as no bound"
  check (← `(∀ x y e : Real, abs (x - y) ≤ e)) (some false)
  check (← `(∀ x y r a : Real, x ≠ 0 ∧ FloatLib.Numerics.MixedError x y r a)) none
  check (← `(∀ x y e : Real, x - y ≤ e)) none
  check (← `(∀ (v : FloatLib.Floats.Binary32) (y r a : Real),
    FloatLib.Floats.ExecFloat.Binary.isFinite v = true ∧
      FloatLib.Numerics.MixedError (FloatLib.Floats.ExecFloat.Binary.toReal v) y r a)) (some true)

/-- A constant for the test of `meaningHash`. -/
def leaf : Nat := 1

/-- A constant that uses `leaf`. -/
def usesLeaf : Nat := leaf + 1

-- The meaning of a constant follows the meanings of the constants it uses. The constants of the
-- current file count as definitions whose meaning it follows, and those of core do not. A
-- definition whose body changes under the same name changes the meaning of a term that uses it.
#guard_msgs in
run_cmd liftTermElabM do
  let fresh : IO.Ref (Std.HashMap Name UInt64) ← IO.mkRef {}
  let seeded : IO.Ref (Std.HashMap Name UInt64) ← IO.mkRef (Std.HashMap.emptyWithCapacity.insert
    ``leaf 7)
  if (← meaningHash fresh ``usesLeaf) == (← meaningHash seeded ``usesLeaf) then
    throwError "the meaning hash of usesLeaf does not follow that of leaf"
  unless (← mixMeaningHashes fresh 0 #[mkConst ``Nat.succ]) == 0 do
    throwError "a constant of core counts as a definition"
  if (← mixMeaningHashes fresh 0 #[mkConst ``usesLeaf]) == 0 then
    throwError "a constant of the current file does not count as a definition"
  let probe := `TorchLeanTest.Verification.RoundoffMeaning.probe
  let meaning (value : Nat) : Meta.MetaM UInt64 := withoutModifyingEnv do
    addDecl (.defnDecl { name := probe, levelParams := [], type := mkConst ``Nat
                         value := mkNatLit value, hints := .abbrev, safety := .safe })
    mixMeaningHashes (← IO.mkRef {}) 0 #[mkConst probe]
  if (← meaning 1) == (← meaning 2) then
    throwError "the meaning of {probe} does not follow its body"

end TorchLeanTest.Verification.RoundoffMeaning
