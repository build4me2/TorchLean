/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/
module

import TorchLean.Verify.RuntimeApprox.Roundoff.Rules.Native

/-!
# The statement of a `with_float_twin` law

`with_float_twin` respells the names of a law and then checks the statement of the twin as Lean
elaborated it. An abbreviation of `Float32`, or a type defined as `Float32`, at `Type` or at a
definition of it, keeps its name in the twin, so the twin of a law that names one is still about
binary32, and the command refuses it.
-/

public section

namespace TorchLeanTest.Verification.FloatTwin

open scoped TorchLean.Roundoff

/-- `Float32` under a name that the respelling keeps. -/
abbrev Carrier := Float32

/--
error: with_float_twin: the statement of the twin names `Carrier`, which unfolds to `Float32`
-/
#guard_msgs in
with_float_twin
/-- A law at `Float32` that also names `Carrier`. -/
theorem carrier_eq_float32 (x : Float32) (y : Carrier) : x = x ∧ y = y := ⟨rfl, rfl⟩

/-- `Float32` as a type defined under a name that the respelling keeps. -/
def DefinedCarrier : Type := Float32

/--
error: with_float_twin: the statement of the twin names `DefinedCarrier`, which unfolds to `Float32`
-/
#guard_msgs in
with_float_twin
/-- A law at `Float32` that also names `DefinedCarrier`. -/
theorem definedCarrier_eq_float32 (x : Float32) (y : DefinedCarrier) : x = x ∧ y = y := ⟨rfl, rfl⟩

/-- `Type` under another name, exposed so that a statement can take its values as types. -/
@[expose] def Universe := Type

/-- `Float32` as a type defined under a name that the respelling keeps, at a definition of
`Type`. -/
def WrappedCarrier : Universe := Float32

/--
error: with_float_twin: the statement of the twin names `WrappedCarrier`, which unfolds to `Float32`
-/
#guard_msgs in
with_float_twin
/-- A law at `Float32` that also names `WrappedCarrier`. -/
theorem wrappedCarrier_eq_float32 (x : Float32) (y : WrappedCarrier) : x = x ∧ y = y := ⟨rfl, rfl⟩

end TorchLeanTest.Verification.FloatTwin
