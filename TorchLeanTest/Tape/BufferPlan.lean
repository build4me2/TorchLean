/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Session.Lifecycle
public meta import TorchLean.NN.Session.Lifecycle

/-!
# The device buffer of a configured scalar

`TensorTransfer.bufferPlan` chooses the buffer of an upload or download before any data moves, so
this check runs when the file is elaborated, without a GPU. A configured scalar refuses a request
for a native dtype: an upload that honored it would convert the scalar's packed words to that
dtype without saying so.
-/

@[expose] public section

namespace TorchLeanTest.Tape.BufferPlan

open TorchLean
open FloatLib.Floats

/-- Configured binary32, which computes in its own format. -/
abbrev Configured32 := ExecFloat.Binary (exponentBits := 8) (fractionBits := 23)

#guard (TensorTransfer.bufferPlan Configured32 (some .float64)).toOption.isNone

end TorchLeanTest.Tape.BufferPlan
