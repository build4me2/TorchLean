/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Admission
public import TorchLean.CUDA.LibTorch.Controls

/-!
# Admission of the linked LibTorch backend

The refusals that `Backend.Admission` gives the backend this process links: the GPU runtime with
its release and the torch release, as the LibTorch bridge reports them (`LibTorch.platform`,
`LibTorch.version`). A CUDA session adds them to its refusals when it opens (`Session.create`).
-/

public section

namespace TorchLean
namespace Backend
namespace Admission

/-- Whether `current` has warned that its backend has no run of its own. -/
private initialize unrecordedWarned : IO.Ref Bool ← IO.mkRef false

/-- The refusals of the linked backend (`LibTorch.platform` with `LibTorch.version`). Where the
backend has no run of its own, the first call warns on standard error that only the capsules that
runs of its runtime refuse are refused, so a selected capsule runs without a recorded pass. -/
def current : IO (Array Backend.Refusal) := do
  let platform ← LibTorch.platform
  let torch ← LibTorch.version
  if (run? platform torch).isNone then
    unless ← unrecordedWarned.swap true do
      IO.eprintln s!"torch: {platform} with torch {torch} has no checked run in \
        `Backend.Admission.runs`, so the capsules that runs of {runtime platform} refuse are \
        refused, and a selected capsule they do not refuse runs without a recorded pass; run the \
        checks of `gpu_checks list` on it and record the run"
  pure (refusals platform torch)

end Admission
end Backend
end TorchLean
