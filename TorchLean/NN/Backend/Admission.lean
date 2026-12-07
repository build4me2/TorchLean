/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Backend.Availability

/-!
# Admission of native providers

A native provider's capsule, such as an entry of `LibTorch.OpKernel.ofOp`, is refused on a backend
where a recorded run of the GPU checks refuses it, and selection does not use a refused capsule
(`Availability.admitsCapsule`, which also asks for its device and provider). A backend is the GPU
runtime the bridge is built against with its release (`LibTorch.platform`, such as `HIP 7.2`) and
the torch release (`LibTorch.version`). `runs` records the checked runs, one per backend: the
device, the date, how many of the checks of `gpu_checks list` passed (subnormals included), and
each capsule the run refuses with the check that failed and what it found.

A CUDA session on a recorded backend refuses that run's capsules (`Availability.refused`), so their
operators run on TorchLean's generated entries (`LibTorch.OpKernel.generated`) or fail to select,
with the refusal in the message. The run does not refuse its other capsules. It records the counts
of its checks and the capsules they refuse, not the capsules that passed, so a capsule added after
the run is not refused either. A session on a backend with no run refuses every capsule that a run
of the same runtime refuses and warns that its backend has no run of its own. Admission refuses no
other capsule there, and one that is selected runs without a recorded pass for this backend: neither
the warning nor the inherited refusals say that a capsule passes there. Where the runs of its
runtime refuse nothing, admission refuses no capsule. A new backend, torch release or native entry
is checked the same way: run the checks of `gpu_checks list` on it (`scripts/amd/lease.sh` on an
AMD node) and record the run here. The backend's identity comes from the LibTorch bridge, so the
refusals of the linked backend (`current`) are read in the LibTorch adapter,
`TorchLean.NN.LibTorch.Admission`, and this module imports no backend.
-/

@[expose] public section

namespace TorchLean
namespace Backend
namespace Admission

/-- A capsule a run refuses: the check of `gpu_checks` that failed and what it found. -/
structure Refused where
  /-- The refused capsule's name. -/
  capsule : String
  /-- The `gpu_checks` check that failed. -/
  check : String
  /-- What the check found. -/
  finding : String
  deriving Repr

/-- A run of the checks of `gpu_checks list` on one backend. -/
structure Run where
  /-- The GPU runtime and release, as `LibTorch.platform` reports them. -/
  platform : String
  /-- The torch release, as `LibTorch.version` reports it. -/
  torch : String
  /-- The device and its software. -/
  device : String
  /-- The day of the run. -/
  date : String
  /-- The checks run and the checks passed. -/
  checks : Nat × Nat
  /-- The capsules the failed checks refuse. -/
  refused : Array Refused := #[]
  deriving Repr

/-- The recorded runs. -/
def runs : Array Run := #[
  { platform := "CUDA 13.0", torch := "2.13.0", device := "NVIDIA A100-SXM4-80GB",
    date := "2026-11-30", checks := (38, 38) },
  -- The one failed check, `numerics`: ROCm's cross-entropy loses the combined subnormal tail of
  -- the loss. The run refuses no capsule, because refusing cross-entropy over an error that small
  -- would block too many models; ATen's kernel runs it on ROCm, and the GPU guide documents how
  -- its result can differ from TorchLean's semantics.
  { platform := "HIP 7.2", torch := "2.13.0",
    device := "AMD Instinct MI355X (gfx950), ROCm 7.2.4", date := "2026-11-29",
    checks := (37, 36) }]

/-- The runtime of a platform string, its first word: `CUDA` or `HIP`. -/
def runtime (platform : String) : String :=
  (platform.splitOn " ").headD platform

/-- The refusal of `refused` as `Availability` records it, naming the run. -/
def Run.refusal (run : Run) (refused : Refused) : Backend.Refusal :=
  { capsule := refused.capsule
    reason := s!"check `{refused.check}` of {run.platform} with torch {run.torch} failed on " ++
      s!"{run.device} ({run.date}): {refused.finding}" }

/-- The run of a backend, if one is recorded. -/
def run? (platform torch : String) : Option Run :=
  runs.find? fun run => run.platform == platform && run.torch == torch

/-- The refusals of a session on `platform` with torch `torch`: its run's, or with no run of its
own those of every run of the same runtime, so that its other capsules are not refused and run
without a recorded pass for this backend where they are selected. -/
def refusals (platform torch : String) : Array Backend.Refusal :=
  match run? platform torch with
  | some run => run.refused.map run.refusal
  | none =>
      (runs.filter fun run => runtime run.platform == runtime platform).flatMap fun run =>
        run.refused.map run.refusal

end Admission
end Backend
end TorchLean
