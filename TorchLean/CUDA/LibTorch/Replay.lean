/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

/-!
# Replaying native calls as CUDA graphs

A `Replay` runs the native calls of a region, such as the samples of a training step and their
sum, as CUDA graphs (`csrc/libtorch/replay.h`). The first region between `Replay.begin` and
`Replay.finish` runs as usual while the replay logs its calls: the export, its scalar arguments bit
for bit, which earlier result or outside buffer each buffer argument is, and the structure of the
rest. The replay then captures the log into segments of a sixteenth of the log or 64 calls,
whichever is more, one graph per segment, reading every outside buffer, such as a parameter, from a
copy of its own, and every uploaded host array from a pinned buffer of its own. Each call runs on
one device, that of its buffers or, when it has none, the device selected when it is made, which
the replay logs; a segment also ends where that device changes, and its graph runs on the device's
current stream.

Later regions run the same Lean code. A call that agrees with the log returns handles whose values
the graphs compute, and launches nothing; each segment's graph launches as soon as its calls are
replayed, after the outside buffers given so far are copied in, and `Replay.finish` launches the
last. A call that reads device data on the host, such as a download, or that copies a buffer
between devices (`Buffer.toDevice`) is an island: a segment also ends there, and a later region
launches the segment before the island, runs the island as usual, and goes on with the next
segment. A call that disagrees (also by the device selected when it is made), or anything else that
reaches the region (an export the replay does not know, a host read the replay does not know, a
setting), makes the replay compute the current segment's calls so far eagerly from the log, with
this region's inputs and the earlier segments' results, give the handles it gave out those values,
and the region goes on as usual. A replay that fails twice in a row stops. A replay keeps its
graphs, its copies of the outside buffers and the device memory of its values until the last
reference to it is dropped, and `Replay.Stats.deviceBytes` says how much.

A guard, such as whether a product lost range, is read on the host when the region records; a
replay returns the recorded answer, checks on the device that the flag still has it, and reads at
the end, once, whether every check held. When one did not, `Replay.finish` says so, and the caller
runs the region again as usual, so every host effect of the region's Lean code happens again; a
region must hold only effects that may repeat. A setting changed while a region runs, on any
thread, makes the region go on as usual too. With the environment variable `TORCHLEAN_REPLAY=0`,
read once when the native library starts, no region opens at all, so every region's calls run one
by one; with `TORCHLEAN_REPLAY_LOG` set, each region's outcome is printed on standard error.

The values are those of the calls themselves when each captured kernel computes, on inputs with
the same bits, dtypes, sizes and storage, what it computes when launched alone. The CUDA tests
compare the two on this build; nothing here is proved, and the replay is part of the trusted
native boundary.
-/

@[expose] public section

namespace TorchLean
namespace LibTorch

/-- Opaque handle to a native replay (`csrc/libtorch/replay.cpp`, `replay_capture.cpp`,
`replay_launch.cpp`). -/
opaque ReplayPointed : NonemptyType.{0}

/-- A replay of a region of native calls. -/
def Replay : Type := ReplayPointed.val

instance : Nonempty Replay := ReplayPointed.property

/-- A replay that has recorded nothing. -/
@[never_extract, extern "torchlean_replay_new"]
opaque Replay.new : IO Replay

/-- Open a region on the calling thread: the first records, a later one replays, and none opens
when the replay has stopped or cannot run this time (another device or setting, or a buffer of the
last replay still held), so the calls run as usual. A region open on the thread is an error. -/
@[never_extract, extern "torchlean_replay_begin"]
opaque Replay.begin (replay : @& Replay) : IO Unit

/-- Close the region: capture what it recorded, or launch the graphs of what it replayed. The
result says whether the region's results stand: `false` when a guard came out otherwise than
recorded, so that the Lean code went a way the calls would not have, and the region is to be run
again as usual. -/
@[never_extract, extern "torchlean_replay_finish"]
opaque Replay.finish (replay : @& Replay) : IO Bool

/-- Close the region of a step that failed: the values given out are computed, and the replay
records again next time. The result says whether the failure stands, as for `Replay.finish`. -/
@[never_extract, extern "torchlean_replay_cancel"]
opaque Replay.cancel (replay : @& Replay) : IO Bool

/-- Check the first replay of every capture from now on, or stop checking. Once the graphs of that
region have run, the log's calls run again one by one on the same inputs, and every value the graphs
kept must have their bytes (values whose memory the graphs reuse are not compared); a mismatch gives
the region's handles the values just computed, stops the replay, and makes `Replay.finish` say that
the region's results do not stand. A check that cannot run drops the region's handles and makes
`Replay.finish` throw. The environment variable `TORCHLEAN_REPLAY_CHECK=1` turns checking on from
the start. -/
@[never_extract, extern "torchlean_replay_set_check"]
opaque Replay.setCheck (on : Bool) : IO Unit

@[never_extract, extern "torchlean_replay_stats"]
private opaque statsRaw (replay : @& Replay) : IO (Array Nat × String)

@[never_extract, extern "torchlean_replay_launches"]
private opaque launchesRaw : IO UInt64

/-- The graph launches of every replay in the process so far. -/
@[no_expose] def Replay.launches : IO Nat :=
  return (← launchesRaw).toNat

@[never_extract, extern "torchlean_replay_misses"]
private opaque missesRaw : IO UInt64

/-- The replayed regions of every replay in the process so far whose guards did not come out as
recorded. -/
@[no_expose] def Replay.misses : IO Nat :=
  return (← missesRaw).toNat

/-- What a replay has done. -/
structure Replay.Stats where
  /-- Whether it holds a graph. -/
  ready : Bool
  /-- Whether it stopped. -/
  stopped : Bool
  /-- Regions that recorded. -/
  records : Nat
  /-- Recorded regions it captured. -/
  captures : Nat
  /-- Regions that launched its graph. -/
  replays : Nat
  /-- Replayed regions that went on eagerly. -/
  divergences : Nat
  /-- The calls of its log. -/
  calls : Nat
  /-- The buffers those calls make. -/
  values : Nat
  /-- The outside buffers they read. -/
  outside : Nat
  /-- The host arrays they upload. -/
  uploads : Nat
  /-- Replayed regions whose guards did not come out as recorded. -/
  misses : Nat
  /-- First replays of a capture checked against the calls run one by one (`Replay.setCheck`). -/
  checked : Nat
  /-- The device memory it holds, in bytes, 0 while it holds no graph: the segments the CUDA caching
  allocator keeps for the memory pool of its graphs and those of its streams, one for each device
  its graphs run on, that hold the results of its islands or the workspaces cuBLAS keeps for the
  streams (not those of an earlier capture's pool whose values are still held), and its copies of
  the outside buffers and its guards' flags. The segments are read from the allocator's snapshot,
  only on the release of torch the library was built against; on another the storages of the values
  its graphs keep and of its islands' results count in their place, which the segments can exceed,
  and the workspaces are not counted. The driver's memory for its graphs is not counted. -/
  deviceBytes : Nat
  /-- The pinned host memory it holds, in bytes, counted as `deviceBytes` is: the staging of its
  uploads and of the host vectors its calls stage. -/
  hostBytes : Nat
  /-- Why it last did not replay, or empty. -/
  reason : String
  deriving Repr

/-- The replay's counts. -/
@[no_expose] def Replay.stats (replay : Replay) : IO Replay.Stats := do
  let (counts, reason) ← statsRaw replay
  let count (i : Nat) := counts.getD i 0
  pure { ready := count 0 == 1, stopped := count 0 == 2, records := count 1, captures := count 2
         replays := count 3, divergences := count 4, calls := count 5, values := count 6
         outside := count 7, uploads := count 8, misses := count 9, checked := count 10
         deviceBytes := count 11, hostBytes := count 12, reason }

end LibTorch
end TorchLean
