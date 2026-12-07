#pragma once

#include "torchlean_libtorch.h"

#include <array>
#include <cstdint>
#include <memory>

// Replays: a region of native calls recorded once, captured as CUDA graphs, one per segment of the
// region, each launched as soon as its calls are replayed.
//
// The first time a region runs between `Replay.begin` and `Replay.finish`
// (`TorchLean.CUDA.LibTorch.Replay`), every replayable export runs as usual and the
// replay logs it: the export, its scalar arguments bit for bit, its other object arguments, which
// earlier result or outside buffer each buffer argument is, and the structure of its result. At
// the end the replay runs the log once more under CUDA stream capture, reading every outside
// buffer from a copy it owns, into segments, each its own graph: a segment
// ends after a sixteenth of the log or 64 calls, whichever is more, and where the device the calls
// run on changes, as each device's segments are captured on a lane of its own (`Lane`); that run
// computes nothing.
// Later regions on the same replay run the same Lean code: each replayable export compares its
// call with the log's next one and, when they agree, returns handles on the replay's tensors and
// launches nothing; once a segment's calls are replayed, the outside buffers given so far are
// copied in and its graph launches, so the device runs one segment while the host replays the
// next, and `Replay.finish` launches the last. An island, a call that reads device data on the
// host or copies a buffer between devices, also ends a segment: a later region launches the
// segment before it, runs the island as usual, copies its buffers into the replay's tensors for
// them, and goes on with the next segment. Each graph runs on the current stream of its device,
// where torch's copy between devices orders itself with the work of both. When a call disagrees
// (also by the device selected when it is made), or anything else reaches the region (an export
// that is not replayable, a host read, a setting), the replay first computes the current
// segment's calls so far eagerly from the log, with this region's inputs and the earlier
// segments' results, gives the handles it gave out those values, and the region goes on eagerly.
// Lean never reads a value the graphs have not computed.
//
// The conditions an export must meet to be marked replayable, the macros that mark it and the
// functions they call are in torchlean_libtorch.h, which the library exports, so that another
// library's native exports are marked as the bridge's own are.
//
// Outside buffers must be plain: one contiguous run at the start of a storage of exactly its size,
// with no lazy negation or conjugation, and two outside buffers of a region never share a storage.
// The graph's inputs then have the properties of the eager calls' inputs, so it launches the same
// kernels with the same arguments.
namespace torchlean __attribute__((visibility("hidden"))) {

// The runtime settings a region's kernels depend on, by their ids
// (`torchlean_libtorch_get_setting`).
using Settings = std::array<uint32_t, 12>;
Settings settings();
// Changes to the settings so far.
uint64_t settings_generation();
// Whether `object` is a buffer handle.
bool is_buffer(b_lean_obj_arg object);
// Drop a handle's storage ownership, as a release does, without telling its region.
void drop(torchlean_cuda_buffer* buffer);
// Drop a handle's storage but keep its size, so that reading it fails as reading a released
// buffer does, rather than showing an empty one.
void poison(torchlean_cuda_buffer* buffer);
// A new handle on `value`, encoded with `format` and `width` when `format` is set.
lean_obj_res box_as(Tensor value, lean_object* format, size_t width);
// The values of the `FloatArray` `object` in `dtype`, written into the pinned host tensor `into`
// that an upload copies to the device.
void stage(b_lean_obj_arg object, ScalarType dtype, Tensor& into);

// While it lives, CUDA device `index` is selected for the calling thread, as `LibTorch.withDevice`
// selects it, and then the thread's selection before it is back (`controls.cpp`): a replay runs a
// logged call again with the device selected that the call was made with.
class WithDevice {
 public:
  explicit WithDevice(std::int32_t index);
  ~WithDevice();
  WithDevice(const WithDevice&) = delete;
  WithDevice& operator=(const WithDevice&) = delete;

 private:
  int previous_;
};

}  // namespace torchlean

namespace torchlean __attribute__((visibility("hidden"))) {
namespace replay {

// The pinned host tensor an upload of `count` values in `dtype` from `object` copies from, when the
// region is capturing; while it records, the upload is noted on the call and nothing is returned.
Tensor* staging(b_lean_obj_arg object, ScalarType dtype, size_t count);

// The pinned host tensor of `count` values in `dtype` that a call stages itself and copies to the
// device, such as an index vector computed from its arguments' shapes, when the region is
// capturing: the recording's own, kept with the graphs. While it records, the vector is noted on
// the call; otherwise nothing is returned and the call allocates its own.
Tensor* pinned(ScalarType dtype, size_t count);

// `buffer` is being released or finalized while it belongs to a region.
void forget(torchlean_cuda_buffer* buffer);

// Keep `resource`, such as the module of a launched kernel, for as long as the graph the region on
// this thread is capturing; outside a capture, nothing.
void retain(std::shared_ptr<void> resource);

}  // namespace replay
}  // namespace torchlean
