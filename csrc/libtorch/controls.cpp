// Runtime controls: the device selected for the process and for each thread, the device of the
// running operation, the runtime settings and the count of their changes, and the device memory
// statistics.
#include "torchlean_libtorch.h"
#include "replay.h"
#include "unstable.h"

#include <lean/mimalloc.h>

#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>

namespace {

using namespace torchlean;

std::once_flag initialization;
// Where new buffers are made: on the device selected for the calling thread
// (`torchlean_libtorch_set_thread_device`, negative when the thread selected none), else on the
// process's device. Buffers keep the device they were made on.
std::atomic<int> process_device{0};
thread_local int thread_device = -1;
// The device of the buffers the export running on this thread has read so far, negative before
// its first read (`torchlean::Operation`).
thread_local int operation_device = -1;
// How many exports are running on this thread, one inside another, and the device guard of the
// innermost.
thread_local int operations = 0;
thread_local CUDAGuardHandle operation_guard = nullptr;

int selected_device() {
  const int device = thread_device;
  return device >= 0 ? device : process_device.load();
}

// Matrix products use `rgemm`, whose bits do not depend on the shape of the call.
std::atomic<bool> reproducible_matmul{false};

// Convolutions are products of `rgemm` over their windows, in a fixed order.
std::atomic<bool> reproducible_conv{false};

// Changes to the runtime settings, which a replay region compares at its start and end.
std::atomic<uint64_t> settings_changes{0};

// Held by each setting write across its change and both of its counts, so that writes run one at
// a time and the count is odd exactly while one runs.
std::mutex settings_writer;

// The bridge's own settings, after those of `unstable::setting`.
constexpr uint32_t reproducible_matmul_id = 9, reproducible_conv_id = 10;

bool setting(uint32_t id) {
  if (id == reproducible_matmul_id) return reproducible_matmul.load();
  if (id == reproducible_conv_id) return reproducible_conv.load();
  return unstable::setting(id);
}

// Initial policy from TORCHLEAN_CUDA_DETERMINISTIC_REDUCTIONS: unset, empty, or "0" means off.
bool deterministic_reductions_requested() {
  const char* value = std::getenv("TORCHLEAN_CUDA_DETERMINISTIC_REDUCTIONS");
  return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}

}  // namespace

namespace torchlean {

void initialize() {
  std::call_once(initialization, [] {
    unstable::initialize(deterministic_reductions_requested());
    // An empty tensor on the device initializes torch's CUDA state, as
    // `at::globalContext().lazyInitDevice(kCUDA)` does.
    aten<"empty.memory_format">({0}, tensor_options{}.dtype(kByte).device(device()));
  });
}

std::int32_t device_index() {
  return operation_device >= 0 ? operation_device : selected_device();
}

WithDevice::WithDevice(std::int32_t index) : previous_(thread_device) { thread_device = index; }

WithDevice::~WithDevice() { thread_device = previous_; }

Operation::Operation() : outer_device_(operation_device), outer_guard_(operation_guard) {
  check(aoti_torch_create_cuda_guard(selected_device(), &guard_));
  operation_device = -1;
  operation_guard = guard_;
  ++operations;
}

Operation::~Operation() {
  --operations;
  operation_guard = outer_guard_;
  operation_device = outer_device_;
  aoti_torch_delete_cuda_guard(guard_);
}

void on(std::int32_t index) {
  // Outside an export there is no operation whose device to keep.
  if (operations == 0) return;
  if (operation_device < 0) {
    check(aoti_torch_cuda_guard_set_index(operation_guard, index));
    operation_device = index;
  } else {
    TORCHLEAN_CHECK(operation_device == index, "LibTorch: one operation was given buffers on CUDA "
                    "devices ", operation_device, " and ", index,
                    "; copy one to the other's device first (Buffer.toDevice)");
  }
}

tensor_options options() { return tensor_options{}.dtype(kFloat).device(device()); }

uint64_t settings_generation() { return settings_changes.load(); }

// Every setting, then whether torch requires deterministic algorithms, which the ordered sums
// read and which a request that only warns sets without setting 2.
Settings settings() {
  Settings result{};
  for (uint32_t id = 0; id + 1 < result.size(); ++id) result[id] = setting(id) ? 1 : 0;
  result.back() = unstable::deterministic() ? 1 : 0;
  return result;
}

}  // namespace torchlean

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_runtime_status() {
  return lean_io_result_mk_ok(lean_box_uint32(device_count() > 0 ? 1u : 2u));
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_allocator_device_free_bytes() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] { return lean_box_uint64(memory_info(false)); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_cuda_allocator_device_total_bytes() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] { return lean_box_uint64(memory_info(true)); });
}

#define TORCHLEAN_ALLOCATOR_STAT(NAME, FIELD)                                         \
  extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_##NAME() {                 \
    TORCHLEAN_REPLAY_NEUTRAL;                                                       \
    return io([] {                                                                  \
      return lean_box_uint64(unstable::allocator_stats(torchlean::device_index()).FIELD); \
    });                                                                             \
  }
TORCHLEAN_ALLOCATOR_STAT(allocated_bytes, allocated)
TORCHLEAN_ALLOCATOR_STAT(reserved_bytes, reserved)
TORCHLEAN_ALLOCATOR_STAT(peak_allocated_bytes, peak_allocated)
TORCHLEAN_ALLOCATOR_STAT(peak_reserved_bytes, peak_reserved)
#undef TORCHLEAN_ALLOCATOR_STAT

extern "C" LEAN_EXPORT lean_obj_res torchlean_runtime_collect_allocator() {
  mi_collect(false);
  return lean_io_result_mk_ok(lean_box(0));
}

// The release of the loaded torch runtime, which may be later than the release the bridge is
// built against.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_version() {
  const uint64_t version = aoti_torch_abi_version();
  const std::string release = std::to_string(version >> 56) + "." +
                              std::to_string((version >> 48) & 0xff) + "." +
                              std::to_string((version >> 40) & 0xff);
  return lean_io_result_mk_ok(lean_mk_string(release.c_str()));
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_device_count() {
  return lean_io_result_mk_ok(lean_box_uint32(static_cast<uint32_t>(device_count())));
}

// The compute capability of CUDA device `device`, `10 * major + minor` (80 on an A100), or 0
// when CUDA is unavailable or there is no such device. A failed property read also gives 0.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_compute_capability(uint32_t device) {
  uint32_t capability = 0;
  try {
    if (device < static_cast<uint32_t>(device_count())) {
      capability = compute_capability(static_cast<int32_t>(device));
    }
  } catch (...) {
    capability = 0;
  }
  return lean_io_result_mk_ok(lean_box_uint32(capability));
}

// The device the calling thread makes new buffers on.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_get_device() {
  return lean_io_result_mk_ok(lean_box_uint32(static_cast<uint32_t>(selected_device())));
}

// Select the process's device. Buffers keep their device, so buffers may be alive. A replay region
// notes with each call the device selected when it is made, so a selection is neutral to it.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_set_device(uint32_t index) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([&] {
    TORCHLEAN_CHECK(index < static_cast<uint32_t>(device_count()),
                    "LibTorch: selected CUDA device does not exist");
    process_device.store(static_cast<int>(index));
    return lean_box(0);
  });
}

// Select `index` for the calling thread, or with `index + 1 == 0` withdraw the thread's selection,
// and return the selection it replaces in the same encoding (the device plus one, zero for none);
// neutral to a replay region, as `torchlean_libtorch_set_device` is.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_set_thread_device(uint32_t selection) {
  const int next = static_cast<int>(selection) - 1;
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([&] {
    TORCHLEAN_CHECK(next < device_count(), "LibTorch: selected CUDA device does not exist");
    const uint32_t previous = static_cast<uint32_t>(thread_device + 1);
    thread_device = next;
    return lean_box_uint32(previous);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_get_setting(uint32_t id) {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([&] { return lean_box_uint32(setting(id) ? 1 : 0); });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_set_setting(
    uint32_t id, uint32_t enabled) {
  return io([&] {
    TORCHLEAN_CHECK(enabled <= 1, "LibTorch: runtime boolean must be zero or one");
    const bool value = enabled != 0;
    // Counted before and after the change, so that the count is odd while it runs and a
    // replay region open across it sees a different count at its end. The lock, released after
    // the second count, keeps another write from entering between them: two writes at once would
    // leave the count even while both run, and the second could read a setting the first changes.
    const std::lock_guard<std::mutex> writer(settings_writer);
    settings_changes.fetch_add(1);
    struct Count {
      ~Count() { settings_changes.fetch_add(1); }
    } count;
    if (id == reproducible_matmul_id) reproducible_matmul.store(value);
    else if (id == reproducible_conv_id) reproducible_conv.store(value);
    else unstable::set_setting(id, value);
    return lean_box(0);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_get_memory_fraction() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] {
    return lean_box_float(unstable::memory_fraction(torchlean::device_index()));
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_set_memory_fraction(double fraction) {
  return io([&] {
    TORCHLEAN_CHECK(std::isfinite(fraction) && fraction > 0.0 && fraction <= 1.0,
                    "LibTorch: memory fraction must be finite and in (0, 1]");
    unstable::set_memory_fraction(fraction, torchlean::device_index());
    return lean_box(0);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_synchronize() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] {
    synchronize();
    return lean_box(0);
  });
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_empty_cache() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] {
    unstable::empty_cache();
    return lean_box(0);
  });
}

// Restart the peak counters of the CUDA allocator on every device from what is allocated and
// reserved there now.
extern "C" LEAN_EXPORT lean_obj_res torchlean_libtorch_reset_peak_memory() {
  TORCHLEAN_REPLAY_NEUTRAL;
  return io([] {
    const int count = device_count();
    for (int index = 0; index < count; ++index) unstable::reset_peak_stats(index);
    return lean_box(0);
  });
}
