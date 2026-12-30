#include "dxmt_residency.hpp"
#include "log/log.hpp"
#include "util_env.hpp"
#include <array>
#include <cstdio>
#include <thread>

namespace dxmt {

namespace {
constexpr size_t kMaxResidencyManagers = 64;
struct RegistrySlot {
  std::atomic<ResidencySetManager *> ptr{nullptr};
  std::atomic<uint32_t> active_calls{0};
};
std::mutex g_registry_mutex;
std::array<RegistrySlot, kMaxResidencyManagers> g_registry = {};
std::atomic<uint64_t> g_next_epoch{1};

inline uint64_t makeToken(uint16_t slot_id, uint64_t epoch) {
  return (static_cast<uint64_t>(slot_id) << 48) | (epoch & 0x0000FFFFFFFFFFFFull);
}

inline uint16_t tokenSlot(uint64_t token) {
  return static_cast<uint16_t>(token >> 48);
}

bool isTraceEnabled() {
  static const bool enabled = []() {
    auto v = env::getEnvVar("DXMT_PRESENT_TRACE");
    return !v.empty() && v != "0";
  }();
  return enabled;
}
} // namespace

ResidencySetManager::~ResidencySetManager() {
  shutdown();
}

bool
ResidencySetManager::init(WMT::Device device, WMT::CommandQueue queue, uint32_t initial_capacity) {
  auto env_opt = env::getEnvVar("DXMT_RESIDENCY_SET");
  if (!env_opt.empty() && env_opt == "0") {
    WARN("ResidencySet disabled via DXMT_RESIDENCY_SET=0");
    return false;
  }

  obj_handle_t set_handle = MTLResidencySet_create(device, queue, initial_capacity);
  if (!set_handle) {
    WARN("ResidencySet unavailable (requires macOS 15+); falling back to per-encoder useResource");
    return false;
  }

  std::lock_guard<std::mutex> reg_lock(g_registry_mutex);
  uint16_t chosen = 0;
  for (uint16_t i = 1; i < kMaxResidencyManagers; i++) {
    if (!g_registry[i].ptr.load(std::memory_order_relaxed)) {
      chosen = i;
      break;
    }
  }
  if (!chosen) {
    MTLResidencySet_destroy(set_handle, queue);
    return false;
  }

  uint64_t epoch = g_next_epoch.fetch_add(1, std::memory_order_relaxed);
  handle_ = set_handle;
  queue_handle_ = queue.handle;
  slot_id_ = chosen;
  token_ = makeToken(chosen, epoch);
  trace_enabled_ = isTraceEnabled();
  alive_.store(true, std::memory_order_release);
  g_registry[chosen].ptr.store(this, std::memory_order_release);
  if (trace_enabled_) {
    fprintf(stderr, "[dxmt-residency] initialized slot=%u initialCapacity=%u\n", (unsigned)chosen, initial_capacity);
    fflush(stderr);
  }
  return true;
}

void
ResidencySetManager::shutdown() {
  if (!alive_.exchange(false, std::memory_order_acq_rel))
    return;

  if (slot_id_) {
    auto &slot = g_registry[slot_id_];
    {
      std::lock_guard<std::mutex> reg_lock(g_registry_mutex);
      ResidencySetManager *expected = this;
      slot.ptr.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
    }
    while (slot.active_calls.load(std::memory_order_acquire) != 0)
      std::this_thread::yield();
  }

  std::lock_guard<std::mutex> lock(mutex_);
  pending_add_.clear();
  pending_remove_.clear();
  has_pending_.store(false, std::memory_order_release);
  if (handle_) {
    MTLResidencySet_destroy(handle_, queue_handle_);
    handle_ = NULL_OBJECT_HANDLE;
    queue_handle_ = NULL_OBJECT_HANDLE;
  }
  token_ = 0;
  slot_id_ = 0;
}

void
ResidencySetManager::addStaticResource(WMT::Resource resource) {
  if (!enabled() || resource.handle == NULL_OBJECT_HANDLE)
    return;
  std::lock_guard<std::mutex> lock(mutex_);
  if (!alive_.load(std::memory_order_relaxed))
    return;
  pending_add_.emplace_back(resource);
  has_pending_.store(true, std::memory_order_release);
  total_adds_.fetch_add(1, std::memory_order_relaxed);
}

bool
ResidencySetManager::ensureResident(Allocation *allocation, WMT::Resource resource) {
  if (!enabled() || resource.handle == NULL_OBJECT_HANDLE)
    return false;
  if (allocation->resident_token() == token_) {
    if (trace_enabled_)
      bypassed_use_resource_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (!alive_.load(std::memory_order_relaxed))
    return false;
  if (allocation->resident_token() != token_) {
    allocation->set_resident_token(token_);
    pending_add_.emplace_back(resource);
    has_pending_.store(true, std::memory_order_release);
    if (trace_enabled_)
      total_adds_.fetch_add(1, std::memory_order_relaxed);
  }
  if (trace_enabled_)
    bypassed_use_resource_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool
ResidencySetManager::ensureResourceResident(std::atomic<uint64_t> &token_slot, WMT::Resource resource) {
  if (!enabled() || resource.handle == NULL_OBJECT_HANDLE)
    return false;
  if (token_slot.load(std::memory_order_acquire) == token_)
    return true;
  std::lock_guard<std::mutex> lock(mutex_);
  if (!alive_.load(std::memory_order_relaxed))
    return false;
  if (token_slot.load(std::memory_order_relaxed) != token_) {
    token_slot.store(token_, std::memory_order_release);
    pending_add_.emplace_back(resource);
    has_pending_.store(true, std::memory_order_release);
    if (trace_enabled_)
      total_adds_.fetch_add(1, std::memory_order_relaxed);
  }
  return true;
}

void
ResidencySetManager::enqueueRemove(WMT::Resource resource) {
  if (resource.handle == NULL_OBJECT_HANDLE)
    return;
  std::lock_guard<std::mutex> lock(mutex_);
  if (!alive_.load(std::memory_order_relaxed))
    return;
  pending_remove_.emplace_back(resource);
  has_pending_.store(true, std::memory_order_release);
  if (trace_enabled_)
    total_removes_.fetch_add(1, std::memory_order_relaxed);
}

void
ResidencySetManager::scheduleRemove(uint64_t token, WMT::Resource resource) {
  if (!token || resource.handle == NULL_OBJECT_HANDLE)
    return;
  uint16_t slot = tokenSlot(token);
  if (slot == 0 || slot >= kMaxResidencyManagers)
    return;
  auto &entry = g_registry[slot];
  entry.active_calls.fetch_add(1, std::memory_order_acq_rel);
  ResidencySetManager *mgr = entry.ptr.load(std::memory_order_acquire);
  if (mgr && mgr->token_ == token)
    mgr->enqueueRemove(resource);
  entry.active_calls.fetch_sub(1, std::memory_order_release);
}

void
ResidencySetManager::flush() {
  if (!enabled() || !has_pending_.load(std::memory_order_acquire))
    return;

  std::vector<WMT::Reference<WMT::Resource>> adds;
  std::vector<WMT::Reference<WMT::Resource>> removes;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!alive_.load(std::memory_order_relaxed))
      return;
    adds.swap(pending_add_);
    removes.swap(pending_remove_);
    has_pending_.store(false, std::memory_order_release);
  }

  if (adds.empty() && removes.empty())
    return;

  add_scratch_.clear();
  add_scratch_.reserve(adds.size());
  for (auto &r : adds)
    add_scratch_.push_back(r.handle);

  remove_scratch_.clear();
  remove_scratch_.reserve(removes.size());
  for (auto &r : removes)
    remove_scratch_.push_back(r.handle);

  MTLResidencySet_updateBatch(
      handle_,
      add_scratch_.empty() ? nullptr : add_scratch_.data(),
      static_cast<uint32_t>(add_scratch_.size()),
      remove_scratch_.empty() ? nullptr : remove_scratch_.data(),
      static_cast<uint32_t>(remove_scratch_.size()),
      1
  );

  uint64_t commits = total_commits_.fetch_add(1, std::memory_order_relaxed) + 1;
  if (trace_enabled_ && (commits == 1 || (commits % 120) == 0)) {
    fprintf(stderr, "[dxmt-residency] commits=%llu adds=%llu removes=%llu bypassed=%llu\n",
            (unsigned long long)commits,
            (unsigned long long)totalAdds(),
            (unsigned long long)totalRemoves(),
            (unsigned long long)bypassedUseResource());
    fflush(stderr);
  }
}

} // namespace dxmt
