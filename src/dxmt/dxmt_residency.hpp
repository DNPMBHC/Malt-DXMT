#pragma once
#include "Metal.hpp"
#include "dxmt_allocation.hpp"
#include "ftl.hpp"
#include "winemetal.h"
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace dxmt {

enum DXMT_RESOURCE_RESIDENCY : uint32_t {
  DXMT_RESOURCE_RESIDENCY_NULL = 0,
  DXMT_RESOURCE_RESIDENCY_VERTEX_READ = 1 << 0,
  DXMT_RESOURCE_RESIDENCY_VERTEX_WRITE = 1 << 1,
  DXMT_RESOURCE_RESIDENCY_FRAGMENT_READ = 1 << 2,
  DXMT_RESOURCE_RESIDENCY_FRAGMENT_WRITE = 1 << 3,
  DXMT_RESOURCE_RESIDENCY_OBJECT_READ = 1 << 4,
  DXMT_RESOURCE_RESIDENCY_OBJECT_WRITE = 1 << 5,
  DXMT_RESOURCE_RESIDENCY_MESH_READ = 1 << 6,
  DXMT_RESOURCE_RESIDENCY_MESH_WRITE = 1 << 7,
  DXMT_RESOURCE_RESIDENCY_MESH_GS_READ = 1 << 8,
  DXMT_RESOURCE_RESIDENCY_MESH_GS_WRITE = 1 << 9,
  DXMT_RESOURCE_RESIDENCY_OBJECT_GS_READ = 1 << 10,
  DXMT_RESOURCE_RESIDENCY_OBJECT_GS_WRITE = 1 << 11,
  DXMT_RESOURCE_RESIDENCY_READ = DXMT_RESOURCE_RESIDENCY_VERTEX_READ | DXMT_RESOURCE_RESIDENCY_FRAGMENT_READ |
                                 DXMT_RESOURCE_RESIDENCY_OBJECT_READ | DXMT_RESOURCE_RESIDENCY_MESH_READ |
                                 DXMT_RESOURCE_RESIDENCY_MESH_GS_READ | DXMT_RESOURCE_RESIDENCY_OBJECT_GS_READ,
  DXMT_RESOURCE_RESIDENCY_WRITE = DXMT_RESOURCE_RESIDENCY_VERTEX_WRITE | DXMT_RESOURCE_RESIDENCY_FRAGMENT_WRITE |
                                  DXMT_RESOURCE_RESIDENCY_OBJECT_WRITE | DXMT_RESOURCE_RESIDENCY_MESH_WRITE |
                                  DXMT_RESOURCE_RESIDENCY_MESH_GS_WRITE | DXMT_RESOURCE_RESIDENCY_OBJECT_GS_WRITE,
};

struct DXMT_RESOURCE_RESIDENCY_STATE {
  uint64_t last_encoder_id = 0;
  DXMT_RESOURCE_RESIDENCY last_residency_mask = DXMT_RESOURCE_RESIDENCY_NULL;
};

constexpr bool
CheckResourceResidency(DXMT_RESOURCE_RESIDENCY_STATE &state, uint64_t encoder_id, DXMT_RESOURCE_RESIDENCY &requested) {
  if (encoder_id > state.last_encoder_id) {
    state.last_residency_mask = requested;
    state.last_encoder_id = encoder_id;
    requested = state.last_residency_mask;
    return true;
  }
  if (encoder_id == state.last_encoder_id) {
    if ((state.last_residency_mask & requested) == requested) {
      // it's already resident
      return false;
    }
    state.last_residency_mask = requested | state.last_residency_mask;
    requested = state.last_residency_mask;
    return true;
  }
  // invalid
  return false;
};

constexpr WMTResourceUsage
GetUsageFromResidencyMask(DXMT_RESOURCE_RESIDENCY mask) {
  return ((mask & DXMT_RESOURCE_RESIDENCY_READ) ? WMTResourceUsageRead : WMTResourceUsage(0)) |
         ((mask & DXMT_RESOURCE_RESIDENCY_WRITE) ? WMTResourceUsageWrite : WMTResourceUsage(0));
}

constexpr WMTRenderStages
GetStagesFromResidencyMask(DXMT_RESOURCE_RESIDENCY mask) {
  return ((mask & (DXMT_RESOURCE_RESIDENCY_FRAGMENT_READ | DXMT_RESOURCE_RESIDENCY_FRAGMENT_WRITE))
              ? WMTRenderStageFragment
              : WMTRenderStages(0)) |
         ((mask & (DXMT_RESOURCE_RESIDENCY_VERTEX_READ | DXMT_RESOURCE_RESIDENCY_VERTEX_WRITE))
              ? WMTRenderStageVertex
              : WMTRenderStages(0)) |
         ((mask & (DXMT_RESOURCE_RESIDENCY_OBJECT_READ | DXMT_RESOURCE_RESIDENCY_OBJECT_WRITE |
                   DXMT_RESOURCE_RESIDENCY_OBJECT_GS_READ | DXMT_RESOURCE_RESIDENCY_OBJECT_GS_WRITE))
              ? WMTRenderStageObject
              : WMTRenderStages(0)) |
         ((mask & (DXMT_RESOURCE_RESIDENCY_MESH_READ | DXMT_RESOURCE_RESIDENCY_MESH_WRITE |
                   DXMT_RESOURCE_RESIDENCY_MESH_GS_READ | DXMT_RESOURCE_RESIDENCY_MESH_GS_WRITE))
              ? WMTRenderStageMesh
              : WMTRenderStages(0));
}

class ResidencySetManager {
public:
  ResidencySetManager() = default;
  ~ResidencySetManager();

  ResidencySetManager(const ResidencySetManager &) = delete;
  ResidencySetManager &operator=(const ResidencySetManager &) = delete;

  bool init(WMT::Device device, WMT::CommandQueue queue, uint32_t initial_capacity = 1024);
  void shutdown();

  bool enabled() const noexcept { return token_ != 0 && alive_.load(std::memory_order_acquire); }
  uint64_t token() const noexcept { return token_; }
  obj_handle_t handle() const noexcept { return handle_; }

  void addStaticResource(WMT::Resource resource);
  bool ensureResident(Allocation *allocation, WMT::Resource resource);
  bool ensureResourceResident(std::atomic<uint64_t> &token_slot, WMT::Resource resource);
  void flush();

  static void scheduleRemove(uint64_t token, WMT::Resource resource);

  uint64_t totalAdds() const noexcept { return total_adds_.load(std::memory_order_relaxed); }
  uint64_t totalRemoves() const noexcept { return total_removes_.load(std::memory_order_relaxed); }
  uint64_t totalCommits() const noexcept { return total_commits_.load(std::memory_order_relaxed); }
  uint64_t bypassedUseResource() const noexcept { return bypassed_use_resource_.load(std::memory_order_relaxed); }

private:
  void enqueueRemove(WMT::Resource resource);

  obj_handle_t handle_ = NULL_OBJECT_HANDLE;
  obj_handle_t queue_handle_ = NULL_OBJECT_HANDLE;
  uint16_t slot_id_ = 0;
  uint64_t token_ = 0;
  std::atomic<bool> alive_{false};
  std::atomic<bool> has_pending_{false};
  bool trace_enabled_ = false;
  std::mutex mutex_;
  std::vector<WMT::Reference<WMT::Resource>> pending_add_;
  std::vector<WMT::Reference<WMT::Resource>> pending_remove_;
  std::vector<obj_handle_t> add_scratch_;
  std::vector<obj_handle_t> remove_scratch_;
  std::atomic<uint64_t> total_adds_{0};
  std::atomic<uint64_t> total_removes_{0};
  std::atomic<uint64_t> total_commits_{0};
  std::atomic<uint64_t> bypassed_use_resource_{0};
};

} // namespace dxmt
