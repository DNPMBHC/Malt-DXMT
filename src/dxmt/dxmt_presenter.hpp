#pragma once
#include "Metal.hpp"
#include "dxmt_command.hpp"
#include "dxmt_pacer.hpp"
#include "dxmt_texture.hpp"
#include "rc/util_rc.hpp"
#include "rc/util_rc_ptr.hpp"
#include "thread.hpp"
#include "util_cpu_fence.hpp"
#include "winemetal.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>

namespace dxmt {

class ResidencySetManager;

struct DXMTPresentMetadata {
  float edr_scale;
  float max_content_luminance;
  float max_display_luminance;
};

constexpr uint32_t DXMT_GAMMA_CP_COUNT = 1024;

struct DXMTGammaRamp {
  float red[DXMT_GAMMA_CP_COUNT];
  float green[DXMT_GAMMA_CP_COUNT];
  float blue[DXMT_GAMMA_CP_COUNT];
  uint64_t version;
};

class Presenter : public RcObject {
public:
  static constexpr int kZeroCopyExternalSlot = -2;

  struct MailboxTicket {
    Rc<Presenter> presenter;
    Rc<TextureAllocation> external_alloc;
    int slot = -1;
    uint64_t seq = 0;

    bool
    valid() const {
      return presenter && (slot >= 0 || (slot == kZeroCopyExternalSlot && external_alloc));
    }
  };

  struct MailboxStats {
    uint64_t submitted = 0;
    uint64_t presented = 0;
    uint64_t dropped = 0;
    uint64_t zerocopy = 0;
    bool active = false;
  };

  Presenter(
      WMT::Device device, WMT::MetalLayer layer, InternalCommandLibrary &lib, float scale_factor, uint8_t sample_count
  );
  ~Presenter();

  bool changeLayerProperties(
      WMTPixelFormat format, WMTColorSpace colorspace, double width, double height, uint8_t sample_count
  );

  bool changeLayerColorSpace(WMTColorSpace colorspace);

  void changeHDRMetadata(const WMTHDRMetadata *metadata);

  void changeGammaRamp(const DXMTGammaRamp *gamma_ramp);

  void setWindowVisible(bool visible);
  PresentPolicyMode policyMode() const { return policy_mode_; }
  bool isAsyncMailboxConfigured() const { return async_mailbox_configured_; }
  bool tryAcquireMailboxForUpscale(
      WMT::Texture src_hint, WMT::Texture &out_texture, MailboxTicket &out_ticket
  );
  bool tryAcquireMailboxFastCopy(
      WMT::Texture backbuffer, bool allow_mailbox,
      WMT::Texture &out_texture, MailboxTicket &out_ticket
  );
  void ensureMailboxSlotResident(int slot, ResidencySetManager *mgr);
  void ensureGammaLutResident(ResidencySetManager *mgr);
  bool tryEnqueueZeroCopyMailbox(
      WMT::Texture backbuffer, bool allow_mailbox,
      Rc<TextureAllocation> &backbuffer_alloc, MailboxTicket &out_ticket
  );
  void publishMailboxFrame(int slot, uint64_t seq, Rc<TextureAllocation> external_alloc = nullptr);
  bool isExternalAllocationBusy(const TextureAllocation *alloc);
  void waitForAnyExternalSlot(uint64_t timeout_ms = 50);
  void drainMailbox();
  void shutdownMailbox();
  MailboxStats getMailboxStats() const;
  WMTLayerPresentStats getPresentStats();

  class PresentState {
  public:
    DXMTPresentMetadata metadata;
    uint64_t frame_id;
    Presenter *presenter;
    PresentState(DXMTPresentMetadata metadata, uint64_t frame_id, Presenter *presenter) :
        metadata(metadata),
        frame_id(frame_id),
        presenter(presenter) {}
    PresentState(const PresentState &copy) = delete;
    PresentState(PresentState &&move) {
      metadata = move.metadata;
      frame_id = move.frame_id;
      presenter = move.presenter;
      move.presenter = nullptr;
    };
    ~PresentState() {
      if (presenter) {
        presenter->frame_presented_.signal(frame_id);
        presenter = nullptr;
      }
    };
  };

  PresentState synchronizeLayerProperties();

  struct M4DirectPresentInfo {
    WMT::MetalDrawable drawable{NULL_OBJECT_HANDLE};
    WMT::Texture target_texture{NULL_OBJECT_HANDLE};
    WMT::Texture gamma_lut{NULL_OBJECT_HANDLE};
    WMT::RenderPipelineState pso{NULL_OBJECT_HANDLE};
    double width = 0.0;
    double height = 0.0;
    bool fast_copy = false;
  };
  bool acquireM4DirectPresent(WMT::Texture src, M4DirectPresentInfo &out);
  bool tryAcquireMailboxRenderTarget(
      WMT::Texture src, bool allow_mailbox, M4DirectPresentInfo &out, MailboxTicket &out_ticket
  );

  WMT::MetalDrawable encodeCommands(
      WMT::CommandBuffer cmdbuf, WMT::Texture backbuffer, DXMTPresentMetadata metadata,
      std::function<void(WMT::RenderCommandEncoder)> &&wait_fences,
      std::function<void(WMT::RenderCommandEncoder)> &&update_fences,
      bool allow_mailbox = false,
      MailboxTicket *out_ticket = nullptr,
      std::function<void(WMT::BlitCommandEncoder)> &&blit_wait_fences = {},
      std::function<void(WMT::BlitCommandEncoder)> &&blit_update_fences = {},
      Rc<TextureAllocation> backbuffer_alloc = nullptr
  );

private:
  static constexpr size_t kMailboxSlots = 4;
  static constexpr uint64_t kMaxInFlightPresents = 2;

  struct InFlightExternalAlloc {
    Rc<TextureAllocation> alloc;
    uint64_t done_seq = 0;
  };

  void buildRenderPipelineState(bool is_pq, bool with_hdr_metadata, bool is_ms, bool gamma_enable);
  void startMailboxThreadIfNeeded();
  bool ensureMailboxResourcesLocked();
  void reapCompletedPresentsLocked();
  void advanceCachedDoneSeq(uint64_t signaled);
  bool acquireMailboxSlotLocked(WMT::Texture &out_texture, int &out_slot, uint64_t &out_seq, bool allow_pass2);
  bool acquireMailboxSlot(WMT::Texture &out_texture, int &out_slot, uint64_t &out_seq);
  void presentThreadMain();

  WMT::Device device_;
  WMT::MetalLayer layer_;
  InternalCommandLibrary &lib_;
  WMTLayerProps layer_props_;
  uint32_t sample_count_;
  WMTColorSpace colorspace_ = WMTColorSpaceSRGB;
  WMTHDRMetadata hdr_metadata_;
  bool has_hdr_metadata_ = false;
  WMTPixelFormat source_format_ = WMTPixelFormatInvalid;
  uint64_t display_setting_version_ = 0;
  WMTColorSpace display_colorspace_ = WMTColorSpaceSRGB;
  WMTHDRMetadata display_hdr_metadata_;
  WMTEDRValue display_edr_value_{0.0, 1.0};
  uint64_t gamma_version_ = 0;
  std::array<float, DXMT_GAMMA_CP_COUNT * 4> gamma_lut_rgba_;
  WMT::Reference<WMT::Texture> gamma_lut_texture_;
  std::atomic<uint64_t> gamma_lut_resident_token_{0};
  WMT::Reference<WMT::RenderPipelineState> present_blit_;
  WMT::Reference<WMT::RenderPipelineState> present_scale_;
  std::atomic_flag pso_valid = 0;
  uint64_t frame_requested_ = 0;
  CpuFence frame_presented_ = 0;

  PresentPolicyMode policy_mode_ = PresentPolicyMode::Legacy;
  bool async_mailbox_configured_ = false;
  bool mailbox_fast_copy_ = false;
  bool current_pso_is_hdr_ = false;
  bool current_pso_gamma_enabled_ = false;
  bool present_trace_ = false;
  bool mailbox_sync_wait_ = false;
  std::atomic<bool> mailbox_ready_{false};
  std::atomic<bool> mailbox_shutdown_done_{false};
  mutable dxmt::mutex mailbox_mutex_;
  dxmt::condition_variable mailbox_cv_;
  dxmt::condition_variable mailbox_done_cv_;
  bool mailbox_stop_ = false;
  bool mailbox_window_visible_ = true;
  bool mailbox_latest_is_external_ = false;
  int mailbox_latest_slot_ = -1;
  int mailbox_presenting_slot_ = -1;
  Rc<TextureAllocation> mailbox_latest_external_alloc_;
  Rc<TextureAllocation> mailbox_presenting_external_alloc_;
  struct PendingMainExternal {
    Rc<TextureAllocation> alloc;
    uint64_t seq = 0;
  };
  static constexpr size_t kMaxPendingMainExternal = 4;
  std::array<PendingMainExternal, 4> pending_main_external_;
  uint32_t pending_main_external_count_ = 0;
  std::array<InFlightExternalAlloc, kMailboxSlots> in_flight_external_;
  uint64_t mailbox_slot_seq_[kMailboxSlots] = {};
  uint64_t mailbox_slot_encoded_seq_[kMailboxSlots] = {};
  uint64_t mailbox_slot_completed_seq_[kMailboxSlots] = {};
  uint64_t mailbox_slot_present_seq_[kMailboxSlots] = {};
  uint64_t mailbox_next_seq_ = 0;
  uint64_t present_next_seq_ = 0;
  std::atomic<uint64_t> cached_present_done_seq_{0};
  uint64_t mailbox_width_ = 0;
  uint64_t mailbox_height_ = 0;
  WMTPixelFormat mailbox_format_ = WMTPixelFormatInvalid;
  std::array<WMT::Reference<WMT::Texture>, kMailboxSlots> mailbox_textures_;
  std::array<std::atomic<uint64_t>, kMailboxSlots> mailbox_resident_tokens_{};
  WMT::Reference<WMT::CommandQueue> present_queue_;
  WMT::Reference<WMT::SharedEvent> present_event_;
  obj_handle_t present_residency_set_ = NULL_OBJECT_HANDLE;
  dxmt::thread present_thread_;
  std::atomic<uint64_t> mailbox_submitted_count_{0};
  std::atomic<uint64_t> mailbox_presented_count_{0};
  std::atomic<uint64_t> mailbox_dropped_count_{0};
  std::atomic<uint64_t> mailbox_zerocopy_count_{0};
  bool mailbox_warned_mismatch_ = false;
  bool mailbox_logged_direct_fx_ = false;
  bool mailbox_logged_zerocopy_ = false;
};
} // namespace dxmt