
#include <algorithm>
#include <chrono>
#include <cstdio>
#include "Metal.hpp"
#include "config/config.hpp"
#include "dxmt_format.hpp"
#include "dxmt_presenter.hpp"
#include "dxmt_residency.hpp"
#include "log/log.hpp"
#include "util_env.hpp"
#include "util_likely.hpp"


namespace dxmt {

Presenter::Presenter(WMT::Device device, WMT::MetalLayer layer, InternalCommandLibrary &lib, float scale_factor, uint8_t sample_count) :
    device_(device),
    layer_(layer),
    lib_(lib),
    sample_count_(sample_count) {
  auto &cfg = Config::getInstance();
  bool framebuffer_only = cfg.getOption<bool>("dxgi.framebufferOnly", false);
  int max_drawables = cfg.getOption<int>("dxmt.maximumDrawableCount", 0);
  bool async_opt = cfg.getOption<bool>("dxgi.asyncMailbox", false);
  bool fast_copy_opt = cfg.getOption<bool>("dxmt.mailboxFastCopy", false);
  std::string mode_opt = cfg.getOption<std::string>("dxmt.presentMode", "");
  policy_mode_ = ParsePresentPolicyMode(mode_opt, async_opt, max_drawables);

  if (policy_mode_ == PresentPolicyMode::Competitive) {
    async_mailbox_configured_ = true;
    mailbox_fast_copy_ = true;
    if (max_drawables == 0)
      max_drawables = 2;
  } else if (policy_mode_ == PresentPolicyMode::Throughput) {
    std::string raw_async = cfg.getOption<std::string>("dxgi.asyncMailbox", "");
    async_mailbox_configured_ = raw_async.empty() ? true : async_opt;
    mailbox_fast_copy_ = true;
    if (max_drawables == 0)
      max_drawables = 3;
  } else if (policy_mode_ == PresentPolicyMode::Paced) {
    async_mailbox_configured_ = false;
    mailbox_fast_copy_ = fast_copy_opt;
    if (max_drawables == 0)
      max_drawables = 3;
  } else {
    async_mailbox_configured_ = async_opt;
    mailbox_fast_copy_ = fast_copy_opt;
  }
  auto trace_env = env::getEnvVar("DXMT_PRESENT_TRACE");
  present_trace_ = !trace_env.empty() && trace_env[0] != '0';
  auto sync_wait_env = env::getEnvVar("DXMT_MAILBOX_SYNC_WAIT");
  mailbox_sync_wait_ = (!sync_wait_env.empty() && sync_wait_env[0] != '0') ||
                       cfg.getOption<bool>("dxmt.mailboxSyncWait", false);

  layer_.getProps(layer_props_);
  layer_props_.device = device;
  layer_props_.opaque = true;
  layer_props_.display_sync_enabled = false;
  layer_props_.framebuffer_only = framebuffer_only;
  layer_props_.contents_scale = layer_props_.contents_scale * scale_factor;
  layer_props_.maximum_drawable_count = (max_drawables == 2 || max_drawables == 3) ? (uint32_t)max_drawables : 0;

  if (present_trace_) {
    std::fprintf(
        stderr,
        "[dxmt-present] Presenter init: mode=%s fbOnly=%d maxDrawables=%u asyncMailbox=%d fastCopy=%d syncWait=%d scale=%.2f\n",
        PresentPolicyModeName(policy_mode_), (int)layer_props_.framebuffer_only,
        layer_props_.maximum_drawable_count, (int)async_mailbox_configured_,
        (int)mailbox_fast_copy_, (int)mailbox_sync_wait_, scale_factor
    );
    std::fflush(stderr);
  }

  WMTTextureInfo texture_info;
  texture_info.type = WMTTextureType2D;
  texture_info.pixel_format = WMTPixelFormatRGBA32Float;
  texture_info.usage = WMTTextureUsageShaderRead;
  texture_info.options = WMTResourceStorageModeShared;
  texture_info.width = DXMT_GAMMA_CP_COUNT;
  texture_info.height = 1;
  texture_info.depth = 1;
  texture_info.mipmap_level_count = 1;
  texture_info.sample_count = 1;
  texture_info.array_length = 1;
  gamma_lut_texture_ = device.newTexture(texture_info);
}

Presenter::~Presenter() {
  shutdownMailbox();
}

void
Presenter::startMailboxThreadIfNeeded() {
  if (!async_mailbox_configured_ || mailbox_shutdown_done_.load(std::memory_order_acquire))
    return;
  std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
  if (mailbox_stop_ || present_thread_.joinable())
    return;
  present_queue_ = device_.newCommandQueue(8);
  present_event_ = device_.newSharedEvent();
  present_residency_set_ = MTLResidencySet_create(device_, present_queue_, kMailboxSlots);
  present_next_seq_ = 0;
  cached_present_done_seq_.store(0, std::memory_order_release);
  present_thread_ = dxmt::thread([this]() { this->presentThreadMain(); });
}

void
Presenter::advanceCachedDoneSeq(uint64_t signaled) {
  uint64_t cur = cached_present_done_seq_.load(std::memory_order_relaxed);
  while (signaled > cur &&
         !cached_present_done_seq_.compare_exchange_weak(cur, signaled, std::memory_order_release, std::memory_order_relaxed)) {
  }
}

void
Presenter::reapCompletedPresentsLocked() {
  uint64_t done = cached_present_done_seq_.load(std::memory_order_acquire);
  for (auto &entry : in_flight_external_) {
    if (entry.alloc && entry.done_seq <= done) {
      entry.alloc = nullptr;
      entry.done_seq = 0;
    }
  }
}

void
Presenter::drainMailbox() {
  uint64_t wait_seq = 0;
  WMT::Reference<WMT::SharedEvent> ev;
  {
    std::unique_lock<dxmt::mutex> lock(mailbox_mutex_);
    mailbox_latest_slot_ = -1;
    mailbox_latest_is_external_ = false;
    mailbox_latest_external_alloc_ = nullptr;
    mailbox_done_cv_.wait(lock, [this]() {
      return (mailbox_presenting_slot_ < 0 && !mailbox_presenting_external_alloc_) || mailbox_stop_;
    });
    wait_seq = present_next_seq_;
    ev = present_event_;
  }
  if (ev && wait_seq > 0) {
    uint64_t sig = ev.signaledValue();
    advanceCachedDoneSeq(sig);
    if (sig < wait_seq) {
      ev.waitUntilSignaledValue(wait_seq, 2000);
      advanceCachedDoneSeq(ev.signaledValue());
    }
  }
  {
    std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
    reapCompletedPresentsLocked();
    for (auto &entry : in_flight_external_) {
      entry.alloc = nullptr;
      entry.done_seq = 0;
    }
  }
}

bool
Presenter::ensureMailboxResourcesLocked() {
  if (!async_mailbox_configured_ || mailbox_stop_) {
    mailbox_ready_.store(false, std::memory_order_release);
    return false;
  }
  uint64_t width = (uint64_t)std::max(0.0, layer_props_.drawable_width);
  uint64_t height = (uint64_t)std::max(0.0, layer_props_.drawable_height);
  WMTPixelFormat fmt = layer_props_.pixel_format;
  if (width == 0 || height == 0 || fmt == WMTPixelFormatInvalid) {
    mailbox_ready_.store(false, std::memory_order_release);
    return false;
  }
  if (mailbox_width_ == width && mailbox_height_ == height && mailbox_format_ == fmt && mailbox_textures_[0]) {
    mailbox_ready_.store(true, std::memory_order_release);
    return true;
  }

  std::array<WMT::Reference<WMT::Texture>, kMailboxSlots> old_refs;
  std::array<obj_handle_t, kMailboxSlots> old_handles = {};
  uint32_t old_count = 0;
  std::array<obj_handle_t, kMailboxSlots> new_handles = {};
  for (size_t i = 0; i < kMailboxSlots; i++) {
    uint64_t old_tok = mailbox_resident_tokens_[i].exchange(0, std::memory_order_acq_rel);
    if (old_tok && mailbox_textures_[i])
      ResidencySetManager::scheduleRemove(old_tok, mailbox_textures_[i]);
    if (mailbox_textures_[i]) {
      old_handles[old_count++] = mailbox_textures_[i].handle;
      old_refs[i] = std::move(mailbox_textures_[i]);
    }
  }

  for (size_t i = 0; i < kMailboxSlots; i++) {
    WMTTextureInfo info = {};
    info.type = WMTTextureType2D;
    info.pixel_format = fmt;
    info.usage = (WMTTextureUsage)(WMTTextureUsageRenderTarget | WMTTextureUsageShaderRead | WMTTextureUsageShaderWrite);
    info.options = WMTResourceStorageModePrivate;
    info.width = (uint32_t)width;
    info.height = (uint32_t)height;
    info.depth = 1;
    info.mipmap_level_count = 1;
    info.sample_count = 1;
    info.array_length = 1;
    mailbox_textures_[i] = device_.newTexture(info);
    if (!mailbox_textures_[i]) {
      for (size_t j = 0; j < kMailboxSlots; j++)
        mailbox_textures_[j] = nullptr;
      mailbox_width_ = 0;
      mailbox_height_ = 0;
      mailbox_format_ = WMTPixelFormatInvalid;
      mailbox_ready_.store(false, std::memory_order_release);
      if (present_residency_set_ && old_count > 0)
        MTLResidencySet_updateBatch(present_residency_set_, nullptr, 0, old_handles.data(), old_count, 1);
      WARN("DXMT Presenter: failed to allocate mailbox textures ", width, "x", height);
      return false;
    }
    new_handles[i] = mailbox_textures_[i].handle;
    mailbox_slot_seq_[i] = 0;
    mailbox_slot_encoded_seq_[i] = 0;
    mailbox_slot_completed_seq_[i] = 0;
    mailbox_slot_present_seq_[i] = 0;
  }
  if (present_residency_set_) {
    MTLResidencySet_updateBatch(
        present_residency_set_,
        new_handles.data(), (uint32_t)kMailboxSlots,
        old_count > 0 ? old_handles.data() : nullptr, old_count,
        1
    );
  }
  mailbox_width_ = width;
  mailbox_height_ = height;
  mailbox_format_ = fmt;
  mailbox_latest_slot_ = -1;
  mailbox_latest_is_external_ = false;
  mailbox_latest_external_alloc_ = nullptr;
  mailbox_warned_mismatch_ = false;
  mailbox_ready_.store(true, std::memory_order_release);
  if (present_trace_) {
    std::fprintf(stderr, "[dxmt-present] Mailbox ready: %llu x %llu fmt=%u slots=%zu\n",
                 (unsigned long long)width, (unsigned long long)height, (unsigned)fmt, kMailboxSlots);
    std::fflush(stderr);
  }
  return true;
}

void
Presenter::setWindowVisible(bool visible) {
  std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
  if (mailbox_window_visible_ != visible) {
    mailbox_window_visible_ = visible;
    if (visible)
      mailbox_cv_.notify_one();
  }
}

bool
Presenter::acquireMailboxSlotLocked(
    WMT::Texture &out_texture, int &out_slot, uint64_t &out_seq, bool allow_pass2
) {
  out_texture = WMT::Texture{NULL_OBJECT_HANDLE};
  out_slot = -1;
  out_seq = 0;
  if (mailbox_stop_ || !mailbox_textures_[0] ||
      mailbox_width_ != (uint64_t)layer_props_.drawable_width ||
      mailbox_height_ != (uint64_t)layer_props_.drawable_height ||
      mailbox_format_ != layer_props_.pixel_format) {
    return false;
  }
  reapCompletedPresentsLocked();
  uint64_t done_seq = cached_present_done_seq_.load(std::memory_order_acquire);

  auto find_free_slot = [this, done_seq, allow_pass2]() -> int {
    // Pass 1: slot is neither presenting nor latest AND both main render & present blit finished.
    for (size_t i = 0; i < kMailboxSlots; i++) {
      if ((int)i == mailbox_presenting_slot_ || (!mailbox_latest_is_external_ && (int)i == mailbox_latest_slot_))
        continue;
      if (mailbox_slot_present_seq_[i] > done_seq)
        continue;
      if (mailbox_slot_encoded_seq_[i] <= mailbox_slot_completed_seq_[i])
        return (int)i;
    }
    if (!allow_pass2)
      return -1;
    // Pass 2: oldest in-flight slot whose present blit finished (safe in main-queue FIFO order).
    uint64_t oldest = ~0ull;
    int chosen = -1;
    for (size_t i = 0; i < kMailboxSlots; i++) {
      if ((int)i == mailbox_presenting_slot_ || (!mailbox_latest_is_external_ && (int)i == mailbox_latest_slot_))
        continue;
      if (mailbox_slot_present_seq_[i] > done_seq)
        continue;
      if (mailbox_slot_encoded_seq_[i] < oldest) {
        oldest = mailbox_slot_encoded_seq_[i];
        chosen = (int)i;
      }
    }
    return chosen;
  };

  int chosen_slot = find_free_slot();
  if (chosen_slot < 0 || !mailbox_textures_[chosen_slot])
    return false;
  out_texture = mailbox_textures_[chosen_slot];
  out_slot = chosen_slot;
  out_seq = ++mailbox_next_seq_;
  mailbox_slot_encoded_seq_[chosen_slot] = out_seq;
  return true;
}

bool
Presenter::acquireMailboxSlot(WMT::Texture &out_texture, int &out_slot, uint64_t &out_seq) {
  WMT::Reference<WMT::SharedEvent> ev;
  {
    std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
    // Try strictly completed slots (Pass 1) first so a stale cached_present_done_seq_ never
    // traps Pass 2 into repeatedly overwriting a single slot and starving publishMailboxFrame().
    if (acquireMailboxSlotLocked(out_texture, out_slot, out_seq, false))
      return true;
    ev = present_event_;
  }
  if (ev)
    advanceCachedDoneSeq(ev.signaledValue());
  std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
  return acquireMailboxSlotLocked(out_texture, out_slot, out_seq, true);
}

bool
Presenter::tryAcquireMailboxForUpscale(
    WMT::Texture src_hint, WMT::Texture &out_texture, MailboxTicket &out_ticket
) {
  out_texture = WMT::Texture{NULL_OBJECT_HANDLE};
  out_ticket.slot = -1;
  out_ticket.seq = 0;
  if (!async_mailbox_configured_ || !mailbox_ready_.load(std::memory_order_acquire))
    return false;
  if (current_pso_is_hdr_ || current_pso_gamma_enabled_ || sample_count_ != 1 || Is_sRGBVariant(source_format_))
    return false;
  if (!src_hint.handle ||
      src_hint.width() != (uint64_t)layer_props_.drawable_width ||
      src_hint.height() != (uint64_t)layer_props_.drawable_height ||
      src_hint.pixelFormat() != layer_props_.pixel_format) {
    return false;
  }
  int slot = -1;
  uint64_t seq = 0;
  if (!acquireMailboxSlot(out_texture, slot, seq))
    return false;
  out_ticket.slot = slot;
  out_ticket.seq = seq;
  if (present_trace_ && !mailbox_logged_direct_fx_) {
    mailbox_logged_direct_fx_ = true;
    std::fprintf(stderr, "[dxmt-present] MetalFX direct-to-mailbox active: %llux%llu fmt=%u\n",
                 (unsigned long long)src_hint.width(), (unsigned long long)src_hint.height(),
                 (unsigned)src_hint.pixelFormat());
    std::fflush(stderr);
  }
  return true;
}

void
Presenter::publishMailboxFrame(int slot, uint64_t seq, Rc<TextureAllocation> external_alloc) {
  bool is_external = (slot == kZeroCopyExternalSlot && external_alloc);
  if (!is_external && (slot < 0 || slot >= (int)kMailboxSlots))
    return;
  bool notify = false;
  {
    std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
    if (is_external) {
      for (auto &p : pending_main_external_) {
        if (p.seq == seq) {
          p.alloc = nullptr;
          p.seq = 0;
          if (pending_main_external_count_ > 0)
            pending_main_external_count_--;
          break;
        }
      }
    }
    if (mailbox_stop_)
      return;
    if (is_external) {
      if (mailbox_latest_is_external_ || mailbox_latest_slot_ >= 0)
        mailbox_dropped_count_.fetch_add(1, std::memory_order_relaxed);
      mailbox_latest_is_external_ = true;
      mailbox_latest_slot_ = kZeroCopyExternalSlot;
      mailbox_latest_external_alloc_ = std::move(external_alloc);
      mailbox_submitted_count_.fetch_add(1, std::memory_order_relaxed);
      notify = true;
    } else {
      if (!mailbox_textures_[slot])
        return;
      if (seq > mailbox_slot_completed_seq_[slot])
        mailbox_slot_completed_seq_[slot] = seq;
      // Skip publishing if the encoder already reused this slot for a newer in-flight frame.
      if (seq != mailbox_slot_encoded_seq_[slot]) {
        mailbox_dropped_count_.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      if (mailbox_latest_is_external_ || mailbox_latest_slot_ >= 0)
        mailbox_dropped_count_.fetch_add(1, std::memory_order_relaxed);
      mailbox_latest_is_external_ = false;
      mailbox_latest_external_alloc_ = nullptr;
      mailbox_slot_seq_[slot] = seq;
      mailbox_latest_slot_ = slot;
      mailbox_submitted_count_.fetch_add(1, std::memory_order_relaxed);
      notify = true;
    }
  }
  if (notify)
    mailbox_cv_.notify_one();
}

bool
Presenter::isExternalAllocationBusy(const TextureAllocation *alloc) {
  if (!alloc)
    return false;
  WMT::Reference<WMT::SharedEvent> ev;
  bool found_in_flight = false;
  {
    std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
    reapCompletedPresentsLocked();
    for (const auto &p : pending_main_external_) {
      if (p.alloc.ptr() == alloc)
        return true;
    }
    if (mailbox_latest_external_alloc_.ptr() == alloc || mailbox_presenting_external_alloc_.ptr() == alloc)
      return true;
    for (const auto &entry : in_flight_external_) {
      if (entry.alloc.ptr() == alloc) {
        found_in_flight = true;
        ev = present_event_;
        break;
      }
    }
    if (!found_in_flight)
      return false;
  }
  // Query signaledValue outside mailbox_mutex_ to avoid blocking present thread.
  if (ev)
    advanceCachedDoneSeq(ev.signaledValue());
  std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
  reapCompletedPresentsLocked();
  for (const auto &p : pending_main_external_) {
    if (p.alloc.ptr() == alloc)
      return true;
  }
  if (mailbox_latest_external_alloc_.ptr() == alloc || mailbox_presenting_external_alloc_.ptr() == alloc)
    return true;
  for (const auto &entry : in_flight_external_) {
    if (entry.alloc.ptr() == alloc)
      return true;
  }
  return false;
}

void
Presenter::waitForAnyExternalSlot(uint64_t timeout_ms) {
  uint64_t target_seq = 0;
  WMT::Reference<WMT::SharedEvent> ev;
  {
    std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
    uint64_t earliest = ~0ull;
    for (const auto &entry : in_flight_external_) {
      if (entry.alloc && entry.done_seq < earliest)
        earliest = entry.done_seq;
    }
    if (earliest != ~0ull) {
      target_seq = earliest;
      ev = present_event_;
    }
  }
  if (ev && target_seq > 0) {
    uint64_t sig = ev.signaledValue();
    advanceCachedDoneSeq(sig);
    if (sig < target_seq) {
      ev.waitUntilSignaledValue(target_seq, timeout_ms);
      advanceCachedDoneSeq(ev.signaledValue());
    }
    std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
    reapCompletedPresentsLocked();
  }
}

void
Presenter::shutdownMailbox() {
  bool expected = false;
  if (!mailbox_shutdown_done_.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
    return;
  mailbox_ready_.store(false, std::memory_order_release);
  dxmt::thread thread_to_join;
  {
    std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
    mailbox_stop_ = true;
    mailbox_latest_slot_ = -1;
    mailbox_latest_is_external_ = false;
    mailbox_latest_external_alloc_ = nullptr;
    thread_to_join = std::move(present_thread_);
  }
  mailbox_cv_.notify_all();
  mailbox_done_cv_.notify_all();
  if (thread_to_join.joinable())
    thread_to_join.join();
  uint64_t wait_seq = 0;
  WMT::Reference<WMT::SharedEvent> ev;
  {
    std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
    wait_seq = present_next_seq_;
    ev = present_event_;
  }
  if (ev && wait_seq > 0 && ev.signaledValue() < wait_seq)
    ev.waitUntilSignaledValue(wait_seq, 2000);
  std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
  mailbox_presenting_external_alloc_ = nullptr;
  for (auto &p : pending_main_external_) {
    p.alloc = nullptr;
    p.seq = 0;
  }
  pending_main_external_count_ = 0;
  for (auto &entry : in_flight_external_) {
    entry.alloc = nullptr;
    entry.done_seq = 0;
  }
  for (size_t i = 0; i < kMailboxSlots; i++) {
    uint64_t old_tok = mailbox_resident_tokens_[i].exchange(0, std::memory_order_acq_rel);
    if (old_tok && mailbox_textures_[i])
      ResidencySetManager::scheduleRemove(old_tok, mailbox_textures_[i]);
    mailbox_textures_[i] = nullptr;
  }
  if (present_residency_set_) {
    MTLResidencySet_destroy(present_residency_set_, present_queue_);
    present_residency_set_ = NULL_OBJECT_HANDLE;
  }
  present_queue_ = nullptr;
  present_event_ = nullptr;
}

Presenter::MailboxStats
Presenter::getMailboxStats() const {
  return {
      mailbox_submitted_count_.load(std::memory_order_relaxed),
      mailbox_presented_count_.load(std::memory_order_relaxed),
      mailbox_dropped_count_.load(std::memory_order_relaxed),
      mailbox_zerocopy_count_.load(std::memory_order_relaxed),
      mailbox_ready_.load(std::memory_order_relaxed),
  };
}

WMTLayerPresentStats
Presenter::getPresentStats() {
  WMTLayerPresentStats stats = {};
  layer_.getPresentStats(stats);
  return stats;
}

void
Presenter::presentThreadMain() {
  env::setThreadName("dxmt-present-thread");
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  double nd_sum_ms = 0.0, gpu_sum_ms = 0.0;
  uint32_t prof_n = 0;
  for (;;) {
    int slot = -1;
    bool is_external = false;
    uint64_t submitted_pseq = 0;
    uint64_t wait_for_pseq = 0;
    Rc<TextureAllocation> ext_alloc;
    WMT::Reference<WMT::Texture> src_texture;
    WMT::Reference<WMT::CommandQueue> queue;
    WMT::Reference<WMT::SharedEvent> ev;
    WMT::Reference<WMT::RenderPipelineState> blit_pso;
    bool fb_only = false;
    uint64_t expected_w = 0, expected_h = 0;
    WMTPixelFormat expected_fmt = WMTPixelFormatInvalid;
    {
      std::unique_lock<dxmt::mutex> lock(mailbox_mutex_);
      mailbox_cv_.wait(lock, [this]() {
        return mailbox_stop_ ||
               (mailbox_window_visible_ && (mailbox_latest_is_external_ || mailbox_latest_slot_ >= 0));
      });
      if (mailbox_stop_)
        break;
      reapCompletedPresentsLocked();
      is_external = mailbox_latest_is_external_;
      slot = mailbox_latest_slot_;
      mailbox_latest_is_external_ = false;
      mailbox_latest_slot_ = -1;
      if (is_external) {
        ext_alloc = std::move(mailbox_latest_external_alloc_);
        mailbox_presenting_external_alloc_ = ext_alloc;
        mailbox_presenting_slot_ = kZeroCopyExternalSlot;
        if (ext_alloc)
          src_texture = ext_alloc->texture();
      } else {
        mailbox_presenting_slot_ = slot;
        mailbox_presenting_external_alloc_ = nullptr;
        src_texture = mailbox_textures_[slot];
      }
      queue = present_queue_;
      ev = present_event_;
      blit_pso = present_blit_;
      fb_only = layer_props_.framebuffer_only;
      expected_w = mailbox_width_;
      expected_h = mailbox_height_;
      expected_fmt = mailbox_format_;
      uint64_t done_seq = cached_present_done_seq_.load(std::memory_order_acquire);
      if (!mailbox_sync_wait_ && ev && present_next_seq_ >= done_seq + kMaxInFlightPresents) {
        wait_for_pseq = present_next_seq_ - (kMaxInFlightPresents - 1);
      }
    }

    if (!mailbox_sync_wait_ && ev) {
      uint64_t sig = ev.signaledValue();
      advanceCachedDoneSeq(sig);
      if (wait_for_pseq > 0) {
        while (sig < wait_for_pseq) {
          {
            std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
            if (mailbox_stop_)
              break;
          }
          ev.waitUntilSignaledValue(wait_for_pseq, 16);
          sig = ev.signaledValue();
          advanceCachedDoneSeq(sig);
          // Never allow in-flight presents to wrap and overwrite in_flight_external_[pseq % kMailboxSlots].
          if (present_next_seq_ < sig + kMailboxSlots)
            break;
        }
      }
      std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
      if (mailbox_stop_) {
        mailbox_presenting_slot_ = -1;
        mailbox_presenting_external_alloc_ = nullptr;
        mailbox_done_cv_.notify_all();
        break;
      }
      reapCompletedPresentsLocked();
    }

    bool presented = false;
    if (src_texture && queue) {
      auto pool = WMT::MakeAutoreleasePool();
      auto t0 = std::chrono::steady_clock::now();
      auto drawable = layer_.nextDrawable();
      auto t1 = std::chrono::steady_clock::now();
      if (drawable.handle) {
        auto dst_texture = drawable.texture();
        if (dst_texture.handle &&
            dst_texture.width() == expected_w &&
            dst_texture.height() == expected_h &&
            dst_texture.pixelFormat() == expected_fmt) {
          auto pcmd = queue.commandBuffer();
          bool use_render_copy = fb_only && blit_pso;
          if (use_render_copy) {
            WMTRenderPassInfo rinfo;
            WMT::InitializeRenderPassInfo(rinfo);
            rinfo.colors[0].load_action = WMTLoadActionDontCare;
            rinfo.colors[0].store_action = WMTStoreActionStore;
            rinfo.colors[0].texture = dst_texture;
            auto renc = pcmd.renderCommandEncoder(rinfo);
            DXMTPresentMetadata meta = {1.0f, 100.0f, 100.0f};
            renc.setFragmentTexture(src_texture, 0);
            renc.setFragmentBytes(&meta, sizeof(meta), 0);
            renc.setRenderPipelineState(blit_pso);
            renc.setViewport({0, 0, (double)expected_w, (double)expected_h, 0, 1});
            renc.drawPrimitives(WMTPrimitiveTypeTriangle, 0, 3);
            renc.endEncoding();
          } else {
            auto blit = pcmd.blitCommandEncoder();
            struct wmtcmd_blit_copy_texture copy_cmd = {};
            copy_cmd.type = WMTBlitCommandCopyTexture;
            copy_cmd.next.set(nullptr);
            copy_cmd.src = src_texture.handle;
            copy_cmd.dst = dst_texture.handle;
            MTLBlitCommandEncoder_encodeCommands(blit.handle, (const struct wmtcmd_base *)&copy_cmd);
            blit.endEncoding();
          }
          bool use_async_signal = !mailbox_sync_wait_ && ev;
          if (use_async_signal) {
            submitted_pseq = ++present_next_seq_;
            pcmd.encodeSignalEvent(ev, submitted_pseq);
          }
          pcmd.presentDrawable(drawable);
          pcmd.commit();
          if (!use_async_signal)
            pcmd.waitUntilCompleted();
          auto t2 = std::chrono::steady_clock::now();
          if (present_trace_) {
            nd_sum_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            gpu_sum_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
            if (++prof_n >= 60) {
              std::fprintf(
                  stderr,
                  "[dxmt-mb-prof] n=%u mode=%s avgNextDrawable=%.2fms avgSubmit=%.2fms zc=%llu\n",
                  prof_n, use_async_signal ? "asyncBlit" : "blitCopy",
                  nd_sum_ms / prof_n, gpu_sum_ms / prof_n,
                  (unsigned long long)mailbox_zerocopy_count_.load(std::memory_order_relaxed)
              );
              std::fflush(stderr);
              nd_sum_ms = gpu_sum_ms = 0.0;
              prof_n = 0;
            }
          }
          presented = true;
        } else if (present_trace_ && !mailbox_warned_mismatch_) {
          mailbox_warned_mismatch_ = true;
          std::fprintf(
              stderr,
              "[dxmt-present] Mailbox skipped mismatch: src=%llux%llu fmt=%u dst=%llux%llu fmt=%u\n",
              (unsigned long long)expected_w, (unsigned long long)expected_h, (unsigned)expected_fmt,
              dst_texture.handle ? (unsigned long long)dst_texture.width() : 0ull,
              dst_texture.handle ? (unsigned long long)dst_texture.height() : 0ull,
              dst_texture.handle ? (unsigned)dst_texture.pixelFormat() : 0u
          );
          std::fflush(stderr);
        }
      }
    }

    {
      std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
      if (presented && submitted_pseq > 0) {
        if (is_external && ext_alloc) {
          reapCompletedPresentsLocked();
          size_t idx = (size_t)(submitted_pseq % kMailboxSlots);
          in_flight_external_[idx].alloc = std::move(ext_alloc);
          in_flight_external_[idx].done_seq = submitted_pseq;
        } else if (slot >= 0 && slot < (int)kMailboxSlots) {
          mailbox_slot_present_seq_[slot] = submitted_pseq;
        }
      }
      mailbox_presenting_slot_ = -1;
      mailbox_presenting_external_alloc_ = nullptr;
      if (presented)
        mailbox_presented_count_.fetch_add(1, std::memory_order_relaxed);
    }
    mailbox_done_cv_.notify_all();
  }
}

bool
Presenter::changeLayerProperties(
    WMTPixelFormat format, WMTColorSpace colorspace, double width, double height, uint8_t sample_count
) {
  bool size_changed = layer_props_.drawable_width != width || layer_props_.drawable_height != height;
  bool should_invalidated = colorspace_ != colorspace;
  should_invalidated |= source_format_ != format;
  source_format_ = format;
  should_invalidated |= sample_count_ != sample_count;
  sample_count_ = sample_count;
  layer_props_.pixel_format = Forget_sRGB(format);
  layer_props_.drawable_height = height;
  layer_props_.drawable_width = width;
  colorspace_ = colorspace;
  if (should_invalidated || (async_mailbox_configured_ && size_changed))
    pso_valid.clear(); // defer changes (and safely rebuild mailbox ring if enabled)
  else if (size_changed)
    layer_.setProps(layer_props_);
  return should_invalidated;
}

bool
Presenter::changeLayerColorSpace(WMTColorSpace colorspace) {
  bool should_invalidated = colorspace_ != colorspace;
  colorspace_ = colorspace;
  if (should_invalidated)
    pso_valid.clear();
  return should_invalidated;
}

void
Presenter::changeHDRMetadata(const WMTHDRMetadata *metadata) {
  if (metadata) {
    has_hdr_metadata_ = true;
    hdr_metadata_ = *metadata;
    pso_valid.clear();
  } else {
    if (has_hdr_metadata_) {
      has_hdr_metadata_ = false;
      pso_valid.clear();
    }
  }
}

void
Presenter::changeGammaRamp(const DXMTGammaRamp *gamma_ramp) {
  if (!gamma_ramp && gamma_version_ != 0) {
    gamma_version_ = 0;
    pso_valid.clear();
    return;
  }
  if (gamma_ramp && gamma_version_ != gamma_ramp->version) {
    gamma_version_ = gamma_ramp->version;
    for (uint32_t i = 0; i < DXMT_GAMMA_CP_COUNT; i++) {
      gamma_lut_rgba_[i * 4 + 0] = std::clamp(gamma_ramp->red[i], 0.f, 1.f);
      gamma_lut_rgba_[i * 4 + 1] = std::clamp(gamma_ramp->green[i], 0.f, 1.f);
      gamma_lut_rgba_[i * 4 + 2] = std::clamp(gamma_ramp->blue[i], 0.f, 1.f);
      gamma_lut_rgba_[i * 4 + 3] = 1.0f;
    }
    gamma_lut_texture_.replaceRegion(
          {0, 0, 0}, {DXMT_GAMMA_CP_COUNT, 1, 1}, 0, 0,
          gamma_lut_rgba_.data(),
          DXMT_GAMMA_CP_COUNT * sizeof(float) * 4,
          0);
    pso_valid.clear();
  }
}

Presenter::PresentState
Presenter::synchronizeLayerProperties() {
  uint64_t display_setting_version = 0;

  WMTQueryDisplaySettingForLayer(
      layer_.handle, &display_setting_version, &display_colorspace_, &display_hdr_metadata_, &display_edr_value_
  );

  if (display_setting_version != display_setting_version_) {
    display_setting_version_ = display_setting_version;
    pso_valid.clear();
  }

  auto final_colorspace = display_setting_version_ > 0 ? display_colorspace_ : colorspace_;
  auto is_hdr = WMT_COLORSPACE_IS_HDR(final_colorspace);
  auto hdr_metadata = display_setting_version_ > 0 ? &display_hdr_metadata_
                      : has_hdr_metadata_          ? &hdr_metadata_
                                                   : nullptr;
  if (unlikely(!pso_valid.test_and_set())) {
    frame_presented_.wait(frame_requested_);
    drainMailbox();
    // FineWine: HDR is always tone-mapped to the screen's current headroom, with or without
    // metadata from the game (without it, the peak the game was told the screen has is used).
    buildRenderPipelineState(final_colorspace == WMTColorSpaceHDR_PQ, is_hdr, sample_count_ > 1, gamma_version_ != 0);
    layer_.setProps(layer_props_);
    layer_.setColorSpace(final_colorspace);
    if (async_mailbox_configured_) {
      startMailboxThreadIfNeeded();
      std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
      ensureMailboxResourcesLocked();
    }
  }

  DXMTPresentMetadata metadata;

  // FineWine: macOS shows PQ 100 nits (and 1.0 in an extended linear layer) at the screen's
  // SDR white, and can go as high as its current EDR headroom; anything above that is clipped.
  // Upstream scaled the whole picture by current/potential headroom instead (a quarter of the
  // brightness at typical settings: paper white at 50 nits, a dim and washed-out picture).
  // Now the picture keeps its levels and only highlights above the current headroom are
  // tone-mapped, from the peak the game was told about (DXGI output MaxLuminance, potential
  // headroom x 100 nits) or the peak its HDR10 metadata gives.
  double headroom = std::max<double>(display_edr_value_.maximum_edr_color_component_value, 1.0);
  double potential = std::max<double>(display_edr_value_.maximum_potential_edr_color_component_value, 1.0);
  metadata.edr_scale = 1.0;
  metadata.max_display_luminance = headroom * 100;
  metadata.max_content_luminance = potential * 100;

  if (is_hdr && hdr_metadata) {
    uint32_t peak = std::max<uint32_t>(
        {hdr_metadata->max_content_light_level, hdr_metadata->max_mastering_luminance}
    );
    if (peak)
      metadata.max_content_luminance = std::min<uint32_t>(peak, 10000);
  }

  // scRGB 1.0 is 80 nits on Windows; 1.0 in the layer is the 100-nit reference white.
  if (final_colorspace == WMTColorSpaceHDR_scRGB)
    metadata.edr_scale *= 0.8;

  return {metadata, ++frame_requested_, this};
}

bool
Presenter::tryEnqueueZeroCopyMailbox(
    WMT::Texture backbuffer, bool allow_mailbox,
    Rc<TextureAllocation> &backbuffer_alloc, MailboxTicket &out_ticket
) {
  out_ticket.slot = -1;
  out_ticket.seq = 0;
  out_ticket.external_alloc = nullptr;
  bool direct_compatible = !current_pso_is_hdr_ &&
                           !current_pso_gamma_enabled_ &&
                           sample_count_ == 1 &&
                           !Is_sRGBVariant(source_format_) &&
                           backbuffer.width() == (uint64_t)layer_props_.drawable_width &&
                           backbuffer.height() == (uint64_t)layer_props_.drawable_height &&
                           backbuffer.pixelFormat() == layer_props_.pixel_format;
  if (!allow_mailbox || !async_mailbox_configured_ || !backbuffer_alloc || !direct_compatible ||
      !mailbox_ready_.load(std::memory_order_acquire))
    return false;
  uint64_t seq = 0;
  {
    std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
    if (!mailbox_stop_ &&
        pending_main_external_count_ < kMaxPendingMainExternal &&
        mailbox_width_ == (uint64_t)layer_props_.drawable_width &&
        mailbox_height_ == (uint64_t)layer_props_.drawable_height &&
        mailbox_format_ == layer_props_.pixel_format) {
      for (auto &p : pending_main_external_) {
        if (!p.alloc) {
          seq = ++mailbox_next_seq_;
          p.alloc = backbuffer_alloc;
          p.seq = seq;
          pending_main_external_count_++;
          break;
        }
      }
    }
  }
  if (seq == 0)
    return false;
  out_ticket.slot = kZeroCopyExternalSlot;
  out_ticket.seq = seq;
  out_ticket.external_alloc = std::move(backbuffer_alloc);
  mailbox_zerocopy_count_.fetch_add(1, std::memory_order_relaxed);
  if (present_trace_ && !mailbox_logged_zerocopy_) {
    mailbox_logged_zerocopy_ = true;
    std::fprintf(
        stderr,
        "[dxmt-present] Zero-copy multi-buffer mailbox active: %llux%llu fmt=%u (0 main-queue copy)\n",
        (unsigned long long)backbuffer.width(), (unsigned long long)backbuffer.height(),
        (unsigned)backbuffer.pixelFormat()
    );
    std::fflush(stderr);
  }
  return true;
}

void
Presenter::ensureMailboxSlotResident(int slot, ResidencySetManager *mgr) {
  if (!mgr || !mgr->enabled() || slot < 0 || slot >= (int)kMailboxSlots)
    return;
  if (!mailbox_textures_[slot])
    return;
  mgr->ensureResourceResident(mailbox_resident_tokens_[slot], mailbox_textures_[slot]);
}

void
Presenter::ensureGammaLutResident(ResidencySetManager *mgr) {
  if (!mgr || !mgr->enabled() || !gamma_lut_texture_)
    return;
  mgr->ensureResourceResident(gamma_lut_resident_token_, gamma_lut_texture_);
}

bool
Presenter::tryAcquireMailboxFastCopy(
    WMT::Texture backbuffer, bool allow_mailbox,
    WMT::Texture &out_texture, MailboxTicket &out_ticket
) {
  out_texture = WMT::Texture{NULL_OBJECT_HANDLE};
  out_ticket.slot = -1;
  out_ticket.seq = 0;
  out_ticket.external_alloc = nullptr;
  bool direct_compatible = !current_pso_is_hdr_ &&
                           !current_pso_gamma_enabled_ &&
                           sample_count_ == 1 &&
                           !Is_sRGBVariant(source_format_) &&
                           backbuffer.width() == (uint64_t)layer_props_.drawable_width &&
                           backbuffer.height() == (uint64_t)layer_props_.drawable_height &&
                           backbuffer.pixelFormat() == layer_props_.pixel_format;
  if (!mailbox_fast_copy_ || !allow_mailbox || !async_mailbox_configured_ || !direct_compatible ||
      !mailbox_ready_.load(std::memory_order_acquire))
    return false;
  int slot = -1;
  uint64_t seq = 0;
  if (!acquireMailboxSlot(out_texture, slot, seq))
    return false;
  out_ticket.slot = slot;
  out_ticket.seq = seq;
  return true;
}

bool
Presenter::acquireM4DirectPresent(WMT::Texture src, M4DirectPresentInfo &out) {
  out = {};
  if (!src.handle)
    return false;
  auto drawable = layer_.nextDrawable();
  if (!drawable.handle)
    return false;
  auto target = drawable.texture();
  if (!target.handle)
    return false;
  bool direct_compatible = !current_pso_is_hdr_ &&
                           !current_pso_gamma_enabled_ &&
                           sample_count_ == 1 &&
                           !Is_sRGBVariant(source_format_) &&
                           src.width() == (uint64_t)layer_props_.drawable_width &&
                           src.height() == (uint64_t)layer_props_.drawable_height &&
                           src.pixelFormat() == layer_props_.pixel_format;
  out.drawable = drawable;
  out.target_texture = target;
  out.gamma_lut = gamma_lut_texture_;
  out.width = layer_props_.drawable_width;
  out.height = layer_props_.drawable_height;
  out.fast_copy = mailbox_fast_copy_ && direct_compatible && !layer_props_.framebuffer_only;
  if (!out.fast_copy) {
    out.pso = (src.width() == (uint64_t)out.width && src.height() == (uint64_t)out.height)
                  ? present_blit_
                  : present_scale_;
    if (!out.pso.handle)
      return false;
  }
  return true;
}

bool
Presenter::tryAcquireMailboxRenderTarget(
    WMT::Texture src, bool allow_mailbox, M4DirectPresentInfo &out, MailboxTicket &out_ticket
) {
  out = {};
  out_ticket = {};
  if (!src.handle || !allow_mailbox || !async_mailbox_configured_ ||
      !mailbox_ready_.load(std::memory_order_acquire))
    return false;
  double width = layer_props_.drawable_width;
  double height = layer_props_.drawable_height;
  WMT::RenderPipelineState pso =
      (src.width() == (uint64_t)width && src.height() == (uint64_t)height)
          ? present_blit_
          : present_scale_;
  if (!pso.handle)
    return false;
  WMT::Texture mb_tex{NULL_OBJECT_HANDLE};
  int slot = -1;
  uint64_t seq = 0;
  if (!acquireMailboxSlot(mb_tex, slot, seq))
    return false;
  out.target_texture = mb_tex;
  out.gamma_lut = gamma_lut_texture_;
  out.pso = pso;
  out.width = width;
  out.height = height;
  out.fast_copy = false;
  out_ticket.slot = slot;
  out_ticket.seq = seq;
  return true;
}

WMT::MetalDrawable
Presenter::encodeCommands(
    WMT::CommandBuffer cmdbuf, WMT::Texture backbuffer, DXMTPresentMetadata metadata,
    std::function<void(WMT::RenderCommandEncoder)> &&wait_fences,
    std::function<void(WMT::RenderCommandEncoder)> &&update_fences,
    bool allow_mailbox,
    MailboxTicket *out_ticket,
    std::function<void(WMT::BlitCommandEncoder)> &&blit_wait_fences,
    std::function<void(WMT::BlitCommandEncoder)> &&blit_update_fences,
    Rc<TextureAllocation> backbuffer_alloc
) {
  if (out_ticket) {
    out_ticket->slot = -1;
    out_ticket->seq = 0;
    out_ticket->external_alloc = nullptr;
  }

  bool direct_compatible = !current_pso_is_hdr_ &&
                           !current_pso_gamma_enabled_ &&
                           sample_count_ == 1 &&
                           !Is_sRGBVariant(source_format_) &&
                           backbuffer.width() == (uint64_t)layer_props_.drawable_width &&
                           backbuffer.height() == (uint64_t)layer_props_.drawable_height &&
                           backbuffer.pixelFormat() == layer_props_.pixel_format;

  // Stage 2 Zero-Copy Mailbox Fast Path:
  // Publish the multi-buffered SwapChain TextureAllocation directly to present_queue_ with 0 main-queue copy.
  if (allow_mailbox && async_mailbox_configured_ && out_ticket && backbuffer_alloc && direct_compatible &&
      mailbox_ready_.load(std::memory_order_acquire)) {
    uint64_t seq = 0;
    {
      std::lock_guard<dxmt::mutex> lock(mailbox_mutex_);
      if (!mailbox_stop_ &&
          pending_main_external_count_ < kMaxPendingMainExternal &&
          mailbox_width_ == (uint64_t)layer_props_.drawable_width &&
          mailbox_height_ == (uint64_t)layer_props_.drawable_height &&
          mailbox_format_ == layer_props_.pixel_format) {
        for (auto &p : pending_main_external_) {
          if (!p.alloc) {
            seq = ++mailbox_next_seq_;
            p.alloc = backbuffer_alloc;
            p.seq = seq;
            pending_main_external_count_++;
            break;
          }
        }
      }
    }
    if (seq > 0) {
      out_ticket->slot = kZeroCopyExternalSlot;
      out_ticket->seq = seq;
      out_ticket->external_alloc = std::move(backbuffer_alloc);
      mailbox_zerocopy_count_.fetch_add(1, std::memory_order_relaxed);
      if (present_trace_ && !mailbox_logged_zerocopy_) {
        mailbox_logged_zerocopy_ = true;
        std::fprintf(
            stderr,
            "[dxmt-present] Zero-copy multi-buffer mailbox active: %llux%llu fmt=%u (0 main-queue copy)\n",
            (unsigned long long)backbuffer.width(), (unsigned long long)backbuffer.height(),
            (unsigned)backbuffer.pixelFormat()
        );
        std::fflush(stderr);
      }
      return WMT::MetalDrawable{NULL_OBJECT_HANDLE};
    }
  }

  WMT::Texture target_texture{NULL_OBJECT_HANDLE};
  WMT::MetalDrawable drawable{NULL_OBJECT_HANDLE};
  int chosen_slot = -1;
  uint64_t chosen_seq = 0;

  if (allow_mailbox && async_mailbox_configured_ && out_ticket && mailbox_ready_.load(std::memory_order_acquire)) {
    acquireMailboxSlot(target_texture, chosen_slot, chosen_seq);
  }

  if (!target_texture.handle) {
    drawable = layer_.nextDrawable();
    target_texture = drawable.texture();
    chosen_slot = -1;
  }

  bool can_fast_copy = mailbox_fast_copy_ &&
                       blit_wait_fences && blit_update_fences &&
                       direct_compatible &&
                       (chosen_slot >= 0 || !layer_props_.framebuffer_only);

  if (can_fast_copy) {
    auto blit = cmdbuf.blitCommandEncoder();
    blit_wait_fences(blit);
    struct wmtcmd_blit_copy_texture copy_cmd = {};
    copy_cmd.type = WMTBlitCommandCopyTexture;
    copy_cmd.next.set(nullptr);
    copy_cmd.src = backbuffer.handle;
    copy_cmd.dst = target_texture.handle;
    MTLBlitCommandEncoder_encodeCommands(blit.handle, (const struct wmtcmd_base *)&copy_cmd);
    blit_update_fences(blit);
    blit.endEncoding();
  } else {
    WMTRenderPassInfo info;
    WMT::InitializeRenderPassInfo(info);
    info.colors[0].load_action = WMTLoadActionDontCare;
    info.colors[0].store_action = WMTStoreActionStore;
    info.colors[0].texture = target_texture;
    auto encoder = cmdbuf.renderCommandEncoder(info);
    wait_fences(encoder);
    encoder.setFragmentTexture(backbuffer, 0);
    encoder.setFragmentTexture(gamma_lut_texture_, 1);

    double width = layer_props_.drawable_width;
    double height = layer_props_.drawable_height;

    encoder.setFragmentBytes(&metadata, sizeof(metadata), 0);
    if (backbuffer.width() == (uint64_t)width && backbuffer.height() == (uint64_t)height) {
      encoder.setRenderPipelineState(present_blit_);
    } else {
      encoder.setRenderPipelineState(present_scale_);
    }
    encoder.setViewport({0, 0, width, height, 0, 1});
    encoder.drawPrimitives(WMTPrimitiveTypeTriangle, 0, 3);
    update_fences(encoder);
    encoder.endEncoding();
  }

  if (chosen_slot >= 0) {
    out_ticket->slot = chosen_slot;
    out_ticket->seq = chosen_seq;
    return WMT::MetalDrawable{NULL_OBJECT_HANDLE};
  }

  return drawable;
}

void
Presenter::buildRenderPipelineState(bool is_pq, bool with_hdr_metadata, bool is_ms, bool gamma_enable) {
  auto pool = WMT::MakeAutoreleasePool();

  auto library = lib_.getLibrary();

  uint32_t true_data = true, false_data = false;
  WMTFunctionConstant constants[6];
  constants[0].data.set(&true_data);
  constants[0].type = WMTDataTypeBool;
  constants[0].index = kPresentFCIndex_BackbufferSizeMatched;
  constants[1].data.set(is_pq ? &true_data : &false_data);
  constants[1].type = WMTDataTypeBool;
  constants[1].index = kPresentFCIndex_HDRPQ;
  constants[2].data.set(with_hdr_metadata ? &true_data : &false_data);
  constants[2].type = WMTDataTypeBool;
  constants[2].index = kPresentFCIndex_WithHDRMetadata;
  constants[3].data.set(Is_sRGBVariant(source_format_) ? &true_data : &false_data);
  constants[3].type = WMTDataTypeBool;
  constants[3].index = kPresentFCIndex_BackbufferIsSRGB;
  constants[4].data.set(is_ms ? &true_data : &false_data);
  constants[4].type = WMTDataTypeBool;
  constants[4].index = kPresentFCIndex_BackbufferIsMS;
  constants[5].data.set(gamma_enable ? &true_data : &false_data);
  constants[5].type  = WMTDataTypeBool;
  constants[5].index = kPresentFCIndex_GammaEnabled;

  WMT::Reference<WMT::Error> error;
  auto vs_present_quad = library.newFunction("vs_present_quad");
  auto fs_present_quad = library.newFunctionWithConstants("fs_present_quad", constants, std::size(constants), error);

  constants[0].data.set(&false_data);
  auto fs_present_quad_scaled =
      library.newFunctionWithConstants("fs_present_quad", constants, std::size(constants), error);
  {
    WMTRenderPipelineInfo present_pipeline;
    WMT::InitializeRenderPipelineInfo(present_pipeline);
    present_pipeline.colors[0].pixel_format = layer_props_.pixel_format;
    present_pipeline.vertex_function = vs_present_quad;
    present_pipeline.fragment_function = fs_present_quad;
    present_blit_ = device_.newRenderPipelineState(present_pipeline, error);
    present_pipeline.fragment_function = fs_present_quad_scaled;
    present_scale_ = device_.newRenderPipelineState(present_pipeline, error);
  }
  current_pso_is_hdr_ = is_pq || with_hdr_metadata;
  current_pso_gamma_enabled_ = gamma_enable;
}

} // namespace dxmt