/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * Malt DXMT Adaptive ProMotion / Multi-Mode Frame Pacer
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <string>

namespace dxmt {

enum class PresentPolicyMode : uint32_t {
  Competitive = 0, // Lowest latency: d2 + zero-copy async mailbox, uncapped
  Throughput = 1,  // High 3D throughput: d3 + adaptive direct (heavy) / mailbox (light)
  Paced = 2,       // Smooth ProMotion 120Hz integer-divider pacing with hysteresis
  Legacy = 3,      // Classic DXMT switch behavior
};

inline PresentPolicyMode
ParsePresentPolicyMode(const std::string &raw, bool async_mailbox_opt, int max_drawables_opt) {
  std::string s;
  s.reserve(raw.size());
  for (unsigned char c : raw)
    s.push_back((char)std::tolower(c));
  if (s == "competitive" || s == "comp" || s == "lowlatency")
    return PresentPolicyMode::Competitive;
  if (s == "throughput" || s == "highframerate" || s == "highfps" || s == "3a")
    return PresentPolicyMode::Throughput;
  if (s == "paced" || s == "smooth" || s == "promotion" || s == "vrr")
    return PresentPolicyMode::Paced;
  if (s == "legacy" || s == "classic")
    return PresentPolicyMode::Legacy;
  // Backward-compatible inference from existing Malt 0001 config flags.
  if (async_mailbox_opt) {
    if (max_drawables_opt == 3)
      return PresentPolicyMode::Throughput;
    return PresentPolicyMode::Competitive;
  }
  return PresentPolicyMode::Legacy;
}

inline const char *
PresentPolicyModeName(PresentPolicyMode mode) {
  switch (mode) {
  case PresentPolicyMode::Competitive: return "competitive";
  case PresentPolicyMode::Throughput: return "throughput";
  case PresentPolicyMode::Paced: return "paced";
  case PresentPolicyMode::Legacy: return "legacy";
  }
  return "legacy";
}

struct PresentDecision {
  bool allow_mailbox = false;
  double after_minimum_duration_s = 0.0;
  double soft_cap_interval_s = 0.0;
  uint32_t active_divider = 0;
  double p95_gpu_ms = 0.0;
  double ewma_gpu_ms = 0.0;
};

class AdaptiveFramePacer {
public:
  explicit AdaptiveFramePacer(PresentPolicyMode mode = PresentPolicyMode::Competitive) :
      mode_(mode) {}

  PresentPolicyMode
  mode() const {
    return mode_;
  }

  void
  setMode(PresentPolicyMode mode) {
    mode_ = mode;
  }

  void
  recordGpuDurationNs(uint64_t gpu_ns) {
    if (gpu_ns == 0 || gpu_ns > 500'000'000ull)
      return;
    double ms = (double)gpu_ns / 1e6;
    window_[window_pos_] = ms;
    window_pos_ = (window_pos_ + 1) % kWindowSize;
    if (window_count_ < kWindowSize)
      window_count_++;
    if (ewma_gpu_ms_ <= 0.0)
      ewma_gpu_ms_ = ms;
    else
      ewma_gpu_ms_ = ewma_gpu_ms_ * 0.85 + ms * 0.15;
  }

  double
  p95GpuMs() const {
    if (window_count_ == 0)
      return ewma_gpu_ms_;
    std::array<double, kWindowSize> sorted;
    for (uint32_t i = 0; i < window_count_; i++)
      sorted[i] = window_[i];
    std::sort(sorted.begin(), sorted.begin() + window_count_);
    uint32_t idx = (window_count_ * 95) / 100;
    if (idx >= window_count_)
      idx = window_count_ - 1;
    return sorted[idx];
  }

  double
  ewmaGpuMs() const {
    return ewma_gpu_ms_;
  }

  // Computes Metal afterMinimumDuration with Apple-recommended phase margin so minor scheduling
  // jitter never misses the intended VSync interval (eliminates exact 1/120 = 0.008333s quantization slips).
  static double
  phaseAlignedDuration(uint32_t divider, double refresh_hz) {
    if (divider == 0 || refresh_hz <= 1.0)
      return 0.0;
    double period = 1.0 / refresh_hz;
    // Quarter-VSync safety lead (e.g., 2.08ms at 120Hz -> 6.25ms for 120Hz, 14.58ms for 60Hz, 22.92ms for 40Hz).
    double lead = std::min(period * 0.25, 0.0025);
    double target = (double)divider * period - lead;
    return target > 0.001 ? target : (double)divider * period * 0.75;
  }

  PresentDecision
  decide(
      uint32_t effective_sync,
      double refresh_hz,
      int preferred_max_fps,
      bool mailbox_configured
  ) {
    PresentDecision out{};
    out.p95_gpu_ms = p95GpuMs();
    out.ewma_gpu_ms = ewma_gpu_ms_;

    if (refresh_hz <= 1.0 || refresh_hz > 1000.0)
      refresh_hz = 120.0;
    const double period_ms = 1000.0 / refresh_hz;
    const double fps_cap_dur =
        preferred_max_fps > 0 ? std::max(0.0, (1.0 / (double)preferred_max_fps) - 0.0005) : 0.0;

    switch (mode_) {
    case PresentPolicyMode::Competitive: {
      // Decouple async mailbox from soft FPS caps; only drop to direct when explicit VSync is requested.
      double sync_dur = effective_sync > 0 ? phaseAlignedDuration(effective_sync, refresh_hz) : 0.0;
      if (mailbox_configured && sync_dur == 0.0) {
        out.allow_mailbox = true;
        out.after_minimum_duration_s = 0.0;
        out.soft_cap_interval_s = fps_cap_dur;
      } else {
        out.after_minimum_duration_s = std::max(sync_dur, fps_cap_dur);
        out.allow_mailbox = false;
      }
      out.active_divider = effective_sync;
      return out;
    }

    case PresentPolicyMode::Throughput: {
      // Heavy 3D -> Direct Zero-Copy Present (avoids extra copy & d2 phase penalty on GPU-bound workloads).
      // Light/high-FPS -> Zero-Copy Async Mailbox (prevents nextDrawable() stalling encode thread).
      double sync_dur = effective_sync > 0 ? phaseAlignedDuration(effective_sync, refresh_hz) : 0.0;
      out.active_divider = effective_sync;

      if (!mailbox_configured || sync_dur > 0.0) {
        out.after_minimum_duration_s = std::max(sync_dur, fps_cap_dur);
        out.allow_mailbox = false;
        return out;
      }

      out.after_minimum_duration_s = 0.0;
      out.soft_cap_interval_s = fps_cap_dur;

      // Hysteresis thresholds relative to refresh period:
      // Switch to Direct when GPU work approaches/exceeds 90% of a refresh cycle (e.g. >7.5ms at 120Hz);
      // Switch to Mailbox when GPU work drops comfortably below 60% of a refresh cycle (e.g. <5.0ms at 120Hz).
      const double heavy_thresh_ms = period_ms * 0.90;
      const double light_thresh_ms = period_ms * 0.60;
      double metric_ms = window_count_ >= 4 ? out.p95_gpu_ms : out.ewma_gpu_ms;

      if (window_count_ >= 4) {
        if (throughput_use_mailbox_) {
          if (metric_ms > heavy_thresh_ms) {
            if (++throughput_switch_streak_ >= 4) {
              throughput_use_mailbox_ = false;
              throughput_switch_streak_ = 0;
            }
          } else {
            throughput_switch_streak_ = 0;
          }
        } else {
          if (metric_ms < light_thresh_ms) {
            if (++throughput_switch_streak_ >= 8) {
              throughput_use_mailbox_ = true;
              throughput_switch_streak_ = 0;
            }
          } else {
            throughput_switch_streak_ = 0;
          }
        }
      }
      out.allow_mailbox = throughput_use_mailbox_;
      return out;
    }

    case PresentPolicyMode::Paced: {
      // Adaptive ProMotion integer-divider pacing with hysteresis.
      const uint32_t max_div = refresh_hz >= 90.0 ? 4u : 2u;
      const uint32_t min_div = std::clamp(effective_sync > 0 ? effective_sync : 1u, 1u, max_div);
      if (paced_divider_ < min_div)
        paced_divider_ = min_div;
      if (paced_divider_ > max_div)
        paced_divider_ = max_div;

      if (window_count_ >= 8) {
        double p95 = out.p95_gpu_ms;
        // Step down (increase divider) promptly when GPU approaches current quantized budget.
        if (paced_divider_ < max_div && p95 > (double)paced_divider_ * period_ms - 0.8) {
          paced_down_streak_ = 0;
          if (++paced_up_streak_ >= 8) {
            paced_divider_++;
            paced_up_streak_ = 0;
          }
        } else {
          paced_up_streak_ = 0;
          // Step up (decrease divider) conservatively with 2.0ms hysteresis margin.
          if (paced_divider_ > min_div && p95 < (double)(paced_divider_ - 1) * period_ms - 2.0) {
            if (++paced_down_streak_ >= 24) {
              paced_divider_--;
              paced_down_streak_ = 0;
            }
          } else {
            paced_down_streak_ = 0;
          }
        }
      }
      out.active_divider = paced_divider_;
      out.after_minimum_duration_s = std::max(phaseAlignedDuration(paced_divider_, refresh_hz), fps_cap_dur);
      out.allow_mailbox = false;
      return out;
    }

    case PresentPolicyMode::Legacy:
    default: {
      double sync_dur = effective_sync > 0 ? phaseAlignedDuration(effective_sync, refresh_hz) : 0.0;
      out.after_minimum_duration_s = std::max(sync_dur, fps_cap_dur);
      out.allow_mailbox = mailbox_configured && (out.after_minimum_duration_s == 0.0);
      out.active_divider = effective_sync;
      return out;
    }
    }
  }

private:
  static constexpr uint32_t kWindowSize = 32;

  PresentPolicyMode mode_;
  std::array<double, kWindowSize> window_ = {};
  uint32_t window_pos_ = 0;
  uint32_t window_count_ = 0;
  double ewma_gpu_ms_ = 0.0;

  // Throughput mode starts in Mailbox to avoid 16-frame cold-start Direct stalls on light workloads;
  // switches to Direct within 4 completed frames once heavy GPU load is detected.
  bool throughput_use_mailbox_ = true;
  uint32_t throughput_switch_streak_ = 0;

  // Paced mode integer divider state.
  uint32_t paced_divider_ = 1;
  uint32_t paced_up_streak_ = 0;
  uint32_t paced_down_streak_ = 0;
};

} // namespace dxmt
