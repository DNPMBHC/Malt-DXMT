#include "d3d11_swapchain.hpp"
#include "com/com_guid.hpp"
#include "config/config.hpp"
#include "d3d11_private.h"
#include "dxgi_interfaces.h"
#include "dxgi_object.hpp"
#include "dxgi_output.hpp"
#include "d3d11_context.hpp"
#include "dxmt_context.hpp"
#include "dxmt_hud_state.hpp"
#include "dxmt_pacer.hpp"
#include "dxmt_statistics.hpp"
#include "dxmt_presenter.hpp"
#include "log/log.hpp"
#include "d3d11_resource.hpp"
#include "d3d11_device.hpp"
#include "util_cpu_fence.hpp"
#include "util_env.hpp"
#include "util_string.hpp"
#include "util_win32_compat.h"
#include "util_hotpatch.h"
#include "wsi_monitor.hpp"
#include "wsi_platform_win32.hpp"
#include "wsi_window.hpp"
#include "dxmt_info.hpp"
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <format>
#include <thread>
#include <vector>

/**
Ref: https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_3/nf-dxgi1_3-idxgiswapchain2-setmaximumframelatency
This value is 1 by default.
*/
constexpr size_t kSwapchainLatency = 1;

namespace dxmt {

WMTPixelFormat ConvertSwapChainFormat(DXGI_FORMAT format) {
  switch (format) {
  case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
  case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    return WMTPixelFormatBGRA8Unorm_sRGB;
  case DXGI_FORMAT_B8G8R8A8_UNORM:
  case DXGI_FORMAT_R8G8B8A8_UNORM:
    return WMTPixelFormatBGRA8Unorm;
  case DXGI_FORMAT_R10G10B10A2_UNORM:
    return WMTPixelFormatRGB10A2Unorm;
  case DXGI_FORMAT_R16G16B16A16_FLOAT:
    return WMTPixelFormatRGBA16Float;
  default:
    return WMTPixelFormatInvalid;
  }
}

WMTColorSpace ConvertColorSpace(DXGI_COLOR_SPACE_TYPE color_space, bool hdr) {
  switch (color_space) {
  case DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709:
    return WMTColorSpaceSRGB;
  case DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709:
    return hdr ? WMTColorSpaceHDR_scRGB : WMTColorSpaceSRGBLinear;
  case DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020:
    return WMTColorSpaceHDR_PQ;
  case DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P2020:
    return WMTColorSpaceBT2020;
  default:
    return WMTColorSpaceInvalid;
  }
}

/**
 FIXME: duplicated implementation in dxgi_output.cpp
*/
uint32_t
GetMonitorFormatBpp(DXGI_FORMAT Format) {
  switch (Format) {
  case DXGI_FORMAT_R8G8B8A8_UNORM:
  case DXGI_FORMAT_B8G8R8A8_UNORM:
  case DXGI_FORMAT_B8G8R8X8_UNORM:
  case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
  case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
  case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
  case DXGI_FORMAT_R10G10B10A2_UNORM:
  case DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM:
    return 32;

  case DXGI_FORMAT_R16G16B16A16_FLOAT:
    return 64;

  default:
    Logger::warn(str::format("GetMonitorFormatBpp: Unknown format: ", Format));
    return 32;
  }
}

class ModeSetGuard {
  std::atomic_flag in_progress_;
public:
  class ModeSetInProgress {
    ModeSetGuard &guard_;
    bool protected_;

  public:
    ModeSetInProgress(ModeSetGuard &guard) : guard_(guard) {
      protected_ = guard_.in_progress_.test_and_set();
    }
    ~ModeSetInProgress() {
      if (!protected_) {
        guard_.in_progress_.clear();
      }
    }
    operator bool() {
      return protected_;
    }
  };
};

template <bool EnableMetalFX>
class MTLD3D11SwapChain final : public MTLDXGISubObject<IDXGISwapChain4, MTLD3D11Device> {
public:
  MTLD3D11SwapChain(
      IDXGIFactory1 *pFactory, MTLD3D11Device *pDevice, IMTLDXGIDevice *pDXGIDevice,
       HWND hWnd, const DXGI_SWAP_CHAIN_DESC1 *pDesc,
      const DXGI_SWAP_CHAIN_FULLSCREEN_DESC *pFullscreenDesc
  ) :
      MTLDXGISubObject(pDevice),
      factory_(pFactory),
      dxgi_device_(pDXGIDevice),
      presentation_count_(0),
      desc_(*pDesc),
      device_context_(pDevice->GetImmediateContextPrivate()),
      hWnd(hWnd),
      monitor_(wsi::getWindowMonitor(hWnd)),
      hud(WMT::DeveloperHUDProperties::instance()) {

    native_view_ = WMT::CreateMetalViewFromHWND((intptr_t)hWnd, pDevice->GetMTLDevice(), layer_weak_);

    if (!native_view_) {
      ERR("Failed to create metal view, it seems like your Wine has no exported symbols needed by DXMT.");
      abort();
    }

    if constexpr (EnableMetalFX) {
      /* FineWine: with DXMT_METALFX_SPATIAL_SWAPCHAIN=1 the picture is upscaled by a fixed
       * factor, as before. Otherwise the factor is whatever brings the back buffer to the
       * size of the window in display pixels, worked out in ChooseUpscaledSize(). */
      fx_fixed_ = env::getEnvVar("DXMT_METALFX_SPATIAL_SWAPCHAIN") == "1";
      if (fx_fixed_)
        scale_factor = std::max(Config::getInstance().getOption<float>("d3d11.metalSpatialUpscaleFactor", 2), 1.0f);
    }

    presenter = Rc(new Presenter(pDevice->GetMTLDevice(), layer_weak_,
                                 pDevice->GetDXMTDevice().queue().cmd_library,
                                 scale_factor, desc_.SampleDesc.Count));
    pacer_.setMode(presenter->policyMode());

    frame_latency_.store(kSwapchainLatency, std::memory_order_release);
    present_semaphore_ = CreateSemaphore(nullptr, kSwapchainLatency,
                                         DXGI_MAX_SWAP_CHAIN_BUFFERS, nullptr);

    // without this flag, there is still a DXGIDevice level of frame latency control
    if (desc_.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) {
      frame_latency_fence_ = std::make_unique<CpuFence>();
    }

    if (desc_.Width == 0 || desc_.Height == 0) {
      wsi::getWindowSize(hWnd, &desc_.Width, &desc_.Height);
    }

    if (pFullscreenDesc) {
      fullscreen_desc_ = *pFullscreenDesc;
    } else {
      fullscreen_desc_.Windowed = true;
    }

    preferred_max_frame_rate =
        Config::getInstance().getOption<int>("d3d11.preferredMaxFrameRate", 0);
    int sync_opt = Config::getInstance().getOption<int>("dxgi.syncInterval", -1);
    if (sync_opt >= 0 && sync_opt <= 4)
      sync_interval_override_ = sync_opt;
    auto trace_env = env::getEnvVar("DXMT_PRESENT_TRACE");
    present_trace_ = !trace_env.empty() && trace_env[0] != '0';
    trace_last_time_ = std::chrono::steady_clock::now();
    wsi::WsiMode current_mode;
    if (wsi::getCurrentDisplayMode(monitor_, &current_mode) &&
        current_mode.refreshRate.denominator != 0 &&
        current_mode.refreshRate.numerator != 0) {
      init_refresh_rate_ = (double)current_mode.refreshRate.numerator /
                           (double)current_mode.refreshRate.denominator;
    }

    handle_alt_tab_ = Config::getInstance().getOption<bool>("dxgi.handleAltTab", false);
    if (present_trace_) {
      std::fprintf(
          stderr,
          "[dxmt-present] SwapChain init: %ux%u fmt=%u buf=%u swapEffect=%u flags=0x%x hz=%.2f mode=%s syncOverride=%d maxFPS=%d mailbox=%d\n",
          desc_.Width, desc_.Height, (unsigned)desc_.Format, desc_.BufferCount, (unsigned)desc_.SwapEffect,
          desc_.Flags, init_refresh_rate_, PresentPolicyModeName(pacer_.mode()),
          sync_interval_override_, preferred_max_frame_rate, (int)presenter->isAsyncMailboxConfigured()
      );
      std::fflush(stderr);
    }

    hud.initialize(GetVersionDescriptionText(device_->GetDirectXVersion(), device_->GetFeatureLevel()));

    backbuffer_desc_ = D3D11_TEXTURE2D_DESC1 {
      .Width = desc_.Width,
      .Height = desc_.Height,
      .MipLevels = 1,
      .ArraySize = 1,
      .Format = desc_.Format,
      .SampleDesc = desc_.SampleDesc,
      .Usage = D3D11_USAGE_DEFAULT,
      .BindFlags = D3D11_BIND_RENDER_TARGET,
      .CPUAccessFlags = {},
      .MiscFlags = {},
      .TextureLayout = {},
    };
    
    if (desc_.BufferUsage & DXGI_USAGE_SHADER_INPUT)
      backbuffer_desc_.BindFlags |= D3D11_BIND_SHADER_RESOURCE;
    if (desc_.BufferUsage & DXGI_USAGE_UNORDERED_ACCESS)
      backbuffer_desc_.BindFlags |= D3D11_BIND_UNORDERED_ACCESS;

    // FIXME: check HRESULT!
    ResizeBuffersBase(0, desc_.Width, desc_.Height, DXGI_FORMAT_UNKNOWN, desc_.Flags);
    if (!fullscreen_desc_.Windowed)
      EnterFullscreenMode(nullptr);
  };

  ~MTLD3D11SwapChain() {
    // Caller must ensure no concurrent Present/ResizeBuffers calls on this swapchain;
    // drain GPU work and mailbox before releasing backbuffer allocations and Metal view.
    device_context_->WaitUntilGPUIdle();
    if (presenter)
      presenter->shutdownMailbox();
    backbuffer_allocs_.clear();
    WMT::ReleaseMetalView(native_view_);
    native_view_ = {};
    CloseHandle(present_semaphore_);
  };

  HRESULT
  STDMETHODCALLTYPE
  QueryInterface(REFIID riid, void **ppvObject) final {
    if (ppvObject == nullptr)
      return E_POINTER;

    *ppvObject = nullptr;

    if (riid == __uuidof(IUnknown) || riid == __uuidof(IDXGIObject) ||
        riid == __uuidof(IDXGIDeviceSubObject) ||
        riid == __uuidof(IDXGISwapChain) || riid == __uuidof(IDXGISwapChain1) ||
        riid == __uuidof(IDXGISwapChain2) ||
        riid == __uuidof(IDXGISwapChain3) ||
        riid == __uuidof(IDXGISwapChain4)) {
      *ppvObject = ref(this);
      return S_OK;
    }

    if (logQueryInterfaceError(__uuidof(IDXGISwapChain1), riid)) {
      WARN("DXGISwapChain: Unknown interface query ", str::format(riid));
    }

    return E_NOINTERFACE;
  };

  HRESULT
  STDMETHODCALLTYPE
  GetParent(REFIID riid, void **parent) final {
    return factory_->QueryInterface(riid, parent);
  };

  DXMT_HOTPATCHABLE
  HRESULT
  STDMETHODCALLTYPE
  Present(UINT sync_interval, UINT flags) final {
    return PresentBase(sync_interval, flags, nullptr);
  };

  HRESULT
  STDMETHODCALLTYPE
  GetBuffer(UINT buffer_idx, REFIID riid, void **surface) final {
    if (buffer_idx == 0) {
      return backbuffer_->QueryInterface(riid, surface);
    } else {
      ERR("Non zero-index buffer is not supported");
      return DXGI_ERROR_UNSUPPORTED;
    }
  };

  DXMT_HOTPATCHABLE
  HRESULT
  STDMETHODCALLTYPE
  SetFullscreenState(BOOL Fullscreen, IDXGIOutput *pTarget) final {
    Com<IDXGIOutput1> target;

    if (pTarget) {
      DXGI_OUTPUT_DESC desc;

      pTarget->QueryInterface(IID_PPV_ARGS(&target));
      target->GetDesc(&desc);

      if (!fullscreen_desc_.Windowed && Fullscreen && monitor_ != desc.Monitor) {
        HRESULT hr = LeaveFullscreenMode();
        if (FAILED(hr))
          return hr;
      }
    }

    if (fullscreen_desc_.Windowed && Fullscreen)
      return EnterFullscreenMode(target.ptr());
    else if (!fullscreen_desc_.Windowed && !Fullscreen)
      return LeaveFullscreenMode();

    return S_OK;
  };

  HRESULT EnterFullscreenMode(IDXGIOutput1* pTarget) {
    ModeSetGuard::ModeSetInProgress modeset_inprogress(modeset_guard_);
    if (modeset_inprogress)
      return DXGI_STATUS_MODE_CHANGE_IN_PROGRESS;

    Com<IDXGIOutput1> output = pTarget;

    if (!wsi::isWindow(hWnd))
      return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
    
    if (output == nullptr) {
      if (FAILED(GetOutputFromMonitor(wsi::getWindowMonitor(hWnd), &output))) {
       ERR("DXGI: EnterFullscreenMode: Cannot query containing output");
        return E_FAIL;
      }
    }

    std::unique_lock<dxmt::mutex> lock(mutex_);

    DXGI_MODE_DESC1 preferred_display_mode = {
        desc_.Width,
        desc_.Height,
        fullscreen_desc_.RefreshRate,
        desc_.Format,
        DXGI_MODE_SCANLINE_ORDER_UNSPECIFIED,
        DXGI_MODE_SCALING_UNSPECIFIED
    };
    if (FAILED(ChangeDisplayMode(output.ptr(), &preferred_display_mode))) {
      ERR("DXGI: EnterFullscreenMode: Failed to change display mode");
      return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
    }

    // Update swap chain description
    fullscreen_desc_.Windowed = FALSE;
    
    // Move the window so that it covers the entire output
    bool modeSwitch = (desc_.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH) != 0u;

    DXGI_OUTPUT_DESC desc;
    output->GetDesc(&desc);

    monitor_ = desc.Monitor;
    target_  = std::move(output);

    lock = {};

    if (!wsi::enterFullscreenMode(desc.Monitor, hWnd, &window_state_, modeSwitch)) {
      ERR("DXGI: EnterFullscreenMode: Failed to enter fullscreen mode");
      return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
    }

    return S_OK;
  }
  
  
  HRESULT LeaveFullscreenMode() {
    ModeSetGuard::ModeSetInProgress modeset_inprogress(modeset_guard_);
    if (modeset_inprogress)
      return DXGI_STATUS_MODE_CHANGE_IN_PROGRESS;

    std::lock_guard<dxmt::mutex> lock(mutex_);

    if (FAILED(RestoreDisplayMode(monitor_)))
      WARN("DXGI: LeaveFullscreenMode: Failed to restore display mode");

    // Restore internal state
    fullscreen_desc_.Windowed = TRUE;
    target_  = nullptr;
    monitor_ = wsi::getWindowMonitor(hWnd);
    
    if (!wsi::isWindow(hWnd))
      return S_OK;
    
    if (!wsi::leaveFullscreenMode(hWnd, &window_state_, true)) {
      ERR("DXGI: LeaveFullscreenMode: Failed to exit fullscreen mode");
      return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
    }
    
    presenter->changeGammaRamp(nullptr);

    return S_OK;
  }

  HRESULT
  ChangeDisplayMode(IDXGIOutput1 *pOutput, DXGI_MODE_DESC1 *pDisplayMode) {
    if (!pOutput)
      return DXGI_ERROR_INVALID_CALL;

    // Find a mode that the output supports

    DXGI_MODE_DESC1 preferred_mode = *pDisplayMode;
    DXGI_MODE_DESC1 selected_mode = {};

    if (!(desc_.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH)) {
      preferred_mode.Width = 0;
      preferred_mode.Height = 0;
    }

    if (preferred_mode.Format == DXGI_FORMAT_UNKNOWN)
      preferred_mode.Format = desc_.Format;

    HRESULT hr = pOutput->FindClosestMatchingMode1(&preferred_mode, &selected_mode, nullptr);

    if (FAILED(hr)) {
      ERR("DXGI: Failed to query closest mode:"
          "\n"
          "  Format: ",
          preferred_mode.Format,
          "\n"
          "  Mode:   ",
          preferred_mode.Width, "x", preferred_mode.Height, "@",
          preferred_mode.RefreshRate.Numerator / std::max(preferred_mode.RefreshRate.Denominator, 1u));
      return hr;
    }

    if (!selected_mode.RefreshRate.Denominator)
      selected_mode.RefreshRate.Denominator = 1;

    DXGI_OUTPUT_DESC output_desc;
    pOutput->GetDesc(&output_desc);
    wsi::WsiMode wsi_mode{
        selected_mode.Width,
        selected_mode.Height,
        {selected_mode.RefreshRate.Numerator, selected_mode.RefreshRate.Denominator},
        GetMonitorFormatBpp(selected_mode.Format),
        selected_mode.ScanlineOrdering == DXGI_MODE_SCANLINE_ORDER_UPPER_FIELD_FIRST ||
            selected_mode.ScanlineOrdering == DXGI_MODE_SCANLINE_ORDER_LOWER_FIELD_FIRST
    };
    if (!wsi::setWindowMode(output_desc.Monitor, hWnd, wsi_mode))
      return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;

    *pDisplayMode = selected_mode;
    init_refresh_rate_ = double(selected_mode.RefreshRate.Numerator) / double(selected_mode.RefreshRate.Denominator);
    return S_OK;
  }

  HRESULT
  RestoreDisplayMode(HMONITOR hMonitor) {
    if (!hMonitor)
      return DXGI_ERROR_INVALID_CALL;

    if (!wsi::restoreDisplayMode(hMonitor))
      return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;

    init_refresh_rate_ = DBL_MAX;
    return S_OK;
  }

  HRESULT
  STDMETHODCALLTYPE
  GetFullscreenState(BOOL *pFullscreen, IDXGIOutput **ppTarget) final {
    HRESULT hr = S_OK;

    if (handle_alt_tab_ && !fullscreen_desc_.Windowed && !wsi::isForeground(hWnd))
      SetFullscreenState(FALSE, nullptr);

    if (pFullscreen != nullptr)
      *pFullscreen = !fullscreen_desc_.Windowed;
    
    if (ppTarget != nullptr)
      *ppTarget = target_.ref();

    return hr;
  };

  HRESULT
  STDMETHODCALLTYPE
  GetDesc(DXGI_SWAP_CHAIN_DESC *pDesc) final {
    if (!pDesc)
      return E_INVALIDARG;

    pDesc->BufferDesc.Width = desc_.Width;
    pDesc->BufferDesc.Height = desc_.Height;
    pDesc->BufferDesc.RefreshRate = fullscreen_desc_.RefreshRate;
    pDesc->BufferDesc.Format = desc_.Format;
    pDesc->BufferDesc.ScanlineOrdering = fullscreen_desc_.ScanlineOrdering;
    pDesc->BufferDesc.Scaling = fullscreen_desc_.Scaling;
    pDesc->SampleDesc = desc_.SampleDesc;
    pDesc->BufferUsage = desc_.BufferUsage;
    pDesc->BufferCount = desc_.BufferCount;
    pDesc->OutputWindow = hWnd;
    pDesc->Windowed = fullscreen_desc_.Windowed;
    pDesc->SwapEffect = desc_.SwapEffect;
    pDesc->Flags = desc_.Flags;
    return S_OK;
  };

  HRESULT
  ResizeBuffersBase(UINT BufferCount, UINT Width, UINT Height, DXGI_FORMAT Format, UINT Flags) {
    std::unique_lock<dxmt::mutex> sc_lock(mutex_);
    device_context_->WaitUntilGPUIdle();
    if (presenter)
      presenter->drainMailbox();

    if (BufferCount > 0)
      desc_.BufferCount = BufferCount;
    if (Width == 0 || Height == 0) {
      wsi::getWindowSize(hWnd, &desc_.Width, &desc_.Height);
    } else {
      desc_.Width = Width;
      desc_.Height = Height;
    }
    if (Format != DXGI_FORMAT_UNKNOWN) {
      if (ConvertSwapChainFormat(Format) != WMTPixelFormatInvalid)
        desc_.Format = Format;
    }

    backbuffer_allocs_.clear();
    backbuffer_alloc_index_ = 0;
    multi_buffer_enabled_ = false;
    backbuffer_ = nullptr;
    if (desc_.Width == 0 || desc_.Height == 0) {
      backbuffer_desc_.Width = 1;
      backbuffer_desc_.Height = 1;
    } else {
      backbuffer_desc_.Width = desc_.Width;
      backbuffer_desc_.Height = desc_.Height;
    }

    if constexpr (EnableMetalFX) {
      ChooseUpscaledSize(fx_width_, fx_height_);
    }

    ApplyLayerProps();

    backbuffer_desc_.Format = desc_.Format;

    backbuffer_ = nullptr;
    if (FAILED(dxmt::CreateDeviceTexture2D(
            device_, &backbuffer_desc_, nullptr, reinterpret_cast<ID3D11Texture2D1 **>(&backbuffer_)
        )))
      return E_FAIL;
    // CreateDeviceTexture2D returns public reference, change to private one here
    backbuffer_->AddRefPrivate();
    backbuffer_->Release();

    // Stage 2: Real multi-buffer TextureAllocation rotation pool for DISCARD/FLIP_DISCARD swapchains.
    // Preserves D3D11 GetBuffer(0)/RTV handle stability via Texture::rename() while eliminating
    // cross-frame write-after-read stalls and enabling zero-copy async mailbox publishing.
    bool discard_semantics =
        (desc_.SwapEffect == DXGI_SWAP_EFFECT_DISCARD || desc_.SwapEffect == DXGI_SWAP_EFFECT_FLIP_DISCARD);
    if (discard_semantics && desc_.SampleDesc.Count == 1 && desc_.Width > 0 && desc_.Height > 0 &&
        backbuffer_ && backbuffer_->texture()) {
      auto tex = backbuffer_->texture();
      auto base_alloc = tex->current();
      if (base_alloc) {
        // Reserve main-queue pending(3) + mailbox latest(1) + present_queue in-flight(2) = up to 6 slots
        // (cap at 5 above 1440p) for wait-free, tear-free zero-copy async mailbox without changing D3D11 BufferCount.
        uint32_t zc_min_pool = ((uint64_t)desc_.Width * (uint64_t)desc_.Height > 2560ull * 1440ull) ? 5u : 6u;
        uint32_t pool_size = (presenter && presenter->isAsyncMailboxConfigured())
                                 ? std::clamp(desc_.BufferCount, zc_min_pool, 6u)
                                 : std::clamp(desc_.BufferCount, 2u, 4u);
        backbuffer_allocs_.reserve(pool_size);
        backbuffer_allocs_.push_back(Rc<TextureAllocation>(base_alloc));
        bool ok = true;
        for (uint32_t i = 1; i < pool_size; i++) {
          auto alloc = tex->allocate(base_alloc->flags());
          if (!alloc) {
            ok = false;
            break;
          }
          backbuffer_allocs_.push_back(std::move(alloc));
        }
        if (ok && backbuffer_allocs_.size() >= 2) {
          multi_buffer_enabled_ = true;
          backbuffer_alloc_index_ = 0;
        } else {
          backbuffer_allocs_.clear();
          multi_buffer_enabled_ = false;
        }
      }
    }

    if constexpr (EnableMetalFX) {
      if (FAILED(CreateUpscaler()))
        return E_FAIL;
    }

    return S_OK;
  };

  DXMT_HOTPATCHABLE
  HRESULT
  STDMETHODCALLTYPE
  ResizeBuffers(UINT BufferCount, UINT Width, UINT Height, DXGI_FORMAT Format,
                UINT Flags) final {
    return ResizeBuffersBase(BufferCount, Width, Height, Format, Flags);
  }

  DXMT_HOTPATCHABLE
  HRESULT
  STDMETHODCALLTYPE
  ResizeTarget(const DXGI_MODE_DESC *pDesc) final {
    if (!pDesc)
      return DXGI_ERROR_INVALID_CALL;

    if (!wsi::isWindow(hWnd))
      return DXGI_ERROR_INVALID_CALL;

    std::unique_lock<dxmt::mutex> lock(mutex_);

    // Promote display mode
    DXGI_MODE_DESC1 newDisplayMode = {};
    newDisplayMode.Width = pDesc->Width;
    newDisplayMode.Height = pDesc->Height;
    newDisplayMode.RefreshRate = pDesc->RefreshRate;
    newDisplayMode.Format = pDesc->Format;
    newDisplayMode.ScanlineOrdering = pDesc->ScanlineOrdering;
    newDisplayMode.Scaling = pDesc->Scaling;

    // Update the swap chain description
    if (newDisplayMode.RefreshRate.Numerator != 0)
      fullscreen_desc_.RefreshRate = newDisplayMode.RefreshRate;

    fullscreen_desc_.ScanlineOrdering = newDisplayMode.ScanlineOrdering;
    fullscreen_desc_.Scaling = newDisplayMode.Scaling;

    if (fullscreen_desc_.Windowed) {
      lock = {};
      wsi::resizeWindow(hWnd, &window_state_, newDisplayMode.Width,
                        newDisplayMode.Height);
    } else {
      ChangeDisplayMode(target_.ptr(), &newDisplayMode);
      lock = {};
      wsi::updateFullscreenWindow(monitor_, hWnd, false);
    }

    return S_OK;
  };

  /* FineWine: the size the picture is upscaled to with MetalFX before it is shown: the back
   * buffer's own size when there is nothing to do.
   *
   * A program that renders smaller than its window (a lower resolution chosen in a game, or
   * any program while Wine's Retina mode is off) used to have its picture stretched by the
   * window server, which blurs it. It is now upscaled to the window's size in display pixels
   * by MetalFX's spatial scaler instead. A program that upscales by itself (DLSS and the like)
   * already hands over a picture of the window's size, so it is left alone. Only enlargement
   * between 5% and 4x in both directions counts; FINEWINE_METALFX_AUTO=0 turns it off. */
  void ChooseUpscaledSize(uint32_t &width, uint32_t &height) {
    width = desc_.Width;
    height = desc_.Height;
    if constexpr (EnableMetalFX) {
      if (!desc_.Width || !desc_.Height)
        return;
      if (fx_fixed_) {
        width = desc_.Width * scale_factor;
        height = desc_.Height * scale_factor;
        return;
      }
      if (desc_.SampleDesc.Count > 1)
        return;
      WMTLayerProps props = {};
      layer_weak_.getProps(props);
      double x = props.native_width / desc_.Width, y = props.native_height / desc_.Height;
      if (x < 1.05 || y < 1.05 || x > 4.0 || y > 4.0)
        return;
      width = (uint32_t)(props.native_width + 0.5);
      height = (uint32_t)(props.native_height + 0.5);
    }
  }

  /* The texture MetalFX writes to and the scaler, for the sizes chosen; neither when the
   * picture is shown as it is. */
  HRESULT CreateUpscaler() {
    if constexpr (EnableMetalFX) {
      if (fx_width_ == desc_.Width && fx_height_ == desc_.Height) {
        upscaled_backbuffer_ = nullptr;
        metalfx_scaler = nullptr;
        fx_cached_in_w_ = fx_cached_in_h_ = fx_cached_out_w_ = fx_cached_out_h_ = 0;
        fx_cached_in_fmt_ = WMTPixelFormatInvalid;
        return S_OK;
      }
      if (!backbuffer_)
        return S_OK;

      WMTPixelFormat in_fmt = backbuffer_->texture()->pixelFormat();
      /* Malt: reuse existing MetalFX spatial scaler & upscaled backbuffer when geometry and format
       * are unchanged across ResizeBuffers calls, eliminating redundant pipeline rebuild hitches. */
      if (metalfx_scaler.ptr() && upscaled_backbuffer_.ptr() &&
          fx_cached_in_w_ == desc_.Width && fx_cached_in_h_ == desc_.Height &&
          fx_cached_out_w_ == fx_width_ && fx_cached_out_h_ == fx_height_ &&
          fx_cached_in_fmt_ == in_fmt) {
        return S_OK;
      }

      upscaled_backbuffer_ = nullptr;
      metalfx_scaler = nullptr;
      fx_cached_in_w_ = fx_cached_in_h_ = fx_cached_out_w_ = fx_cached_out_h_ = 0;
      fx_cached_in_fmt_ = WMTPixelFormatInvalid;

      D3D11_TEXTURE2D_DESC1 upscaled_desc_ = backbuffer_desc_;
      upscaled_desc_.Height = fx_height_;
      upscaled_desc_.Width = fx_width_;
      bool matched_layer_fmt = false;
      if (upscaled_desc_.Format == DXGI_FORMAT_R8G8B8A8_UNORM) {
        upscaled_desc_.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        matched_layer_fmt = true;
      }
      if (FAILED(dxmt::CreateDeviceTexture2D(
              device_, &upscaled_desc_, nullptr, reinterpret_cast<ID3D11Texture2D1 **>(&upscaled_backbuffer_)
          )))
        return E_FAIL;

      WMTFXSpatialScalerInfo info;
      info.input_height = desc_.Height;
      info.input_width = desc_.Width;
      info.output_height = fx_height_;
      info.output_width = fx_width_;
      info.color_format = in_fmt;
      info.output_format = upscaled_backbuffer_->texture()->pixelFormat();
      metalfx_scaler = new SpatialScaler(device_->GetMTLDevice(), info);
      if (!metalfx_scaler->scaler().handle && matched_layer_fmt) {
        upscaled_desc_.Format = backbuffer_desc_.Format;
        if (SUCCEEDED(dxmt::CreateDeviceTexture2D(
                device_, &upscaled_desc_, nullptr, reinterpret_cast<ID3D11Texture2D1 **>(&upscaled_backbuffer_)
            ))) {
          info.output_format = upscaled_backbuffer_->texture()->pixelFormat();
          metalfx_scaler = new SpatialScaler(device_->GetMTLDevice(), info);
        }
      }
      if (metalfx_scaler->scaler().handle) {
        fx_cached_in_w_ = desc_.Width;
        fx_cached_in_h_ = desc_.Height;
        fx_cached_out_w_ = fx_width_;
        fx_cached_out_h_ = fx_height_;
        fx_cached_in_fmt_ = in_fmt;
        Logger::info(str::format("MetalFX spatial upscaling ", desc_.Width, "x", desc_.Height, " -> ", fx_width_, "x", fx_height_));
      }
      if (!metalfx_scaler->scaler().handle) {
        /* MetalFX would not make a scaler for these sizes: show the picture as it is */
        WARN("MetalFX spatial scaler unavailable for ", desc_.Width, "x", desc_.Height, " -> ", fx_width_, "x", fx_height_);
        metalfx_scaler = nullptr;
        upscaled_backbuffer_ = nullptr;
        fx_width_ = desc_.Width;
        fx_height_ = desc_.Height;
        ApplyLayerProps();
      }
    }
    return S_OK;
  }

  /* The window may change size without the program resizing its buffers (it enters a
   * full-screen Space, say), so the choice is looked at again now and then. */
  void RecheckUpscaledSize() {
    if constexpr (EnableMetalFX) {
      if (fx_fixed_ || (++fx_recheck_ % 30))
        return;
      uint32_t width, height;
      ChooseUpscaledSize(width, height);
      if (width == fx_width_ && height == fx_height_)
        return;
      fx_width_ = width;
      fx_height_ = height;
      ApplyLayerProps();
      CreateUpscaler();
    }
  }

  double LayerWidth() {
    if constexpr (EnableMetalFX) { if (fx_width_) return fx_width_; }
    return desc_.Width;
  }

  double LayerHeight() {
    if constexpr (EnableMetalFX) { if (fx_height_) return fx_height_; }
    return desc_.Height;
  }

  void ApplyLayerProps() {
    auto target_color_space =
        ConvertColorSpace(desc_.Format == DXGI_FORMAT_R16G16B16A16_FLOAT
                              ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
                              : colorspace_,
                          LayerSupportEDR());
    if (presenter->changeLayerProperties(
            ConvertSwapChainFormat(desc_.Format), target_color_space, LayerWidth(), LayerHeight(),
            desc_.SampleDesc.Count
        ))
      device_context_->WaitUntilGPUIdle();
  };

  HRESULT GetOutputFromMonitor(
          HMONITOR                  Monitor,
          IDXGIOutput1**            ppOutput) {
    if (!ppOutput)
      return DXGI_ERROR_INVALID_CALL;

    Com<IDXGIAdapter> adapter;
    Com<IDXGIOutput> output;

    if (FAILED(dxgi_device_->GetAdapter(&adapter)))
      return E_FAIL;

    for (uint32_t i = 0; SUCCEEDED(adapter->EnumOutputs(i, &output)); i++) {
      DXGI_OUTPUT_DESC outputDesc;
      output->GetDesc(&outputDesc);
      
      if (outputDesc.Monitor == Monitor)
        return output->QueryInterface(IID_PPV_ARGS(ppOutput));
      
      output = nullptr;
    }
    
    return DXGI_ERROR_NOT_FOUND;
  }

  HRESULT
  STDMETHODCALLTYPE
  GetContainingOutput(IDXGIOutput **ppOutput) final {
    InitReturnPtr(ppOutput);
    
    if (!wsi::isWindow(hWnd))
      return DXGI_ERROR_INVALID_CALL;
    
    Com<IDXGIOutput1> output;

    if (target_ == nullptr) {
      HRESULT hr = GetOutputFromMonitor(wsi::getWindowMonitor(hWnd), &output);

      if (FAILED(hr))
        return hr;
    } else {
      output = target_;
    }

    *ppOutput = output.ref();
    return S_OK;
  };

  HRESULT
  STDMETHODCALLTYPE
  GetFrameStatistics(DXGI_FRAME_STATISTICS *stats) final {
    if (!stats)
      return E_POINTER;
    WMTLayerPresentStats pst = presenter->getPresentStats();
    LARGE_INTEGER qpc_now = {}, qpc_freq = {};
    QueryPerformanceCounter(&qpc_now);
    QueryPerformanceFrequency(&qpc_freq);

    uint64_t pres_count = presentation_count_.load(std::memory_order_acquire);
    uint64_t refresh_count = pst.presented_count > 0 ? pst.presented_count : pres_count;
    LONGLONG sync_qpc = qpc_now.QuadPart;
    if (pst.last_presented_time_ns > 0 && pst.last_host_time_ns >= pst.last_presented_time_ns &&
        qpc_freq.QuadPart > 0) {
      uint64_t age_ns = pst.last_host_time_ns - pst.last_presented_time_ns;
      if (age_ns < 10'000'000'000ull) {
        LONGLONG age_qpc = (LONGLONG)(((double)age_ns * (double)qpc_freq.QuadPart) / 1e9);
        sync_qpc = qpc_now.QuadPart > age_qpc ? (qpc_now.QuadPart - age_qpc) : 1;
      }
    }
    if (sync_qpc < last_reported_sync_qpc_)
      sync_qpc = last_reported_sync_qpc_;
    last_reported_sync_qpc_ = sync_qpc;

    uint64_t gpu_end_ns = device_->GetDXMTDevice().queue().LastGpuEndNs();
    stats->PresentCount = (UINT)pres_count;
    stats->PresentRefreshCount = (UINT)refresh_count;
    stats->SyncRefreshCount = (UINT)refresh_count;
    stats->SyncQPCTime.QuadPart = sync_qpc;
    stats->SyncGPUTime.QuadPart = gpu_end_ns > 0 ? (LONGLONG)(gpu_end_ns / 100ull) : sync_qpc;
    return S_OK;
  };

  HRESULT
  STDMETHODCALLTYPE
  GetLastPresentCount(UINT *last_present_count) final {
    if (last_present_count == NULL) {
      return E_POINTER;
    }
    *last_present_count = (UINT)presentation_count_.load(std::memory_order_acquire);
    return S_OK;
  };

  HRESULT
  STDMETHODCALLTYPE
  GetDesc1(DXGI_SWAP_CHAIN_DESC1 *pDesc) final {
    if (pDesc == NULL) {
      return E_POINTER;
    }
    *pDesc = desc_;
    return S_OK;
  };

  HRESULT
  STDMETHODCALLTYPE
  GetFullscreenDesc(DXGI_SWAP_CHAIN_FULLSCREEN_DESC *pDesc) final {
    if (pDesc == NULL) {
      return E_POINTER;
    }
    *pDesc = fullscreen_desc_;
    return S_OK;
  };

  HRESULT
  STDMETHODCALLTYPE
  GetHwnd(HWND *pHwnd) final {
    if (pHwnd == NULL) {
      return E_POINTER;
    }
    *pHwnd = hWnd;
    return S_OK;
  };

  HRESULT
  STDMETHODCALLTYPE
  GetCoreWindow(REFIID refiid, void **ppUnk) final {
    ERR("Not implemented");
    return E_NOTIMPL;
  };

  void
  rotateBackbufferOnEncodeThread(Rc<Texture> &backbuffer, bool check_busy) {
    if (!multi_buffer_enabled_ || backbuffer_allocs_.size() < 2)
      return;
    const size_t n = backbuffer_allocs_.size();
    TextureAllocation *current = backbuffer->current();
    if (!check_busy) {
      uint32_t next = (backbuffer_alloc_index_ + 1) % (uint32_t)n;
      backbuffer_alloc_index_ = next;
      backbuffer->rename(Rc<TextureAllocation>(backbuffer_allocs_[next]));
      return;
    }
    auto find_free = [&]() -> int {
      for (size_t step = 1; step <= n; step++) {
        uint32_t idx = (backbuffer_alloc_index_ + (uint32_t)step) % (uint32_t)n;
        TextureAllocation *cand = backbuffer_allocs_[idx].ptr();
        if (!cand || cand == current)
          continue;
        if (!presenter->isExternalAllocationBusy(cand))
          return (int)idx;
      }
      return -1;
    };
    int chosen = find_free();
    if (chosen < 0) {
      presenter->waitForAnyExternalSlot(50);
      chosen = find_free();
    }
    if (chosen < 0) {
      // Extreme stall fallback: drain present_queue_ so we never overwrite a texture still being copied.
      presenter->drainMailbox();
      chosen = find_free();
    }
    if (chosen < 0) {
      return;
    }
    backbuffer_alloc_index_ = (uint32_t)chosen;
    backbuffer->rename(Rc<TextureAllocation>(backbuffer_allocs_[chosen]));
  }

  DXMT_HOTPATCHABLE
  HRESULT
  STDMETHODCALLTYPE
  Present1(UINT SyncInterval, UINT PresentFlags, const DXGI_PRESENT_PARAMETERS *pPresentParameters) final {
    return PresentBase(SyncInterval, PresentFlags, pPresentParameters);
  }

  HRESULT
  PresentBase(UINT SyncInterval, UINT PresentFlags, const DXGI_PRESENT_PARAMETERS *pPresentParameters) {
    if (SyncInterval > 4)
      return DXGI_ERROR_INVALID_CALL;

    HRESULT hr = S_OK;
    bool window_minimized = wsi::isMinimized(hWnd);
    presenter->setWindowVisible(!window_minimized);
    if ((window_minimized || desc_.Width == 0 || desc_.Height == 0)
        // MSDN: You will not receive DXGI_STATUS_OCCLUDED if you're using a flip model swap chain.
        && desc_.SwapEffect <= DXGI_SWAP_EFFECT_SEQUENTIAL)
      hr = DXGI_STATUS_OCCLUDED;
    bool should_exit_fs = handle_alt_tab_ // At the moment this is still broken for certain games
                          && !fullscreen_desc_.Windowed && !window_minimized && !wsi::isForeground(hWnd);
    if (hr == S_OK && should_exit_fs)
      hr = DXGI_STATUS_OCCLUDED;
    if (PresentFlags & DXGI_PRESENT_TEST)
      return hr;

    if (should_exit_fs)
      SetFullscreenState(FALSE, nullptr);

    // Stage 1: Perform display polling, MetalFX size check, and synchronizeLayerProperties()
    // OUTSIDE d3d11_device_mutex so main-thread dispatch_sync / mailbox drain / PSO rebuild
    // never stall D3D11 device threads or risk lock inversion with WaitUntilGPUIdle().
    std::unique_lock<dxmt::mutex> sc_lock(mutex_);

    auto &cmd_queue = device_->GetDXMTDevice().queue();
    if (hr == DXGI_STATUS_OCCLUDED) {
      std::unique_lock<d3d11_device_mutex> dev_lock(device_->mutex);
      device_context_->PrepareFlush();
      device_context_->Commit();
      return hr;
    }

    UINT effective_sync = sync_interval_override_ >= 0 ? (UINT)sync_interval_override_ : SyncInterval;
    uint64_t pres_seen = presentation_count_.load(std::memory_order_relaxed);
    if ((pres_seen % 8) == 0 || init_refresh_rate_ == DBL_MAX) {
      WMTLayerPresentStats pstats = presenter->getPresentStats();
      if (pstats.screen_max_fps >= 24 && pstats.screen_max_fps <= 480) {
        init_refresh_rate_ = (double)pstats.screen_max_fps;
      } else if (preferred_max_frame_rate == 0 && (pres_seen % 32 == 0)) {
        HMONITOR current_monitor = wsi::getWindowMonitor(hWnd);
        if (current_monitor)
          monitor_ = current_monitor;
        wsi::WsiMode current_mode;
        if (wsi::getCurrentDisplayMode(monitor_, &current_mode) &&
            current_mode.refreshRate.denominator != 0 &&
            current_mode.refreshRate.numerator != 0) {
          init_refresh_rate_ = (double)current_mode.refreshRate.numerator /
                               (double)current_mode.refreshRate.denominator;
        }
      }
    }

    uint64_t gpu_seq = cmd_queue.LastGpuSeq();
    if (gpu_seq != last_seen_gpu_seq_) {
      last_seen_gpu_seq_ = gpu_seq;
      pacer_.recordGpuDurationNs(cmd_queue.LastGpuDurationNs());
    }
    PresentDecision decision = pacer_.decide(
        effective_sync, init_refresh_rate_, preferred_max_frame_rate, presenter->isAsyncMailboxConfigured()
    );
    double vsync_duration = decision.after_minimum_duration_s;
    double soft_cap_s = decision.soft_cap_interval_s;
    bool allow_mailbox = decision.allow_mailbox;
    last_pacer_divider_ = decision.active_divider;

    if (target_) {
      auto output = static_cast<MTLDXGIOutput *>(target_.ptr());
      presenter->changeGammaRamp(output->GetGammaRamp());
    }
    bool upscaling = false;
    if constexpr (EnableMetalFX) {
      RecheckUpscaledSize();
      upscaling = metalfx_scaler.ptr() != nullptr && upscaled_backbuffer_.ptr() != nullptr;
    }

    auto state = presenter->synchronizeLayerProperties();
    uint64_t cur_pres_id = presentation_count_.fetch_add(1, std::memory_order_acq_rel) + 1;
    uint32_t cur_frame_lat = frame_latency_.load(std::memory_order_acquire);
    bool enable_zc_alloc = multi_buffer_enabled_ && backbuffer_allocs_.size() >= 3 && !upscaling;
    CpuFence *sc_fence = frame_latency_fence_.get();
    HANDLE pres_sem = present_semaphore_;

    {
      std::unique_lock<d3d11_device_mutex> dev_lock(device_->mutex);
      device_context_->PrepareFlush();
      auto chunk = cmd_queue.CurrentChunk();
      chunk->signal_frame_latency_fence_ = cmd_queue.CurrentFrameSeq();
      if constexpr (EnableMetalFX) {
        if (upscaling)
          chunk->emitcc([
            this, vsync_duration, allow_mailbox, cur_pres_id, sc_fence, pres_sem,
            backbuffer = backbuffer_->texture(),
            upscaled = upscaled_backbuffer_->texture(),
            scaler = this->metalfx_scaler, state = std::move(state)
          ](ArgumentEncodingContext &ctx) mutable {
            auto &scaler_info = ctx.currentFrameStatistics().last_scaler_info;
            scaler_info.type = ScalerType::Spatial;
            scaler_info.input_width = backbuffer->width();
            scaler_info.input_height = backbuffer->height();
            scaler_info.output_width = upscaled->width();
            scaler_info.output_height = upscaled->height();
            ctx.upscaleAndPresent(
                backbuffer, upscaled, scaler, presenter, vsync_duration, state.metadata, allow_mailbox
            );
            this->rotateBackbufferOnEncodeThread(backbuffer, false);
            ctx.addPresentCompletion(pres_sem, sc_fence, cur_pres_id);
            this->UpdateStatistics(ctx.queue().statistics, ctx.currentFrameId());
          });
      }
      if (!upscaling) {
        chunk->emitcc([
          this, vsync_duration, allow_mailbox, enable_zc_alloc, cur_pres_id, sc_fence, pres_sem,
          state = std::move(state), backbuffer = backbuffer_->texture()
        ](ArgumentEncodingContext &ctx) mutable {
          ctx.present(backbuffer, presenter, vsync_duration, state.metadata, allow_mailbox, enable_zc_alloc);
          this->rotateBackbufferOnEncodeThread(backbuffer, enable_zc_alloc);
          ctx.addPresentCompletion(pres_sem, sc_fence, cur_pres_id);
          this->UpdateStatistics(ctx.queue().statistics, ctx.currentFrameId());
        });
      }
      device_context_->Commit();
    }

    if (present_trace_ && (++trace_frame_count_ % 120 == 0)) {
      auto now = std::chrono::steady_clock::now();
      double elapsed_s = std::chrono::duration<double>(now - trace_last_time_).count();
      trace_last_time_ = now;
      auto &avg = cmd_queue.statistics.average();
      auto mb = presenter->getMailboxStats();
      uint64_t dp = mb.presented - trace_last_presented_;
      uint64_t ds = mb.submitted - trace_last_submitted_;
      uint64_t dd = mb.dropped - trace_last_dropped_;
      uint64_t dz = mb.zerocopy - trace_last_zerocopy_;
      trace_last_presented_ = mb.presented;
      trace_last_submitted_ = mb.submitted;
      trace_last_dropped_ = mb.dropped;
      trace_last_zerocopy_ = mb.zerocopy;
      double submit_fps = elapsed_s > 0.0 ? (120.0 / elapsed_s) : 0.0;
      double present_fps = (elapsed_s > 0.0 && allow_mailbox && mb.active) ? (dp / elapsed_s) : submit_fps;
      double raw_enc_ms = (avg.encode_prepare_interval + avg.encode_flush_interval).count() / 1000000.0;
      double blk_ms = avg.drawable_blocking_interval.count() / 1000000.0;
      double pure_enc_ms = std::max(0.0, raw_enc_ms - blk_ms);
      std::fprintf(
          stderr,
          "[dxmt-present] f=%llu mode=%s div=%u rawSync=%u effSync=%u vsync=%.2fms hz=%.1f submitFPS=%.1f presentFPS=%.1f drawableBlk=%.2fms presentWait=%.2fms encMs=%.2f gpuMs=%.2f p95Gpu=%.2f cb=%u rp=%u maxLat=%u mbActive=%d mbSub=%llu mbPres=%llu mbDrop=%llu mbZC=%llu\n",
          (unsigned long long)presentation_count_.load(std::memory_order_relaxed),
          PresentPolicyModeName(pacer_.mode()), last_pacer_divider_,
          SyncInterval, effective_sync, vsync_duration * 1000.0, init_refresh_rate_, submit_fps, present_fps,
          blk_ms, avg.present_latency_interval.count() / 1000000.0, pure_enc_ms,
          decision.ewma_gpu_ms, decision.p95_gpu_ms,
          avg.command_buffer_count, avg.render_pass_count,
          cmd_queue.GetMaxLatency(), (int)(allow_mailbox && mb.active),
          (unsigned long long)ds, (unsigned long long)dp, (unsigned long long)dd, (unsigned long long)dz
      );
      std::fflush(stderr);
    }

    sc_lock.unlock();

    if (soft_cap_s > 0.0 && allow_mailbox) {
      auto now = std::chrono::steady_clock::now();
      auto target_dur = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(soft_cap_s)
      );
      if (soft_cap_next_time_.time_since_epoch().count() > 0 && now < soft_cap_next_time_)
        std::this_thread::sleep_until(soft_cap_next_time_);
      now = std::chrono::steady_clock::now();
      soft_cap_next_time_ = now + target_dur;
    } else {
      soft_cap_next_time_ = {};
    }

    clock::duration sc_wait_dur{};
    bool waited_sc_fence = false;
    if (sc_fence && cur_pres_id > cur_frame_lat) {
      auto t0 = clock::now();
      sc_fence->wait(cur_pres_id - cur_frame_lat);
      sc_wait_dur = clock::now() - t0;
      waited_sc_fence = true;
    }

    bool wait_global = !waited_sc_fence || cmd_queue.HasMaxLatencyConfigOverride();
    cmd_queue.PresentBoundary(wait_global, sc_wait_dur);

    return hr;
  };

  void UpdateStatistics(const FrameStatisticsContainer& statistics, uint64_t frame_id) {
#ifndef DXMT_DEBUG
    (void)statistics;
    (void)frame_id;
    return;
#else
    hud.begin();
    auto &frame = statistics.at(frame_id - 1); // show the previous one frame statistics
    auto &average = statistics.average();
    Flags<FeatureCompatibility> flags = frame.compatibility_flags;
    char text[] = "---------------------------";
    if (flags.test(FeatureCompatibility::UnsupportedGeometryDraw)) {
      text[3] = 'G';
    }
    if (flags.test(FeatureCompatibility::UnsupportedTessellationOutputPrimitive)) {
      text[5] = 'T';
      text[6] = 'O';
    }
    if (flags.test(FeatureCompatibility::UnsupportedIndirectTessellationDraw)) {
      text[8] = 'I';
      text[9] = 'T';
    }
    if (flags.test(FeatureCompatibility::UnsupportedGeometryTessellationDraw)) {
      text[11] = 'G';
      text[12] = 'T';
    }
    if (flags.test(FeatureCompatibility::UnsupportedDrawAuto)) {
      text[14] = 'A';
    }
    if (flags.test(FeatureCompatibility::UnsupportedPredication)) {
      text[16] = 'P';
    }
    if (flags.test(FeatureCompatibility::UnsupportedStreamOutputAppending)) {
      text[18] = 'S';
      text[19] = 'A';
    }
    if (flags.test(FeatureCompatibility::UnsupportedMultipleStreamOutput)) {
      text[21] = 'M';
      text[22] = 'S';
    }
    hud.printLine(text);
    hud.printLine(std::format(
        "Commit: {:2} -{:4.1f} -{:4.1f}", std::min(frame.command_buffer_count, 99u),
        std::min(average.commit_interval.count() / 1000000.0, 99.9),
        std::min(statistics.max().commit_interval.count() / 1000000.0, 99.9)
    ));
    hud.printLine(std::format(
        "Sync:   {:2} {:4.1f}  {:2} {:4.1f} {:2}", std::min(frame.sync_count, 99u),
        std::min(average.sync_interval.count() / 1000000.0, 99.9), std::min(statistics.max().event_stall, 99u),
        std::min(average.present_latency_interval.count() / 1000000.0, 99.9), frame.latency
    ));
    hud.printLine(std::format(
        "Encode: {:4.1f}+{:4.1f}+{:4.1f}={:4.1f}", std::min(average.encode_prepare_interval.count() / 1000000.0, 99.9),
        std::min((average.encode_flush_interval - average.drawable_blocking_interval).count() / 1000000.0, 99.9),
        std::min(average.drawable_blocking_interval.count() / 1000000.0, 99.9),
        std::min((average.encode_prepare_interval + average.encode_flush_interval).count() / 1000000.0, 99.9)
    ));
    hud.printLine(std::format(
        "Render:{:3}+{:<3} Clear:{:3}+{:<2}", std::min(frame.render_pass_count - frame.render_pass_optimized, 999u),
        std::min(frame.render_pass_optimized, 999u),
        std::min(frame.clear_pass_count - frame.clear_pass_optimized, 999u), std::min(frame.clear_pass_optimized, 99u)
    ));
    {
      /* scaler info */
      auto &info = frame.last_scaler_info;
      if (info.type == ScalerType::Temporal) {
        auto &info = frame.last_scaler_info;
        hud.printLine(std::format(
            "MetalFX: Temporal {} {}", info.auto_exposure ? "AEXP" : "", info.motion_vector_highres ? "HMV" : ""
        ));
        hud.printLine(std::format(
            "Scale: {:4}x{:4}->{:4}x{:4}", info.input_width, info.input_height, info.output_width, info.output_height
        ));
      }
      if (info.type == ScalerType::Spatial) {
        hud.printLine(std::format(
            "MetalFX: Spatial"
        ));
        hud.printLine(std::format(
            "Scale: {:4}x{:4}->{:4}x{:4}", info.input_width, info.input_height, info.output_width, info.output_height
        ));
      }
    }
    hud.end();
#endif
  }

  BOOL STDMETHODCALLTYPE IsTemporaryMonoSupported() final { return FALSE; };

  HRESULT
  STDMETHODCALLTYPE
  GetRestrictToOutput(IDXGIOutput **ppRestrictToOutput) final {
    InitReturnPtr(ppRestrictToOutput);
    ERR("DXGISwapChain1::GetRestrictToOutput: not implemented");
    return E_NOTIMPL;
  };

  HRESULT
  STDMETHODCALLTYPE
  SetBackgroundColor(const DXGI_RGBA *pColor) final {
    ERR("DXGISwapChain1::SetBackgroundColor: not implemented");
    return E_NOTIMPL;
  };

  HRESULT
  STDMETHODCALLTYPE
  GetBackgroundColor(DXGI_RGBA *pColor) final {
    if (!pColor)
      return E_INVALIDARG;
    // TODO(swapchain): check if native returns transparent or opaque black
    *pColor = {0, 0, 0, 0};
    return S_OK;
  };

  HRESULT
  STDMETHODCALLTYPE
  SetRotation(DXGI_MODE_ROTATION Rotation) final {
    ERR("DXGISwapChain1::SetRotation: not implemented");
    return E_NOTIMPL;
  };

  HRESULT
  STDMETHODCALLTYPE
  GetRotation(DXGI_MODE_ROTATION *pRotation) final {
    if (!pRotation)
      return E_INVALIDARG;
    *pRotation = DXGI_MODE_ROTATION_IDENTITY;
    return S_OK;
  };

  HRESULT STDMETHODCALLTYPE
  SetSourceSize(UINT Width, UINT Height) override {
    ERR("DXGISwapChain2::SetSourceSize: not implemented");
    return E_NOTIMPL;
  };

  HRESULT STDMETHODCALLTYPE
  GetSourceSize(UINT *pWidth, UINT *pHeight) override {
    if (pWidth)
      *pWidth = desc_.Width;
    if (pHeight)
      *pHeight = desc_.Height;
    return S_OK;
  };

  HRESULT STDMETHODCALLTYPE SetMaximumFrameLatency(UINT max_latency) override {
    if (max_latency == 0 || max_latency > DXGI_MAX_SWAP_CHAIN_BUFFERS) {
      return E_INVALIDARG;
    }
    std::lock_guard<dxmt::mutex> lock(mutex_);
    uint32_t old_lat = frame_latency_.exchange(max_latency, std::memory_order_acq_rel);
    if (max_latency > old_lat) {
      ReleaseSemaphore(present_semaphore_, max_latency - old_lat, nullptr);
    } else if (max_latency < old_lat) {
      for (uint32_t i = 0; i < old_lat - max_latency; i++) {
        if (WaitForSingleObject(present_semaphore_, 0) != WAIT_OBJECT_0)
          break;
      }
    }
    device_->GetDXMTDevice().queue().SetMaxLatency(max_latency);

    return S_OK;
  };

  HRESULT STDMETHODCALLTYPE GetMaximumFrameLatency(UINT *max_latency) override {
    if (max_latency) {
      *max_latency = frame_latency_.load(std::memory_order_acquire);
    }
    return S_OK;
  };

  HANDLE STDMETHODCALLTYPE GetFrameLatencyWaitableObject() override {
    if (!(desc_.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT)) {
      return nullptr;
    }

    HANDLE result = nullptr;
    HANDLE processHandle = GetCurrentProcess();

    if (!DuplicateHandle(processHandle, present_semaphore_, processHandle,
                         &result, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
      return nullptr;
    }

    return result;
  };

  HRESULT STDMETHODCALLTYPE
  SetMatrixTransform(const DXGI_MATRIX_3X2_F *matrix) override {
    ERR("DXGISwapChain2::SetMatrixTransform: not implemented");
    return E_NOTIMPL;
  };

  HRESULT STDMETHODCALLTYPE
  GetMatrixTransform(DXGI_MATRIX_3X2_F *matrix) override {
    ERR("DXGISwapChain2::GetMatrixTransform: not implemented");
    return E_NOTIMPL;
  };

  HRESULT STDMETHODCALLTYPE CheckColorSpaceSupport(
      DXGI_COLOR_SPACE_TYPE ColorSpace, UINT *pColorSpaceSupport) override {
    if (!pColorSpaceSupport)
      return E_INVALIDARG;
    *pColorSpaceSupport = CGColorSpace_checkColorSpaceSupported(ConvertColorSpace(ColorSpace, false))
            ? DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT
            : 0;
    return S_OK;
  };

  UINT STDMETHODCALLTYPE GetCurrentBackBufferIndex() override {
    // TODO(swapchain): can be non-zero once sequential swapchain is implemented
    return 0;
  }

  DXMT_HOTPATCHABLE
  HRESULT STDMETHODCALLTYPE ResizeBuffers1(UINT BufferCount, UINT Width, UINT Height,
                         DXGI_FORMAT Format, UINT SwapChainFlags,
                         const UINT *pCreationNodeMask,
                         IUnknown *const *ppPresentQueue) override {
    WARN("DXGISwapChain3::ResizeBuffers1: ignoring d3d12 related parameters");
    return ResizeBuffersBase(BufferCount, Width, Height, Format, SwapChainFlags);
  }

  HRESULT STDMETHODCALLTYPE
  SetColorSpace1(DXGI_COLOR_SPACE_TYPE ColorSpace) override {
    auto target_color_space = ConvertColorSpace(ColorSpace, LayerSupportEDR());
    if (presenter->changeLayerColorSpace(target_color_space))
      device_context_->WaitUntilGPUIdle();
    colorspace_ = ColorSpace;
    return S_OK;
  }

  HRESULT STDMETHODCALLTYPE SetHDRMetaData(DXGI_HDR_METADATA_TYPE Type,
                                           UINT Size,
                                           void *pMetaData) override {
    // FineWine: upstream returned here, so a game's HDR10 metadata never reached the
    // presenter; it now sets the peak HDR is tone-mapped from.
    if (Type == DXGI_HDR_METADATA_TYPE_NONE) {
      presenter->changeHDRMetadata(nullptr);
      return S_OK;
    }
    if (Type == DXGI_HDR_METADATA_TYPE_HDR10) {
      if (Size != sizeof(WMTHDRMetadata))
        return E_INVALIDARG;
      presenter->changeHDRMetadata(reinterpret_cast<const WMTHDRMetadata *>(pMetaData));
      return S_OK;
    }
    return DXGI_ERROR_UNSUPPORTED;
  }

private:
  bool LayerSupportEDR() {
    WMTEDRValue edr_value;
    MetalLayer_getEDRValue(layer_weak_, &edr_value);
    return edr_value.maximum_potential_edr_color_component_value > 1.0f;
  };

  Com<IDXGIFactory1> factory_;
  Com<IMTLDXGIDevice> dxgi_device_;
  WMT::Object native_view_;
  WMT::MetalLayer layer_weak_;
  std::atomic<uint64_t> presentation_count_{0};
  DXGI_SWAP_CHAIN_DESC1 desc_;
  DXGI_SWAP_CHAIN_FULLSCREEN_DESC fullscreen_desc_;
  D3D11_TEXTURE2D_DESC1 backbuffer_desc_;
  IMTLD3D11DeviceContext* device_context_;
  Com<D3D11ResourceCommon, false> backbuffer_;
  std::vector<Rc<TextureAllocation>> backbuffer_allocs_;
  uint32_t backbuffer_alloc_index_ = 0;
  bool multi_buffer_enabled_ = false;
  HANDLE present_semaphore_;
  std::unique_ptr<CpuFence> frame_latency_fence_;
  HWND hWnd;
  HMONITOR monitor_;
  Com<IDXGIOutput1> target_;
  wsi::DXMTWindowState window_state_;
  std::atomic<uint32_t> frame_latency_{kSwapchainLatency};
  uint64_t last_seen_gpu_seq_ = 0;
  std::chrono::steady_clock::time_point soft_cap_next_time_{};
  DXGI_COLOR_SPACE_TYPE colorspace_ = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
  double init_refresh_rate_ = DBL_MAX;
  int preferred_max_frame_rate = 0;
  int sync_interval_override_ = -1;
  bool present_trace_ = false;
  uint64_t trace_frame_count_ = 0;
  uint64_t trace_last_presented_ = 0;
  uint64_t trace_last_submitted_ = 0;
  uint64_t trace_last_dropped_ = 0;
  uint64_t trace_last_zerocopy_ = 0;
  uint32_t last_pacer_divider_ = 0;
  LONGLONG last_reported_sync_qpc_ = 0;
  std::chrono::steady_clock::time_point trace_last_time_;
  AdaptiveFramePacer pacer_;
  HUDState hud;
  Rc<Presenter> presenter;
  ModeSetGuard modeset_guard_;
  dxmt::mutex mutex_;

  bool handle_alt_tab_;

  std::conditional<EnableMetalFX, Rc<SpatialScaler>, std::monostate>::type metalfx_scaler;
  std::conditional<EnableMetalFX, Com<D3D11ResourceCommon>, std::monostate>::type upscaled_backbuffer_;
  float scale_factor = 1.0;
  /* FineWine: see ChooseUpscaledSize() */
  bool fx_fixed_ = false;
  uint32_t fx_width_ = 0, fx_height_ = 0, fx_recheck_ = 0;
  uint32_t fx_cached_in_w_ = 0, fx_cached_in_h_ = 0;
  uint32_t fx_cached_out_w_ = 0, fx_cached_out_h_ = 0;
  WMTPixelFormat fx_cached_in_fmt_ = WMTPixelFormatInvalid;
};

HRESULT
CreateSwapChain(
    IDXGIFactory1 *pFactory, MTLD3D11Device *pDevice, HWND hWnd, const DXGI_SWAP_CHAIN_DESC1 *pDesc,
    const DXGI_SWAP_CHAIN_FULLSCREEN_DESC *pFullscreenDesc, IDXGISwapChain1 **ppSwapChain
) {
  if (pDesc == NULL)
    return DXGI_ERROR_INVALID_CALL;
  if (ppSwapChain == NULL)
    return DXGI_ERROR_INVALID_CALL;
  InitReturnPtr(ppSwapChain);

  DWORD window_process_id;
  GetWindowThreadProcessId(hWnd, &window_process_id);
  if (GetProcessId(GetCurrentProcess()) != window_process_id) {
    ERR("CreateSwapChain: cross-process swapchain not supported yet");
    return E_FAIL;
  }

  Com<IMTLDXGIDevice> layer_factory;
  if (FAILED(pDevice->QueryInterface(IID_PPV_ARGS(&layer_factory)))) {
    ERR("CreateSwapChain: failed to get IMTLDXGIDevice");
    return E_FAIL;
  }
  if ((pDesc->SwapEffect != DXGI_SWAP_EFFECT_DISCARD &&
       pDesc->SwapEffect != DXGI_SWAP_EFFECT_FLIP_DISCARD) &&
      pDesc->BufferCount != 1) {
    WARN("CreateSwapChain: unsupported swap effect ", pDesc->SwapEffect, " with backbuffer size ", pDesc->BufferCount);
  }
  if (ConvertSwapChainFormat(pDesc->Format) == WMTPixelFormatInvalid) {
    return E_INVALIDARG;
  }
  /* FineWine: also when nothing asked for it, so that a picture smaller than its window is
   * upscaled by MetalFX (ChooseUpscaledSize); such a swap chain costs nothing otherwise. */
  /* FINEWINE_METALFX_AUTO=0 only says that upscaling starts switched off: the switch can be
   * thrown while the program runs (the Metal bridge reads it, see getProps), so the swap
   * chain is this kind either way. FINEWINE_METALFX_SWAPCHAIN=0 asks for the plain kind. */
  if (env::getEnvVar("DXMT_METALFX_SPATIAL_SWAPCHAIN") == "1" || env::getEnvVar("FINEWINE_METALFX_SWAPCHAIN") != "0") {
    if (pDevice->GetMTLDevice().supportsFXSpatialScaler()) {
      *ppSwapChain = new MTLD3D11SwapChain<true>(
          pFactory, pDevice, layer_factory.ptr(), hWnd, pDesc, pFullscreenDesc
      );
      return S_OK;
    } else {
      WARN("MetalFX spatial scaler is not supported on this device");
    }
  }
  *ppSwapChain = new MTLD3D11SwapChain<false>(
      pFactory, pDevice, layer_factory.ptr(), hWnd, pDesc, pFullscreenDesc
  );
  return S_OK;
};

} // namespace dxmt