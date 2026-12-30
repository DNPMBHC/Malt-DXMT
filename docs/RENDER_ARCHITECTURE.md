# Malt-DXMT Rendering Engine Architecture

## 1. Stage 0–2 (Completed & Verified) — Present & Completion Subsystem

Stage 0–2 eliminated synchronous stalls in the completion and presentation layers:

- **Event-driven GPU completion (`WMTCompletionMonitor`, Unix calls 148–151)**: Replaced blocking `waitUntilCompleted()` in `CommandQueue::WaitForFinishThread()` with reference-counted `[cmdbuf addCompletedHandler:]` callbacks, eliminating per-chunk head-of-line blocking and delivering real GPU completion durations to the pacer.
- **Non-blocking async presenter (`MTLSharedEvent`)**: Removed synchronous `pcmd.waitUntilCompleted()` from `Presenter::presentThreadMain()`, capping in-flight presents at `kMaxInFlightPresents = 2` with safe external allocation tracking.
- **Real `IDXGISwapChain::GetFrameStatistics()` (Unix call 147)**: Upgraded `[drawable addPresentedHandler:]` to maintain per-`CAMetalLayer` monotonic telemetry (always-on, log printing gated by `DXMT_PRESENT_TRACE=1`).
- **4-slot `Texture::rename()` rotation + Zero-Copy External Mailbox**: Rotates 4 `TextureAllocation` slots on `DISCARD`/`FLIP_DISCARD` with zero main-queue blit copies when format/size match (`RGBA8`, `SEQUENTIAL`, MSAA fall back cleanly to internal mailbox).
- **`AdaptiveFramePacer` (`src/dxmt/dxmt_pacer.hpp`)**:
  - Fixes exact `1/120 = 0.008333s` VSync quantization slips with Apple-recommended quarter-VSync phase lead: `min(period * 0.25, 2.5ms)`.
  - `throughput` hysteresis switches between Mailbox (light) and Direct Zero-Copy (heavy).
  - `paced` hysteresis locks exact integer dividers (120 / 60 / 40 / 30 Hz).
- **Truthful waitable latency & lock decoupling**: Moved `ReleaseSemaphore(present_semaphore_)` and `frame_latency_fence_` signaling to actual GPU completion; propagated `SetMaximumFrameLatency()` to `CommandQueue::max_latency_`; moved layer sync and upscaler checks outside `d3d11_device_mutex`.

### Verified Hardware A/B Results (Stage 0–2)

| Case | Mode | `scanoutFPS` | `avgLat` | `avgSubmit` | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| Fullscreen 1080p Light (`HUD=0`) | `competitive` | **409.7** (+58.4% vs 258.7) | 4.58 ms | 0.06 ms (-96.5%) | `mbZC=120/120`, `fsQpcValid=30/30` |
| Fullscreen 1080p Light (`HUD=0`) | `throughput` (`d3`) | **465.1** (broke 120.0 lock) | 5.62 ms (was 21.69 ms) | 0.05 ms | `n83=0`, `mbZC=120/120` |
| Fullscreen 1080p Light (`HUD=1`) | `throughput` | **472.2** (`presentFPS`) | 6.42 ms | 0.02 ms | `mbZC=120/120` |
| Windowed 1080p Heavy (`HUD=0`) | `competitive` | **66.6** (+13.8% vs 58.5) | 4.55 ms | 0.06 ms | `drawableBlk=0.00ms` |
| Windowed 1080p Heavy (`HUD=0`) | `throughput` | **75.0** (+46.8% vs 51.1) | 30.70 ms | — | Auto Direct Zero-Copy (`mbActive=0`) |
| Windowed 1080p Super-Heavy | `paced` | **40.0** | 65.11 ms | — | `div=3`, `intMin=intP50=intMax=25.00ms` |
| Windowed Waitable `lat=1` | `competitive` | **247.1** | 4.37 ms | 0.08 ms | True GPU completion, `maxLat=1` |
| Windowed `RGBA8` fallback | `competitive` | **170.1** | 7.76 ms | 0.04 ms | Clean fallback (`zc=0`), 0 errors |
| 32-bit WoW64 Heaven 4.0 | `competitive` | **28.5–29.9** | 6.00 ms | 0.04 ms | Unix calls `147–151` clean, `drop=0` |

## 2. Phase 3A & 3B (Core Rendering Engine Refactor)

Auditing the frame-internal rendering path revealed five structural bottlenecks untouched by Stage 0–2:

1. **Per-resource `useResource` spam instead of `MTLResidencySet`**:
   - Every Pass emits one `UseResource` command per accessed resource, translating into thousands of per-frame Objective-C calls.
   - **Solution (Phase 3A)**: Persistent device-level `MTLResidencySet` attached to the main `MTLCommandQueue` (with graceful macOS < 15 fallback), incrementally adding/removing allocations and committing once per chunk.
2. **Legacy `MTLStorageModeManaged` on Apple Silicon UMA**:
   - Staging pools, resource initializer, and default/immutable buffers/textures still request `StorageModeManaged`, disabling direct in-process `memcpy` in `BufferAllocation::updateContents()` and forcing cross-boundary `didModifyRange:` thunks; `IMMUTABLE` resources miss lossless compression from `StorageModePrivate`.
   - **Solution (Phase 3A)**: `hasUnifiedMemory()`-driven storage policy (64-bit UMA uses `StorageModeShared` for CPU-visible uploads/dynamic buffers and `StorageModePrivate` for immutable/GPU-only resources; 32-bit WoW64 preserves `CpuPlaced`).
3. **Dropped `barrierPreRasterAfterFragmentSet` barriers**:
   - `resolveRenderPassBarrier()` currently warns `"A fragment-vertex barrier is omitted"` and clears pending barriers without splitting the RenderPass.
   - **Solution (Phase 3A)**: True RenderPass split preserving RT/DSV attachments with `LoadActionLoad`/`StoreActionStore` and explicit Fragment → PreRaster fence handoff.
4. **High Wine→Unix thunk count & single monolithic CommandBuffer per frame**:
   - Each encoder crosses the Wine→Unix boundary 15–30 times, and flushing only at `Present()` starves the GPU during first-half CPU encoding.
   - **Solution (Phase 3B)**: Whole-chunk single Unix batch encode call + adaptive mid-frame chunk kick at safe pass boundaries.
5. **$O(N^2)$ Pass Graph scanning, 64-slot fence window degradation, & presenter complexity**:
   - `flushCommands()` uses nested scanning; `kLane = 64` / `kParityLane = 256` collapses long-range dependencies via `WEAK_FENCE_MASK` into false serialization.
   - **Solution (Phase 3B)**: Linear-time pass graph merging & dependency tracking with wider/versioned tracking, plus consolidating `Presenter` into two clean orthogonal paths (Direct Zero-Copy and Async Zero-Copy Mailbox).
