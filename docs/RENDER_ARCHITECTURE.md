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

## 2. Phase 3A & 3B (Completed & Verified) — Core Rendering Engine Refactor

Auditing the frame-internal rendering path revealed five structural bottlenecks untouched by Stage 0–2, all now addressed in `feat/phase3-core-render-engine`:

1. **Native `MTLResidencySet` persistent residency (`src/dxmt/dxmt_residency.{hpp,cpp}`, Unix calls `152–154`)**:
   - Attaches a device-level `MTLResidencySet` to the main `MTLCommandQueue` on macOS 15+ (graceful fallback on older OS or `DXMT_RESIDENCY_SET=0`).
   - Bypasses per-encoder `useResource` after a resource is registered once; batches adds/removes with safe reference retention before `cmdbuf.commit()`.
2. **Apple Silicon UMA storage model (`src/dxmt/dxmt_ring_bump_allocator.hpp`, `dxmt_buffer.{hpp,cpp}`, `dxmt_texture.cpp`, `dxmt_resource_initializer.cpp`, `dxmt_command_queue.cpp`)**:
   - Eliminates `MTLStorageModeManaged` (deprecated on macOS 27.0 Apple Silicon) on 64-bit UMA in favor of `StorageModeShared` with direct in-process `memcpy` (`BufferAllocationFlag::UmaCoherent`), eliminating `didModifyRange:` Wine→Unix thunks across staging pools, `ResourceInitializer` (including D24S8 uploads), and `DEFAULT` buffers while preserving `CpuPlaced` safety on 32-bit WoW64.
3. **True `barrierPreRasterAfterFragmentSet` RenderPass Split (`WMTRenderCommandSplitPass`)**:
   - Replaces dropped `"A fragment-vertex barrier is omitted"` warnings with a real encoder split inside the native command encoder, using `mtl_render_state_shadow` to replay bindings/state cleanly, preserving `resolveTexture` on the final segment, and synchronizing Fragment → PreRaster via isolated `split_fences_[4]`.
4. **Whole-chunk single Wine→Unix batch encoding (`MTLCommandBuffer_encodeBatch`, Unix call `155`)**:
   - Packs consecutive Render, Compute, Blit, Clear, Resolve, SignalEvent, and WaitEvent passes into a flat `WMTBatchPassDesc` arena encoded in **1 Unix call per chunk** (e.g., `115,200` passes in `360` calls; `1,043` passes in `120` calls on 32-bit WoW64 Heaven 4.0). Toggleable via `DXMT_BATCH_ENCODE=0`.
5. **Linear $O(N)$ Pass Graph, 512-slot Fence pool (`kParity = 8`), & adaptive Mid-Frame Kick**:
   - Doubles concurrent fence tracking capacity (`kParityLane = 512`, 256 concurrent render passes without wrap) and adds an empty-dependency fast exit in `FenceLocalityCheck`.
   - Replaces blind $O(N^2)$ scanning in `flushCommands()` with open-addressed hash tables (`clear_map`, `render_map`, `dsv_render_map`), including multi-RT allocation registration for `Resolve` folding (`DXMT_LINEAR_PASS_GRAPH=0` reverts for A/B).
   - Adds safe pass-boundary mid-frame commits (`DXMT_MIDFRAME_KICK`, default `64`, guarded against active visibility queries) with **accurate whole-frame GPU duration accumulation** in `CommandQueue::WaitForFinishThread()` across multi-CB frames.

### Verified Phase 3 Results

| Test Case | Before (Stage 0–2) | After (Phase 3A+3B) | Notes |
| --- | --- | --- | --- |
| `frag_vs_barrier` (UAV PS→VS) | `0/16` passed (`barrier omitted` warning) | **`16/16` passed** | `splits=1`, 0 warnings |
| `upload_stress` (64×64 KB/frame) | `1.769 ms` / `p99 4.344 ms` / `4.42 GB/s` | **`1.286–1.468 ms` / `p99 1.692–2.458 ms` / `5.32–6.08 GB/s`** | +20% to +38% throughput, -43% to -61% P99 |
| `draw_stress` 80p / 1,600d | `120.62 FPS` / `low1 26.89` / `max 53.12 ms` | **`130–133 FPS` / `low1 57–67` / `max 15.6–17.5 ms`** | `low1` >2×, `max` -67%, `cb=2` accumulates full-frame `gpuMs=7.95 ms` |
| `draw_stress` 128p / 3,200d | `97.04 FPS` / `low1 58.11` | **`102.32–105.37 FPS`** (+5.4% to +8.6%) | `clearFold=15360/15360`, 1 batch call/chunk |
| `win_hud0_heavy_thru` (320 clears) | 320+ Unix encoder calls/frame | **`360 calls / 115,200 passes`** | 1 Unix call per frame |
| `win_hud0_heavy_paced` (380 clears) | Exact integer-divider pacing | **`30.0 FPS` (`33.33 / 33.33 / 33.33 ms`)** | Zero jitter (auto `div=4` under thermal load) |
| 32-bit WoW64 Heaven 4.0 (2560×1440) | Clean smoke | **Clean smoke**, `avgScan=4.69`, `120 calls / 1,043 passes` | Unix calls `152–155` verified on 32-bit WoW64 |
