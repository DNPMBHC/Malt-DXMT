# Malt-DXMT

Apple Silicon–focused rendering and presentation engine fork of [DXMT](https://github.com/3Shain/dxmt), targeting Direct3D 10/11 → Metal translation under ARM64EC Wine on macOS.

This repository tracks clean layered history:

1. **Upstream DXMT base** (`f9bff57`, LGPL-2.1+) with original submodules (`external/nvapi`, `include/native/directx`).
2. **FineWine base patchset** (shader activity reporting, window management hooks, NGX/MetalFX interop, etc.).
3. **Malt Stage 0–2 present & completion refactor** (event-driven GPU completion, non-blocking async presenter, 4-slot backbuffer rotation + zero-copy external mailbox, `AdaptiveFramePacer`, real `GetFrameStatistics()`, and E-core shader compile worker QoS).
4. **Malt Phase 3A/3B core rendering engine refactor** (Apple Silicon UMA storage model, native `MTLResidencySet`, real Fragment→PreRaster RenderPass split, whole-chunk single Unix batch encoding, linear Pass Graph & dependency tracking, mid-frame kick, and presenter consolidation).

See [docs/RENDER_ARCHITECTURE.md](docs/RENDER_ARCHITECTURE.md) for root-cause analysis, verified Stage 0–2 benchmarks, and the Phase 3A/3B roadmap.

## Key Configuration Options

- `dxmt.presentMode = competitive | throughput | paced | legacy`
  - `competitive`: async zero-copy mailbox + 2 drawables for minimal input-to-scanout latency.
  - `throughput`: hysteresis auto-switch between zero-copy mailbox (light frames) and direct zero-copy (heavy GPU-bound frames).
  - `paced`: hysteresis integer-divider frame pacing (120 / 60 / 40 / 30 Hz) with quarter-VSync phase lead in `afterMinimumDuration:`.
  - `legacy`: previous fallback behavior for A/B comparison.
- `dxmt.maxFrameLatency = 1..8`: optional override; otherwise respects `IDXGIDevice1::SetMaximumFrameLatency()`.
- `DXMT_SHADER_COMPILE_THREADS`: override background shader compiler thread count (default `clamp(cores / 2, 2, 6)` at `BELOW_NORMAL` / macOS Utility QoS).
- `DXMT_PRESENT_TRACE=1`: emit `[dxmt-present]`, `[dxmt-scanout]`, and `[dxmt-mb-prof]` telemetry.

## Build & Submodules

Clone with submodules:

```sh
git clone --recursive https://github.com/DNPMBHC/Malt-DXMT.git
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for standard Meson cross-build instructions (ARM64EC / Win64 / Win32 + Unix `winemetal.so`). Malt builds directly from this repository when `MALT_DXMT_SRC` is set or `Malt-DXMT` sits alongside the workspace.

## License & Attribution

Upstream DXMT is copyrighted by Feifan He for CodeWeavers and contributors, licensed under the **GNU Lesser General Public License v2.1 or later** — see [LICENSE](LICENSE) and [COPYING.LIB](COPYING.LIB).
All modifications in this fork remain licensed under **LGPL-2.1-or-later** unless a file states otherwise.
