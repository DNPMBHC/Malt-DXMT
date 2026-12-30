#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# Standardized DXMT presentation & kernel A/B matrix runner.
# Pass your Wine runtime, prefix, output directory, and llvm-mingw toolchain via flags or env vars.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROBE_SRC="$REPO_DIR/tools/dxmt_present_probe.c"

RUNTIME_DIR="${RUNTIME_DIR:-}"
PREFIX_DIR="${PREFIX_DIR:-}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/build/ab-results}"
LLVM_MINGW="${LLVM_MINGW:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --runtime) RUNTIME_DIR="$2"; shift 2 ;;
        --prefix) PREFIX_DIR="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --llvm-mingw) LLVM_MINGW="$2"; shift 2 ;;
        *) echo "ERROR: unknown option: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$RUNTIME_DIR" || -z "$PREFIX_DIR" ]]; then
    echo "Usage: $0 --runtime <wine-runtime-dir> --prefix <wineprefix> [--out-dir <dir>] [--llvm-mingw <bin-dir>]" >&2
    exit 2
fi

CC_BIN="x86_64-w64-mingw32-gcc"
if [[ -n "$LLVM_MINGW" ]]; then
    CC_BIN="$LLVM_MINGW/x86_64-w64-mingw32-gcc"
fi
if ! command -v "$CC_BIN" >/dev/null 2>&1 && [[ ! -x "$CC_BIN" ]]; then
    echo "ERROR: compiler not found: $CC_BIN (set --llvm-mingw or LLVM_MINGW)" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
PROBE_EXE="$OUT_DIR/dxmt_present_probe.exe"

echo "==> Compiling probe: $PROBE_EXE"
"$CC_BIN" -O2 -Wall -Wextra "$PROBE_SRC" \
    -o "$PROBE_EXE" -ld3d11 -ldxgi -ldxguid -luuid -lgdi32 -luser32

DXMT_PATH="$RUNTIME_DIR/lib/gfx-dxmt"
[[ -d "$DXMT_PATH" ]] || DXMT_PATH="$RUNTIME_DIR/lib/dxmt"

run_case() {
    local name="$1"
    local hud="$2"
    local dxmt_cfg="$3"
    shift 3
    local log="$OUT_DIR/${name}.log"
    echo "==> [$name] HUD=$hud cfg=$dxmt_cfg args=$*"
    env \
        WINEPREFIX="$PREFIX_DIR" \
        WINESERVER="$RUNTIME_DIR/bin/wineserver" \
        WINELOADER="$RUNTIME_DIR/bin/wine" \
        WINEDLLPATH="$DXMT_PATH" \
        WINEMSYNC=1 \
        WINEDEBUG=-all \
        DYLD_FALLBACK_LIBRARY_PATH="$RUNTIME_DIR/lib" \
        MTL_HUD_ENABLED="$hud" \
        FINEWINE_METAL_HUD="$hud" \
        FINEWINE_FULLSCREEN=space \
        FINEWINE_DPI_AWARE=1 \
        FINEWINE_METALFX_AUTO=0 \
        DXMT_PRESENT_TRACE=1 \
        DXMT_CONFIG="$dxmt_cfg" \
        "$RUNTIME_DIR/bin/wine" "$PROBE_EXE" "$@" >"$log" 2>&1 || true
    grep -E "^RESULT |\[dxmt-(present|scanout|mb-prof|pacer|residency|pass)\]" "$log" | tail -n 6 || true
}

# 1. Light 1080p Fullscreen HUD=0/1
run_case "fs_hud0_light_comp" 0 \
    "dxmt.presentMode=competitive;dxgi.syncInterval=0;dxgi.framebufferOnly=True;dxmt.maximumDrawableCount=2" \
    --w 1920 --h 1080 --fullscreen 1 --sync 0 --clears 40 --frames 900 --warmup 120

run_case "fs_hud0_light_thru" 0 \
    "dxmt.presentMode=throughput;dxgi.syncInterval=0;dxgi.framebufferOnly=True;dxmt.maximumDrawableCount=3" \
    --w 1920 --h 1080 --fullscreen 1 --sync 0 --clears 40 --frames 900 --warmup 120

run_case "fs_hud1_light_thru" 1 \
    "dxmt.presentMode=throughput;dxgi.syncInterval=0;dxgi.framebufferOnly=True;dxmt.maximumDrawableCount=3" \
    --w 1920 --h 1080 --fullscreen 1 --sync 0 --clears 40 --frames 900 --warmup 120

# 2. Heavy GPU 1080p Windowed HUD=0
run_case "win_hud0_heavy_comp" 0 \
    "dxmt.presentMode=competitive;dxgi.syncInterval=0;dxgi.framebufferOnly=True;dxmt.maximumDrawableCount=2" \
    --w 1920 --h 1080 --fullscreen 0 --sync 0 --clears 320 --frames 300 --warmup 60

run_case "win_hud0_heavy_thru" 0 \
    "dxmt.presentMode=throughput;dxgi.syncInterval=0;dxgi.framebufferOnly=True;dxmt.maximumDrawableCount=3" \
    --w 1920 --h 1080 --fullscreen 0 --sync 0 --clears 320 --frames 300 --warmup 60

run_case "win_hud0_heavy_paced" 0 \
    "dxmt.presentMode=paced;dxgi.framebufferOnly=True;dxmt.maximumDrawableCount=3" \
    --w 1920 --h 1080 --fullscreen 0 --sync 1 --clears 380 --frames 240 --warmup 60

# 3. Waitable SwapChain latency=1 & GetFrameStatistics
run_case "win_hud0_wait1_lat1" 0 \
    "dxmt.presentMode=competitive;dxgi.syncInterval=0;dxgi.framebufferOnly=True;dxmt.maximumDrawableCount=2" \
    --w 1920 --h 1080 --fullscreen 0 --sync 0 --waitable 1 --latency 1 --clears 40 --frames 600 --warmup 90

# 4. RGBA8 format-mismatch stability fallback
run_case "win_hud0_rgba8_comp" 0 \
    "dxmt.presentMode=competitive;dxgi.syncInterval=0;dxgi.framebufferOnly=True;dxmt.maximumDrawableCount=2" \
    --w 1920 --h 1080 --fullscreen 0 --sync 0 --rgba8 1 --clears 40 --frames 600 --warmup 90

echo "==> Done. Logs saved in $OUT_DIR"
