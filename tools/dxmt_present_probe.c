/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Malt DXMT Present & Pacing Verification Probe
 *
 * Measures wall-clock frame time distribution, waitable swapchain latency adherence,
 * and IDXGISwapChain::GetFrameStatistics() clock fidelity across windowed / fullscreen,
 * sync=0/1, light / heavy GPU clear loads, and HUD=0/1 conditions.
 */
#define COBJMACROS
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_3.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_DESTROY) { PostQuitMessage(0); return 0; }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

int main(int argc, char **argv) {
    int width = 1920, height = 1080, sync_interval = 0, waitable = 0, max_latency = 0;
    int fullscreen = 0, frames_target = 900, warmup = 120, clear_repeats = 40;
    int use_rgba8 = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--w") && i + 1 < argc) width = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--h") && i + 1 < argc) height = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sync") && i + 1 < argc) sync_interval = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--waitable") && i + 1 < argc) waitable = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--latency") && i + 1 < argc) max_latency = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fullscreen") && i + 1 < argc) fullscreen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc) frames_target = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--clears") && i + 1 < argc) clear_repeats = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rgba8") && i + 1 < argc) use_rgba8 = atoi(argv[++i]);
    }

    WNDCLASSA wc = {0};
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = GetModuleHandleA(NULL);
    wc.lpszClassName = "MaltDXMTPresentProbe";
    RegisterClassA(&wc);

    DWORD style = fullscreen ? WS_POPUP : WS_OVERLAPPEDWINDOW;
    RECT rc = {0, 0, width, height};
    AdjustWindowRect(&rc, style, FALSE);
    HWND hwnd = CreateWindowA(wc.lpszClassName, "Malt DXMT Present Probe", style | WS_VISIBLE,
                              CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top,
                              NULL, NULL, wc.hInstance, NULL);
    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);

    DXGI_SWAP_CHAIN_DESC sd = {0};
    sd.BufferCount = 3;
    sd.BufferDesc.Width = (UINT)width;
    sd.BufferDesc.Height = (UINT)height;
    sd.BufferDesc.Format = use_rgba8 ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_B8G8R8A8_UNORM;
    sd.BufferDesc.RefreshRate.Numerator = 120;
    sd.BufferDesc.RefreshRate.Denominator = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hwnd;
    sd.SampleDesc.Count = 1;
    sd.Windowed = !fullscreen;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH |
               (waitable ? DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT : 0);

    D3D_FEATURE_LEVEL fl;
    IDXGISwapChain *sc = NULL;
    ID3D11Device *dev = NULL;
    ID3D11DeviceContext *ctx = NULL;
    HRESULT hr = D3D11CreateDeviceAndSwapChain(
        NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, 0, NULL, 0,
        D3D11_SDK_VERSION, &sd, &sc, &dev, &fl, &ctx
    );
    if (FAILED(hr)) {
        sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
        sd.BufferCount = 2;
        hr = D3D11CreateDeviceAndSwapChain(
            NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, 0, NULL, 0,
            D3D11_SDK_VERSION, &sd, &sc, &dev, &fl, &ctx
        );
    }
    if (FAILED(hr)) {
        fprintf(stderr, "D3D11CreateDeviceAndSwapChain failed: 0x%lx\n", (unsigned long)hr);
        return 1;
    }

    HANDLE wait_handle = NULL;
    UINT queried_dev_lat = 0;
    if (waitable) {
        IDXGISwapChain2 *sc2 = NULL;
        if (SUCCEEDED(IDXGISwapChain_QueryInterface(sc, &IID_IDXGISwapChain2, (void **)&sc2))) {
            if (max_latency > 0) IDXGISwapChain2_SetMaximumFrameLatency(sc2, (UINT)max_latency);
            wait_handle = IDXGISwapChain2_GetFrameLatencyWaitableObject(sc2);
            IDXGISwapChain2_Release(sc2);
        }
    } else if (max_latency > 0) {
        IDXGIDevice1 *dxgi1 = NULL;
        if (SUCCEEDED(ID3D11Device_QueryInterface(dev, &IID_IDXGIDevice1, (void **)&dxgi1))) {
            IDXGIDevice1_SetMaximumFrameLatency(dxgi1, (UINT)max_latency);
            IDXGIDevice1_Release(dxgi1);
        }
    }
    {
        IDXGIDevice1 *dxgi1 = NULL;
        if (SUCCEEDED(ID3D11Device_QueryInterface(dev, &IID_IDXGIDevice1, (void **)&dxgi1))) {
            IDXGIDevice1_GetMaximumFrameLatency(dxgi1, &queried_dev_lat);
            IDXGIDevice1_Release(dxgi1);
        }
    }

    ID3D11Texture2D *bb = NULL;
    ID3D11RenderTargetView *rtv = NULL;
    IDXGISwapChain_GetBuffer(sc, 0, &IID_ID3D11Texture2D, (void **)&bb);
    ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)bb, NULL, &rtv);
    ID3D11Texture2D_Release(bb);

    LARGE_INTEGER freq, t_prev, t_cur, t_start, t_end;
    QueryPerformanceFrequency(&freq);
    double *dts = (double *)calloc((size_t)frames_target, sizeof(double));
    int total = warmup + frames_target;
    MSG msg;
    int recorded = 0;

    DXGI_FRAME_STATISTICS fs_first = {0}, fs_last = {0};
    int fs_has_first = 0, fs_valid_qpc = 0, fs_qpc_monotonic = 0;
    LONGLONG prev_sync_qpc = 0;

    QueryPerformanceCounter(&t_prev);
    t_start = t_prev;
    for (int i = 0; i < total; i++) {
        while (PeekMessageA(&msg, NULL, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        if (wait_handle) WaitForSingleObjectEx(wait_handle, 1000, FALSE);
        ID3D11DeviceContext_OMSetRenderTargets(ctx, 1, &rtv, NULL);
        float phase = (float)(i % 256) / 255.0f;
        for (int c = 0; c < clear_repeats; c++) {
            float color[4] = { phase, (float)(c & 1) * 0.25f + 0.1f, 1.0f - phase, 1.0f };
            ID3D11DeviceContext_ClearRenderTargetView(ctx, rtv, color);
        }
        IDXGISwapChain_Present(sc, (UINT)sync_interval, 0);
        QueryPerformanceCounter(&t_cur);
        if (i == warmup) t_start = t_cur;
        if (i >= warmup) {
            dts[recorded++] = (double)(t_cur.QuadPart - t_prev.QuadPart) * 1000.0 / (double)freq.QuadPart;
            if ((i - warmup) % 30 == 0) {
                DXGI_FRAME_STATISTICS st = {0};
                if (SUCCEEDED(IDXGISwapChain_GetFrameStatistics(sc, &st))) {
                    if (!fs_has_first && st.SyncQPCTime.QuadPart > 0) {
                        fs_first = st;
                        fs_has_first = 1;
                    }
                    if (st.SyncQPCTime.QuadPart > 0) {
                        fs_valid_qpc++;
                        if (prev_sync_qpc > 0 && st.SyncQPCTime.QuadPart > prev_sync_qpc)
                            fs_qpc_monotonic++;
                        prev_sync_qpc = st.SyncQPCTime.QuadPart;
                        fs_last = st;
                    }
                }
            }
        }
        t_prev = t_cur;
    }
    t_end = t_cur;
    double elapsed_s = (double)(t_end.QuadPart - t_start.QuadPart) / (double)freq.QuadPart;
    double wall_fps = elapsed_s > 0.0 ? (double)(recorded - 1) / elapsed_s : 0.0;
    qsort(dts, (size_t)recorded, sizeof(double), cmp_double);
    double p50 = dts[recorded / 2];
    double p95 = dts[(int)(recorded * 0.95)];
    double p99 = dts[(int)(recorded * 0.99)];
    double mx = dts[recorded - 1];
    double mn = dts[0];
    int lt8 = 0, n83 = 0, n16 = 0, n25 = 0;
    for (int i = 0; i < recorded; i++) {
        if (dts[i] < 8.0) lt8++;
        else if (dts[i] <= 8.7) n83++;
        else if (dts[i] >= 16.0 && dts[i] <= 17.3) n16++;
        else if (dts[i] >= 24.3 && dts[i] <= 25.7) n25++;
    }
    int low1_n = recorded / 100;
    if (low1_n < 1) low1_n = 1;
    double low1_sum = 0;
    for (int i = recorded - low1_n; i < recorded; i++) low1_sum += dts[i];
    double low1_fps = 1000.0 / (low1_sum / low1_n);

    double qpc_span_ms = (fs_has_first && fs_last.SyncQPCTime.QuadPart > fs_first.SyncQPCTime.QuadPart)
        ? (double)(fs_last.SyncQPCTime.QuadPart - fs_first.SyncQPCTime.QuadPart) * 1000.0 / (double)freq.QuadPart
        : 0.0;

    printf("RESULT w=%d h=%d fmt=%s sync=%d wait=%d lat=%d devLat=%u fs=%d clears=%d n=%d "
           "wallFPS=%.2f low1=%.2f min=%.2f p50=%.2f p95=%.2f p99=%.2f max=%.2f "
           "lt8=%d n83=%d n16=%d n25=%d fsQpcValid=%d fsQpcMono=%d fsSpanMs=%.1f fsPres=%u fsSync=%u\n",
           width, height, use_rgba8 ? "RGBA8" : "BGRA8", sync_interval, waitable, max_latency,
           queried_dev_lat, fullscreen, clear_repeats, recorded,
           wall_fps, low1_fps, mn, p50, p95, p99, mx,
           lt8, n83, n16, n25, fs_valid_qpc, fs_qpc_monotonic, qpc_span_ms,
           fs_last.PresentCount, fs_last.SyncRefreshCount);
    fflush(stdout);

    if (wait_handle) CloseHandle(wait_handle);
    ID3D11RenderTargetView_Release(rtv);
    ID3D11DeviceContext_Release(ctx);
    ID3D11Device_Release(dev);
    IDXGISwapChain_Release(sc);
    DestroyWindow(hwnd);
    free(dts);
    return 0;
}
