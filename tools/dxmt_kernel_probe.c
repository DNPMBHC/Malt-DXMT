/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * Malt-DXMT Core Rendering Engine Kernel Stress & Correctness Probe
 *
 * Tests Phase 3A/3B bottlenecks directly:
 *   1. draw_stress: multi-pass, high draw-call, many bound textures/buffers,
 *      frequent UpdateSubresource + Map(WRITE_DISCARD) -> exposes useResource,
 *      StorageModeManaged/didModifyRange, O(N^2) pass graph, and 1-CB bubble.
 *   2. frag_vs_barrier: same-pass Fragment UAV write -> Vertex UAV read hazard
 *      verification via staging readback (exposes dropped barrierPreRasterAfterFragmentSet).
 *   3. upload_stress: CPU->GPU DEFAULT buffer UpdateSubresource & DYNAMIC Map(DISCARD)
 *      throughput (exposes StorageModeManaged vs StorageModeShared memcpy).
 */
#define COBJMACROS
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_3.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef HRESULT (WINAPI *PFN_D3DCompile)(
    LPCVOID pSrcData, SIZE_T SrcDataSize, LPCSTR pSourceName,
    const void *pDefines, void *pInclude, LPCSTR pEntrypoint,
    LPCSTR pTarget, UINT Flags1, UINT Flags2,
    ID3DBlob **ppCode, ID3DBlob **ppErrorMsgs);

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_DESTROY) { PostQuitMessage(0); return 0; }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

static ID3DBlob *compile_hlsl(PFN_D3DCompile pCompile, const char *src, const char *entry, const char *target) {
    ID3DBlob *code = NULL, *err = NULL;
    HRESULT hr = pCompile(src, strlen(src), "probe.hlsl", NULL, NULL, entry, target, 0, 0, &code, &err);
    if (FAILED(hr)) {
        fprintf(stderr, "HLSL compile failed (%s/%s): 0x%lx %s\n",
                entry, target, (unsigned long)hr,
                err ? (const char *)ID3D10Blob_GetBufferPointer(err) : "");
        if (err) ID3D10Blob_Release(err);
        return NULL;
    }
    if (err) ID3D10Blob_Release(err);
    return code;
}

static const char *kDrawStressHLSL =
    "cbuffer CB : register(b0) { float4 tint; float4 params; };\n"
    "Texture2D<float4> tex0 : register(t0);\n"
    "Texture2D<float4> tex1 : register(t1);\n"
    "SamplerState samp0 : register(s0);\n"
    "struct VSOut { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };\n"
    "VSOut VSMain(uint vid : SV_VertexID) {\n"
    "    float2 pts[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };\n"
    "    VSOut o;\n"
    "    float s = 0.05 + 0.02 * params.x;\n"
    "    o.pos = float4(pts[vid] * s + float2(params.y, params.z), 0.0, 1.0);\n"
    "    o.uv = pts[vid] * 0.5 + 0.5;\n"
    "    return o;\n"
    "}\n"
    "float4 PSMain(VSOut i) : SV_TARGET {\n"
    "    float4 a = tex0.Sample(samp0, i.uv + params.w);\n"
    "    float4 b = tex1.Sample(samp0, i.uv);\n"
    "    return (a * 0.5 + b * 0.5) * tint;\n"
    "}\n";

static const char *kBarrierWriteHLSL =
    "RWStructuredBuffer<uint> uavBuf : register(u1);\n"
    "cbuffer CB : register(b0) { uint4 magic; };\n"
    "struct VSOut { float4 pos : SV_POSITION; };\n"
    "VSOut VSWrite(uint vid : SV_VertexID) {\n"
    "    float2 pts[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };\n"
    "    VSOut o; o.pos = float4(pts[vid], 0.0, 1.0); return o;\n"
    "}\n"
    "float4 PSWrite(VSOut i) : SV_TARGET {\n"
    "    if (uint(i.pos.x) == 0 && uint(i.pos.y) == 0) { uavBuf[0] = magic.x; }\n"
    "    return float4(0.1, 0.2, 0.3, 1.0);\n"
    "}\n";

static const char *kBarrierReadHLSL =
    "StructuredBuffer<uint> srvBuf : register(t0);\n"
    "struct VSOut { float4 pos : SV_POSITION; nointerpolation uint val : TEXCOORD0; };\n"
    "VSOut VSRead(uint vid : SV_VertexID) {\n"
    "    float2 pts[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };\n"
    "    VSOut o; o.pos = float4(pts[vid], 0.0, 1.0); o.val = srvBuf[0]; return o;\n"
    "}\n"
    "float4 PSRead(VSOut i) : SV_TARGET {\n"
    "    uint v = i.val;\n"
    "    return float4(\n"
    "        float((v >> 0) & 255u) / 255.0,\n"
    "        float((v >> 8) & 255u) / 255.0,\n"
    "        float((v >> 16) & 255u) / 255.0,\n"
    "        float((v >> 24) & 255u) / 255.0\n"
    "    );\n"
    "}\n";

static int run_barrier_test(ID3D11Device *dev, ID3D11DeviceContext *ctx, PFN_D3DCompile pCompile, int iters) {
    ID3DBlob *vsW = compile_hlsl(pCompile, kBarrierWriteHLSL, "VSWrite", "vs_5_0");
    ID3DBlob *psW = compile_hlsl(pCompile, kBarrierWriteHLSL, "PSWrite", "ps_5_0");
    ID3DBlob *vsR = compile_hlsl(pCompile, kBarrierReadHLSL, "VSRead", "vs_5_0");
    ID3DBlob *psR = compile_hlsl(pCompile, kBarrierReadHLSL, "PSRead", "ps_5_0");
    if (!vsW || !psW || !vsR || !psR) return 2;

    ID3D11VertexShader *pVSW = NULL, *pVSR = NULL;
    ID3D11PixelShader *pPSW = NULL, *pPSR = NULL;
    ID3D11Device_CreateVertexShader(dev, ID3D10Blob_GetBufferPointer(vsW), ID3D10Blob_GetBufferSize(vsW), NULL, &pVSW);
    ID3D11Device_CreatePixelShader(dev, ID3D10Blob_GetBufferPointer(psW), ID3D10Blob_GetBufferSize(psW), NULL, &pPSW);
    ID3D11Device_CreateVertexShader(dev, ID3D10Blob_GetBufferPointer(vsR), ID3D10Blob_GetBufferSize(vsR), NULL, &pVSR);
    ID3D11Device_CreatePixelShader(dev, ID3D10Blob_GetBufferPointer(psR), ID3D10Blob_GetBufferSize(psR), NULL, &pPSR);
    ID3D10Blob_Release(vsW); ID3D10Blob_Release(psW);
    ID3D10Blob_Release(vsR); ID3D10Blob_Release(psR);

    D3D11_TEXTURE2D_DESC td = {0};
    td.Width = 64; td.Height = 64; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_RENDER_TARGET;
    ID3D11Texture2D *rt = NULL, *st = NULL;
    ID3D11Device_CreateTexture2D(dev, &td, NULL, &rt);
    td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ID3D11Device_CreateTexture2D(dev, &td, NULL, &st);
    ID3D11RenderTargetView *rtv = NULL;
    ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)rt, NULL, &rtv);

    D3D11_BUFFER_DESC bd = {0};
    bd.ByteWidth = 64; bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    bd.StructureByteStride = 4;
    uint32_t init_zero[16] = {0};
    D3D11_SUBRESOURCE_DATA init = { init_zero, 0, 0 };
    ID3D11Buffer *buf = NULL;
    ID3D11Device_CreateBuffer(dev, &bd, &init, &buf);

    D3D11_UNORDERED_ACCESS_VIEW_DESC uavd = {0};
    uavd.Format = DXGI_FORMAT_UNKNOWN; uavd.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    uavd.Buffer.NumElements = 16;
    ID3D11UnorderedAccessView *uav = NULL;
    ID3D11Device_CreateUnorderedAccessView(dev, (ID3D11Resource *)buf, &uavd, &uav);

    D3D11_SHADER_RESOURCE_VIEW_DESC srvd = {0};
    srvd.Format = DXGI_FORMAT_UNKNOWN; srvd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    srvd.Buffer.NumElements = 16;
    ID3D11ShaderResourceView *srv = NULL;
    ID3D11Device_CreateShaderResourceView(dev, (ID3D11Resource *)buf, &srvd, &srv);

    D3D11_BUFFER_DESC cbd = {0};
    cbd.ByteWidth = 16; cbd.Usage = D3D11_USAGE_DYNAMIC;
    cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ID3D11Buffer *cb = NULL;
    ID3D11Device_CreateBuffer(dev, &cbd, NULL, &cb);

    D3D11_VIEWPORT vp = { 0, 0, 64, 64, 0, 1 };
    int passed = 0, failed = 0;
    uint32_t last_got = 0, last_exp = 0;
    for (int i = 1; i <= iters; i++) {
        uint32_t magic = 0xAA000000u | (uint32_t)((i * 73u + 19u) & 0xFFu)
                       | (uint32_t)(((i * 37u + 5u) & 0xFFu) << 8)
                       | (uint32_t)(((i * 91u + 13u) & 0xFFu) << 16);
        D3D11_MAPPED_SUBRESOURCE m = {0};
        if (SUCCEEDED(ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
            uint32_t vals[4] = { magic, 0, 0, 0 };
            memcpy(m.pData, vals, 16);
            ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)cb, 0);
        }

        float clr[4] = { 0, 0, 0, 1 };
        ID3D11DeviceContext_ClearRenderTargetView(ctx, rtv, clr);
        ID3D11DeviceContext_RSSetViewports(ctx, 1, &vp);
        ID3D11DeviceContext_IASetPrimitiveTopology(ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        /* Draw 1: Fragment shader writes magic to uavBuf[0] */
        ID3D11ShaderResourceView *null_srv = NULL;
        ID3D11DeviceContext_VSSetShaderResources(ctx, 0, 1, &null_srv);
        ID3D11DeviceContext_OMSetRenderTargetsAndUnorderedAccessViews(ctx, 1, &rtv, NULL, 1, 1, &uav, NULL);
        ID3D11DeviceContext_VSSetShader(ctx, pVSW, NULL, 0);
        ID3D11DeviceContext_PSSetShader(ctx, pPSW, NULL, 0);
        ID3D11DeviceContext_PSSetConstantBuffers(ctx, 0, 1, &cb);
        ID3D11DeviceContext_Draw(ctx, 3, 0);

        /* Draw 2: SAME render target (no clear/pass change), Vertex shader reads srvBuf[0] */
        ID3D11UnorderedAccessView *null_uav = NULL;
        ID3D11DeviceContext_OMSetRenderTargetsAndUnorderedAccessViews(ctx, 1, &rtv, NULL, 1, 1, &null_uav, NULL);
        ID3D11DeviceContext_VSSetShaderResources(ctx, 0, 1, &srv);
        ID3D11DeviceContext_VSSetShader(ctx, pVSR, NULL, 0);
        ID3D11DeviceContext_PSSetShader(ctx, pPSR, NULL, 0);
        ID3D11DeviceContext_Draw(ctx, 3, 0);

        ID3D11DeviceContext_CopyResource(ctx, (ID3D11Resource *)st, (ID3D11Resource *)rt);
        D3D11_MAPPED_SUBRESOURCE mr = {0};
        if (SUCCEEDED(ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)st, 0, D3D11_MAP_READ, 0, &mr))) {
            const uint8_t *px = (const uint8_t *)mr.pData;
            uint32_t got = (uint32_t)px[0] | ((uint32_t)px[1] << 8) | ((uint32_t)px[2] << 16) | ((uint32_t)px[3] << 24);
            ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)st, 0);
            last_got = got; last_exp = magic;
            if (got == magic) passed++;
            else {
                failed++;
                if (failed <= 5) fprintf(stderr, "BARRIER MISMATCH iter=%d exp=0x%08x got=0x%08x\n", i, magic, got);
            }
        } else {
            failed++;
        }
    }
    printf("KERNEL_RESULT mode=frag_vs_barrier iters=%d passed=%d failed=%d lastExp=0x%08x lastGot=0x%08x\n",
           iters, passed, failed, last_exp, last_got);
    fflush(stdout);
    ID3D11Buffer_Release(cb);
    ID3D11ShaderResourceView_Release(srv);
    ID3D11UnorderedAccessView_Release(uav);
    ID3D11Buffer_Release(buf);
    ID3D11RenderTargetView_Release(rtv);
    ID3D11Texture2D_Release(st);
    ID3D11Texture2D_Release(rt);
    ID3D11VertexShader_Release(pVSW); ID3D11PixelShader_Release(pPSW);
    ID3D11VertexShader_Release(pVSR); ID3D11PixelShader_Release(pPSR);
    return failed == 0 ? 0 : 1;
}

static const char *kBarrierFragReadHLSL =
    "StructuredBuffer<uint> srvBuf : register(t0);\n"
    "struct VSOut { float4 pos : SV_POSITION; };\n"
    "VSOut VSFragRead(uint vid : SV_VertexID) {\n"
    "    float2 pts[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };\n"
    "    VSOut o; o.pos = float4(pts[vid], 0.0, 1.0); return o;\n"
    "}\n"
    "float4 PSFragRead(VSOut i) : SV_TARGET {\n"
    "    uint v = srvBuf[0];\n"
    "    return float4(\n"
    "        float((v >> 0) & 255u) / 255.0,\n"
    "        float((v >> 8) & 255u) / 255.0,\n"
    "        float((v >> 16) & 255u) / 255.0,\n"
    "        float((v >> 24) & 255u) / 255.0\n"
    "    );\n"
    "}\n";

static int run_frag_frag_barrier_test(ID3D11Device *dev, ID3D11DeviceContext *ctx, PFN_D3DCompile pCompile, int iters) {
    ID3DBlob *vsW = compile_hlsl(pCompile, kBarrierWriteHLSL, "VSWrite", "vs_5_0");
    ID3DBlob *psW = compile_hlsl(pCompile, kBarrierWriteHLSL, "PSWrite", "ps_5_0");
    ID3DBlob *vsR = compile_hlsl(pCompile, kBarrierFragReadHLSL, "VSFragRead", "vs_5_0");
    ID3DBlob *psR = compile_hlsl(pCompile, kBarrierFragReadHLSL, "PSFragRead", "ps_5_0");
    if (!vsW || !psW || !vsR || !psR) return 2;

    ID3D11VertexShader *pVSW = NULL, *pVSR = NULL;
    ID3D11PixelShader *pPSW = NULL, *pPSR = NULL;
    ID3D11Device_CreateVertexShader(dev, ID3D10Blob_GetBufferPointer(vsW), ID3D10Blob_GetBufferSize(vsW), NULL, &pVSW);
    ID3D11Device_CreatePixelShader(dev, ID3D10Blob_GetBufferPointer(psW), ID3D10Blob_GetBufferSize(psW), NULL, &pPSW);
    ID3D11Device_CreateVertexShader(dev, ID3D10Blob_GetBufferPointer(vsR), ID3D10Blob_GetBufferSize(vsR), NULL, &pVSR);
    ID3D11Device_CreatePixelShader(dev, ID3D10Blob_GetBufferPointer(psR), ID3D10Blob_GetBufferSize(psR), NULL, &pPSR);
    ID3D10Blob_Release(vsW); ID3D10Blob_Release(psW);
    ID3D10Blob_Release(vsR); ID3D10Blob_Release(psR);

    D3D11_TEXTURE2D_DESC td = {0};
    td.Width = 64; td.Height = 64; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_RENDER_TARGET;
    ID3D11Texture2D *rt = NULL, *st = NULL;
    ID3D11Device_CreateTexture2D(dev, &td, NULL, &rt);
    td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ID3D11Device_CreateTexture2D(dev, &td, NULL, &st);
    ID3D11RenderTargetView *rtv = NULL;
    ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)rt, NULL, &rtv);

    D3D11_BUFFER_DESC bd = {0};
    bd.ByteWidth = 64; bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    bd.StructureByteStride = 4;
    uint32_t init_zero[16] = {0};
    D3D11_SUBRESOURCE_DATA init = { init_zero, 0, 0 };
    ID3D11Buffer *buf = NULL;
    ID3D11Device_CreateBuffer(dev, &bd, &init, &buf);

    D3D11_UNORDERED_ACCESS_VIEW_DESC uavd = {0};
    uavd.Format = DXGI_FORMAT_UNKNOWN; uavd.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    uavd.Buffer.NumElements = 16;
    ID3D11UnorderedAccessView *uav = NULL;
    ID3D11Device_CreateUnorderedAccessView(dev, (ID3D11Resource *)buf, &uavd, &uav);

    D3D11_SHADER_RESOURCE_VIEW_DESC srvd = {0};
    srvd.Format = DXGI_FORMAT_UNKNOWN; srvd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    srvd.Buffer.NumElements = 16;
    ID3D11ShaderResourceView *srv = NULL;
    ID3D11Device_CreateShaderResourceView(dev, (ID3D11Resource *)buf, &srvd, &srv);

    D3D11_BUFFER_DESC cbd = {0};
    cbd.ByteWidth = 16; cbd.Usage = D3D11_USAGE_DYNAMIC;
    cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ID3D11Buffer *cb = NULL;
    ID3D11Device_CreateBuffer(dev, &cbd, NULL, &cb);

    D3D11_VIEWPORT vp = { 0, 0, 64, 64, 0, 1 };
    int passed = 0, failed = 0;
    uint32_t last_got = 0, last_exp = 0;
    for (int i = 1; i <= iters; i++) {
        uint32_t magic = 0xFF000000u | (uint32_t)((i * 61u + 29u) & 0xFFu)
                       | (uint32_t)(((i * 43u + 17u) & 0xFFu) << 8)
                       | (uint32_t)(((i * 83u + 7u) & 0xFFu) << 16);
        D3D11_MAPPED_SUBRESOURCE m = {0};
        if (SUCCEEDED(ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
            uint32_t vals[4] = { magic, 0, 0, 0 };
            memcpy(m.pData, vals, 16);
            ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)cb, 0);
        }
        float clr[4] = { 0, 0, 0, 1 };
        ID3D11DeviceContext_ClearRenderTargetView(ctx, rtv, clr);
        ID3D11DeviceContext_RSSetViewports(ctx, 1, &vp);
        ID3D11DeviceContext_IASetPrimitiveTopology(ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        ID3D11ShaderResourceView *null_srv = NULL;
        ID3D11DeviceContext_PSSetShaderResources(ctx, 0, 1, &null_srv);
        ID3D11DeviceContext_OMSetRenderTargetsAndUnorderedAccessViews(ctx, 1, &rtv, NULL, 1, 1, &uav, NULL);
        ID3D11DeviceContext_VSSetShader(ctx, pVSW, NULL, 0);
        ID3D11DeviceContext_PSSetShader(ctx, pPSW, NULL, 0);
        ID3D11DeviceContext_PSSetConstantBuffers(ctx, 0, 1, &cb);
        ID3D11DeviceContext_Draw(ctx, 3, 0);

        ID3D11UnorderedAccessView *null_uav = NULL;
        ID3D11DeviceContext_OMSetRenderTargetsAndUnorderedAccessViews(ctx, 1, &rtv, NULL, 1, 1, &null_uav, NULL);
        ID3D11DeviceContext_PSSetShaderResources(ctx, 0, 1, &srv);
        ID3D11DeviceContext_VSSetShader(ctx, pVSR, NULL, 0);
        ID3D11DeviceContext_PSSetShader(ctx, pPSR, NULL, 0);
        ID3D11DeviceContext_Draw(ctx, 3, 0);

        ID3D11DeviceContext_CopyResource(ctx, (ID3D11Resource *)st, (ID3D11Resource *)rt);
        D3D11_MAPPED_SUBRESOURCE mr = {0};
        if (SUCCEEDED(ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)st, 0, D3D11_MAP_READ, 0, &mr))) {
            /* Sample pixel (32, 32) — far from pixel (0, 0) where Draw 1 wrote uavBuf[0]. */
            const uint8_t *px = (const uint8_t *)mr.pData + 32u * mr.RowPitch + 32u * 4u;
            uint32_t got = (uint32_t)px[0] | ((uint32_t)px[1] << 8) | ((uint32_t)px[2] << 16) | ((uint32_t)px[3] << 24);
            ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)st, 0);
            last_got = got; last_exp = magic;
            if (got == magic) passed++;
            else {
                failed++;
                if (failed <= 5) fprintf(stderr, "FRAG_FRAG MISMATCH iter=%d exp=0x%08x got=0x%08x\n", i, magic, got);
            }
        } else failed++;
    }
    printf("KERNEL_RESULT mode=frag_frag_barrier iters=%d passed=%d failed=%d lastExp=0x%08x lastGot=0x%08x\n",
           iters, passed, failed, last_exp, last_got);
    fflush(stdout);
    ID3D11Buffer_Release(cb);
    ID3D11ShaderResourceView_Release(srv);
    ID3D11UnorderedAccessView_Release(uav);
    ID3D11Buffer_Release(buf);
    ID3D11RenderTargetView_Release(rtv);
    ID3D11Texture2D_Release(st);
    ID3D11Texture2D_Release(rt);
    ID3D11VertexShader_Release(pVSW); ID3D11PixelShader_Release(pPSW);
    ID3D11VertexShader_Release(pVSR); ID3D11PixelShader_Release(pPSR);
    return failed == 0 ? 0 : 1;
}

static int run_msaa_resolve_test(ID3D11Device *dev, ID3D11DeviceContext *ctx, PFN_D3DCompile pCompile, int iters) {
    static const char *kFillHLSL =
        "cbuffer CB : register(b0) { float4 col; };\n"
        "float4 VSMain(uint vid : SV_VertexID) : SV_POSITION {\n"
        "    float2 pts[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };\n"
        "    return float4(pts[vid], 0.0, 1.0);\n"
        "}\n"
        "float4 PSMain() : SV_TARGET { return col; }\n";
    ID3DBlob *vsb = compile_hlsl(pCompile, kFillHLSL, "VSMain", "vs_5_0");
    ID3DBlob *psb = compile_hlsl(pCompile, kFillHLSL, "PSMain", "ps_5_0");
    if (!vsb || !psb) return 2;
    ID3D11VertexShader *vs = NULL;
    ID3D11PixelShader *ps = NULL;
    ID3D11Device_CreateVertexShader(dev, ID3D10Blob_GetBufferPointer(vsb), ID3D10Blob_GetBufferSize(vsb), NULL, &vs);
    ID3D11Device_CreatePixelShader(dev, ID3D10Blob_GetBufferPointer(psb), ID3D10Blob_GetBufferSize(psb), NULL, &ps);
    ID3D10Blob_Release(vsb); ID3D10Blob_Release(psb);

    D3D11_TEXTURE2D_DESC td = {0};
    td.Width = 64; td.Height = 64; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 4;
    td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_RENDER_TARGET;
    ID3D11Texture2D *msaa = NULL, *resolved = NULL, *st = NULL;
    ID3D11Device_CreateTexture2D(dev, &td, NULL, &msaa);
    td.SampleDesc.Count = 1;
    ID3D11Device_CreateTexture2D(dev, &td, NULL, &resolved);
    td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ID3D11Device_CreateTexture2D(dev, &td, NULL, &st);
    ID3D11RenderTargetView *rtv = NULL;
    ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)msaa, NULL, &rtv);

    D3D11_BUFFER_DESC cbd = {0};
    cbd.ByteWidth = 16; cbd.Usage = D3D11_USAGE_DYNAMIC;
    cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ID3D11Buffer *cb = NULL;
    ID3D11Device_CreateBuffer(dev, &cbd, NULL, &cb);

    D3D11_VIEWPORT vp = { 0, 0, 64, 64, 0, 1 };
    int passed = 0, failed = 0;
    for (int i = 1; i <= iters; i++) {
        uint8_t r = (uint8_t)((i * 53 + 11) & 255);
        uint8_t g = (uint8_t)((i * 97 + 23) & 255);
        uint8_t b = (uint8_t)((i * 29 + 41) & 255);
        uint8_t a = 255;
        D3D11_MAPPED_SUBRESOURCE m = {0};
        if (SUCCEEDED(ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
            float vals[4] = { r / 255.0f, g / 255.0f, b / 255.0f, 1.0f };
            memcpy(m.pData, vals, 16);
            ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)cb, 0);
        }
        float clr[4] = { 0, 0, 0, 1 };
        ID3D11DeviceContext_ClearRenderTargetView(ctx, rtv, clr);
        ID3D11DeviceContext_OMSetRenderTargets(ctx, 1, &rtv, NULL);
        ID3D11DeviceContext_RSSetViewports(ctx, 1, &vp);
        ID3D11DeviceContext_IASetPrimitiveTopology(ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ID3D11DeviceContext_VSSetShader(ctx, vs, NULL, 0);
        ID3D11DeviceContext_PSSetShader(ctx, ps, NULL, 0);
        ID3D11DeviceContext_PSSetConstantBuffers(ctx, 0, 1, &cb);
        ID3D11DeviceContext_Draw(ctx, 3, 0);
        ID3D11DeviceContext_ResolveSubresource(ctx, (ID3D11Resource *)resolved, 0, (ID3D11Resource *)msaa, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
        ID3D11DeviceContext_CopyResource(ctx, (ID3D11Resource *)st, (ID3D11Resource *)resolved);
        D3D11_MAPPED_SUBRESOURCE mr = {0};
        if (SUCCEEDED(ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)st, 0, D3D11_MAP_READ, 0, &mr))) {
            const uint8_t *px = (const uint8_t *)mr.pData;
            int dr = abs((int)px[0] - (int)r), dg = abs((int)px[1] - (int)g), db = abs((int)px[2] - (int)b), da = abs((int)px[3] - (int)a);
            ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)st, 0);
            if (dr <= 2 && dg <= 2 && db <= 2 && da <= 2) passed++;
            else {
                failed++;
                if (failed <= 5) fprintf(stderr, "MSAA MISMATCH iter=%d exp=(%u,%u,%u,%u) got=(%u,%u,%u,%u)\n", i, r, g, b, a, px[0], px[1], px[2], px[3]);
            }
        } else failed++;
    }
    printf("KERNEL_RESULT mode=msaa_resolve iters=%d passed=%d failed=%d\n", iters, passed, failed);
    fflush(stdout);
    ID3D11Buffer_Release(cb);
    ID3D11RenderTargetView_Release(rtv);
    ID3D11Texture2D_Release(st);
    ID3D11Texture2D_Release(resolved);
    ID3D11Texture2D_Release(msaa);
    ID3D11VertexShader_Release(vs);
    ID3D11PixelShader_Release(ps);
    return failed == 0 ? 0 : 1;
}

static int run_upload_stress(ID3D11Device *dev, ID3D11DeviceContext *ctx, int frames, int warmup, int updates, int buf_kb) {
    UINT bytes = (UINT)buf_kb * 1024u;
    uint8_t *src = (uint8_t *)malloc(bytes);
    for (UINT i = 0; i < bytes; i++) src[i] = (uint8_t)(i * 31u + 7u);

    D3D11_BUFFER_DESC bd_def = {0};
    bd_def.ByteWidth = bytes; bd_def.Usage = D3D11_USAGE_DEFAULT;
    bd_def.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    if (bd_def.ByteWidth > 65536u) bd_def.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    ID3D11Buffer *def_bufs[8] = {0};
    for (int i = 0; i < 8; i++) {
        D3D11_SUBRESOURCE_DATA init = { src, 0, 0 };
        ID3D11Device_CreateBuffer(dev, &bd_def, &init, &def_bufs[i]);
    }

    D3D11_BUFFER_DESC bd_dyn = {0};
    bd_dyn.ByteWidth = bytes; bd_dyn.Usage = D3D11_USAGE_DYNAMIC;
    bd_dyn.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    bd_dyn.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ID3D11Buffer *dyn_bufs[8] = {0};
    for (int i = 0; i < 8; i++) ID3D11Device_CreateBuffer(dev, &bd_dyn, NULL, &dyn_bufs[i]);

    D3D11_BUFFER_DESC bd_st = {0};
    bd_st.ByteWidth = 256; bd_st.Usage = D3D11_USAGE_STAGING;
    bd_st.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ID3D11Buffer *st_buf = NULL;
    ID3D11Device_CreateBuffer(dev, &bd_st, NULL, &st_buf);

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    double *dts = (double *)calloc((size_t)frames, sizeof(double));
    int total = warmup + frames, rec = 0;
    double total_mb = 0.0;
    QueryPerformanceCounter(&t0);
    LARGE_INTEGER start_rec = t0;
    for (int f = 0; f < total; f++) {
        src[0] = (uint8_t)f;
        for (int u = 0; u < updates; u++) {
            ID3D11DeviceContext_UpdateSubresource(ctx, (ID3D11Resource *)def_bufs[u & 7], 0, NULL, src, 0, 0);
            D3D11_MAPPED_SUBRESOURCE m = {0};
            if (SUCCEEDED(ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)dyn_bufs[u & 7], 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
                memcpy(m.pData, src, bytes);
                ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)dyn_bufs[u & 7], 0);
            }
        }
        ID3D11DeviceContext_Flush(ctx);
        QueryPerformanceCounter(&t1);
        if (f == warmup) start_rec = t1;
        if (f >= warmup) {
            dts[rec++] = (double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)freq.QuadPart;
            total_mb += (double)(updates * 2.0 * bytes) / (1024.0 * 1024.0);
        }
        t0 = t1;
    }
    D3D11_BOX box = { 0, 0, 0, 256, 1, 1 };
    ID3D11DeviceContext_CopySubresourceRegion(ctx, (ID3D11Resource *)st_buf, 0, 0, 0, 0, (ID3D11Resource *)def_bufs[0], 0, &box);
    D3D11_MAPPED_SUBRESOURCE mr = {0};
    uint8_t chk = 0;
    if (SUCCEEDED(ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)st_buf, 0, D3D11_MAP_READ, 0, &mr))) {
        chk = ((const uint8_t *)mr.pData)[0];
        ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)st_buf, 0);
    }
    double wall_s = (double)(t1.QuadPart - start_rec.QuadPart) / (double)freq.QuadPart;
    qsort(dts, (size_t)rec, sizeof(double), cmp_double);
    printf("KERNEL_RESULT mode=upload_stress updates=%d bufKB=%d n=%d wallMs=%.2f avgFrameMs=%.3f p50=%.3f p99=%.3f GBps=%.2f chk=%u\n",
           updates, buf_kb, rec, wall_s * 1000.0, (wall_s * 1000.0) / rec,
           dts[rec / 2], dts[(int)(rec * 0.99)], (total_mb / 1024.0) / (wall_s > 0 ? wall_s : 1.0), (unsigned)chk);
    fflush(stdout);
    free(dts); free(src);
    ID3D11Buffer_Release(st_buf);
    for (int i = 0; i < 8; i++) { ID3D11Buffer_Release(def_bufs[i]); ID3D11Buffer_Release(dyn_bufs[i]); }
    return 0;
}

static int run_draw_stress(
    IDXGISwapChain *sc, ID3D11Device *dev, ID3D11DeviceContext *ctx, PFN_D3DCompile pCompile,
    int frames, int warmup, int passes, int draws_per_frame, int tex_count, int updates, int rt_size
) {
    if (tex_count < 4) tex_count = 4;
    if (tex_count > 64) tex_count = 64;
    if (passes < 2) passes = 2;
    if (passes > 128) passes = 128;

    ID3DBlob *vsb = compile_hlsl(pCompile, kDrawStressHLSL, "VSMain", "vs_5_0");
    ID3DBlob *psb = compile_hlsl(pCompile, kDrawStressHLSL, "PSMain", "ps_5_0");
    if (!vsb || !psb) return 2;
    ID3D11VertexShader *vs = NULL;
    ID3D11PixelShader *ps = NULL;
    ID3D11Device_CreateVertexShader(dev, ID3D10Blob_GetBufferPointer(vsb), ID3D10Blob_GetBufferSize(vsb), NULL, &vs);
    ID3D11Device_CreatePixelShader(dev, ID3D10Blob_GetBufferPointer(psb), ID3D10Blob_GetBufferSize(psb), NULL, &ps);
    ID3D10Blob_Release(vsb); ID3D10Blob_Release(psb);

    D3D11_SAMPLER_DESC smpd = {0};
    smpd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    smpd.AddressU = smpd.AddressV = smpd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
    ID3D11SamplerState *samp = NULL;
    ID3D11Device_CreateSamplerState(dev, &smpd, &samp);

    ID3D11Texture2D *bb = NULL;
    ID3D11RenderTargetView *bb_rtv = NULL;
    IDXGISwapChain_GetBuffer(sc, 0, &IID_ID3D11Texture2D, (void **)&bb);
    ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)bb, NULL, &bb_rtv);
    ID3D11Texture2D_Release(bb);

    ID3D11Texture2D *rts[8] = {0};
    ID3D11RenderTargetView *rtvs[8] = {0};
    ID3D11ShaderResourceView *rt_srvs[8] = {0};
    for (int i = 0; i < 8; i++) {
        D3D11_TEXTURE2D_DESC td = {0};
        td.Width = rt_size; td.Height = rt_size; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_B8G8R8A8_UNORM; td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        ID3D11Device_CreateTexture2D(dev, &td, NULL, &rts[i]);
        ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)rts[i], NULL, &rtvs[i]);
        ID3D11Device_CreateShaderResourceView(dev, (ID3D11Resource *)rts[i], NULL, &rt_srvs[i]);
    }

    uint32_t tex_pixels[64 * 64];
    ID3D11Texture2D *texs[64] = {0};
    ID3D11ShaderResourceView *srvs[64] = {0};
    for (int i = 0; i < tex_count; i++) {
        for (int p = 0; p < 64 * 64; p++) {
            tex_pixels[p] = 0xFF000000u | (uint32_t)(((i * 37 + p) & 255))
                          | (uint32_t)(((i * 17 + (p >> 3)) & 255) << 8)
                          | (uint32_t)(((i * 9 + (p >> 6)) & 255) << 16);
        }
        D3D11_TEXTURE2D_DESC td = {0};
        td.Width = 64; td.Height = 64; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
        td.Usage = (i & 1) ? D3D11_USAGE_IMMUTABLE : D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA init = { tex_pixels, 64 * 4, 0 };
        ID3D11Device_CreateTexture2D(dev, &td, &init, &texs[i]);
        ID3D11Device_CreateShaderResourceView(dev, (ID3D11Resource *)texs[i], NULL, &srvs[i]);
    }

    D3D11_BUFFER_DESC cbd = {0};
    cbd.ByteWidth = 32; cbd.Usage = D3D11_USAGE_DYNAMIC;
    cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ID3D11Buffer *cbs[16] = {0};
    for (int i = 0; i < 16; i++) ID3D11Device_CreateBuffer(dev, &cbd, NULL, &cbs[i]);

    D3D11_BUFFER_DESC ubd = {0};
    ubd.ByteWidth = 4096; ubd.Usage = D3D11_USAGE_DEFAULT;
    ubd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    uint8_t upload_data[4096];
    memset(upload_data, 0x5A, sizeof(upload_data));
    ID3D11Buffer *ubufs[8] = {0};
    D3D11_SUBRESOURCE_DATA uinit = { upload_data, 0, 0 };
    for (int i = 0; i < 8; i++) ID3D11Device_CreateBuffer(dev, &ubd, &uinit, &ubufs[i]);

    D3D11_VIEWPORT vp_rt = { 0, 0, (FLOAT)rt_size, (FLOAT)rt_size, 0, 1 };
    D3D11_VIEWPORT vp_bb = { 0, 0, 1280, 720, 0, 1 };
    int draws_per_pass = draws_per_frame / passes;
    if (draws_per_pass < 1) draws_per_pass = 1;

    LARGE_INTEGER freq, t_prev, t_cur, t_start;
    QueryPerformanceFrequency(&freq);
    double *dts = (double *)calloc((size_t)frames, sizeof(double));
    int total = warmup + frames, rec = 0;
    MSG msg;

    QueryPerformanceCounter(&t_prev);
    t_start = t_prev;
    for (int f = 0; f < total; f++) {
        while (PeekMessageA(&msg, NULL, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        for (int u = 0; u < updates; u++) {
            upload_data[0] = (uint8_t)(f + u);
            ID3D11DeviceContext_UpdateSubresource(ctx, (ID3D11Resource *)ubufs[u & 7], 0, NULL, upload_data, 0, 0);
        }
        ID3D11DeviceContext_VSSetShader(ctx, vs, NULL, 0);
        ID3D11DeviceContext_PSSetShader(ctx, ps, NULL, 0);
        ID3D11DeviceContext_PSSetSamplers(ctx, 0, 1, &samp);
        ID3D11DeviceContext_IASetPrimitiveTopology(ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ID3D11DeviceContext_RSSetViewports(ctx, 1, &vp_rt);

        for (int p = 0; p < passes; p++) {
            int rt_idx = p & 7;
            int prev_rt_idx = (p + 7) & 7;
            ID3D11ShaderResourceView *null_srvs[2] = { NULL, NULL };
            ID3D11DeviceContext_PSSetShaderResources(ctx, 0, 2, null_srvs);
            ID3D11DeviceContext_OMSetRenderTargets(ctx, 1, &rtvs[rt_idx], NULL);
            float clr[4] = { (float)(p & 7) / 8.0f, 0.1f, (float)(f & 63) / 63.0f, 1.0f };
            ID3D11DeviceContext_ClearRenderTargetView(ctx, rtvs[rt_idx], clr);
            for (int d = 0; d < draws_per_pass; d++) {
                int cb_idx = (p + d) & 15;
                D3D11_MAPPED_SUBRESOURCE m = {0};
                if ((d & 3) == 0 && SUCCEEDED(ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)cbs[cb_idx], 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
                    float vals[8] = {
                        0.8f, 0.9f, 1.0f, 1.0f,
                        (float)(d % 16), ((float)((d % 16) - 8)) * 0.1f, ((float)((p % 8) - 4)) * 0.1f, (float)(f & 31) * 0.01f
                    };
                    memcpy(m.pData, vals, 32);
                    ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)cbs[cb_idx], 0);
                }
                ID3D11DeviceContext_VSSetConstantBuffers(ctx, 0, 1, &cbs[cb_idx]);
                ID3D11DeviceContext_PSSetConstantBuffers(ctx, 0, 1, &cbs[cb_idx]);
                ID3D11ShaderResourceView *pair[2] = { srvs[(p * 3 + d) % tex_count], (p > 0) ? rt_srvs[prev_rt_idx] : srvs[0] };
                ID3D11DeviceContext_PSSetShaderResources(ctx, 0, 2, pair);
                ID3D11DeviceContext_Draw(ctx, 3, 0);
            }
        }
        ID3D11ShaderResourceView *null_srvs[2] = { NULL, NULL };
        ID3D11DeviceContext_PSSetShaderResources(ctx, 0, 2, null_srvs);
        ID3D11DeviceContext_OMSetRenderTargets(ctx, 1, &bb_rtv, NULL);
        ID3D11DeviceContext_RSSetViewports(ctx, 1, &vp_bb);
        ID3D11ShaderResourceView *final_pair[2] = { rt_srvs[(passes - 1) & 7], srvs[0] };
        ID3D11DeviceContext_PSSetShaderResources(ctx, 0, 2, final_pair);
        ID3D11DeviceContext_Draw(ctx, 3, 0);

        IDXGISwapChain_Present(sc, 0, 0);
        QueryPerformanceCounter(&t_cur);
        if (f == warmup) t_start = t_cur;
        if (f >= warmup) {
            dts[rec++] = (double)(t_cur.QuadPart - t_prev.QuadPart) * 1000.0 / (double)freq.QuadPart;
        }
        t_prev = t_cur;
    }
    double elapsed_s = (double)(t_cur.QuadPart - t_start.QuadPart) / (double)freq.QuadPart;
    double wall_fps = elapsed_s > 0.0 ? (double)(rec - 1) / elapsed_s : 0.0;
    qsort(dts, (size_t)rec, sizeof(double), cmp_double);
    int low1_n = rec / 100; if (low1_n < 1) low1_n = 1;
    double low1_sum = 0;
    for (int i = rec - low1_n; i < rec; i++) low1_sum += dts[i];
    printf("KERNEL_RESULT mode=draw_stress passes=%d draws=%d rt=%d tex=%d updates=%d n=%d wallFPS=%.2f low1=%.2f min=%.2f p50=%.2f p95=%.2f p99=%.2f max=%.2f\n",
           passes, passes * draws_per_pass, rt_size, tex_count, updates, rec,
           wall_fps, 1000.0 / (low1_sum / low1_n),
           dts[0], dts[rec / 2], dts[(int)(rec * 0.95)], dts[(int)(rec * 0.99)], dts[rec - 1]);
    fflush(stdout);
    free(dts);
    for (int i = 0; i < 8; i++) { ID3D11Buffer_Release(ubufs[i]); }
    for (int i = 0; i < 16; i++) { ID3D11Buffer_Release(cbs[i]); }
    for (int i = 0; i < tex_count; i++) { ID3D11ShaderResourceView_Release(srvs[i]); ID3D11Texture2D_Release(texs[i]); }
    for (int i = 0; i < 8; i++) {
        ID3D11ShaderResourceView_Release(rt_srvs[i]);
        ID3D11RenderTargetView_Release(rtvs[i]);
        ID3D11Texture2D_Release(rts[i]);
    }
    ID3D11RenderTargetView_Release(bb_rtv);
    ID3D11SamplerState_Release(samp);
    ID3D11VertexShader_Release(vs);
    ID3D11PixelShader_Release(ps);
    return 0;
}

int main(int argc, char **argv) {
    const char *mode = "draw_stress";
    int frames = 300, warmup = 60, passes = 80, draws = 1200, tex = 32, updates = 64, buf_kb = 64, iters = 16, rt_size = 512;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc) frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--passes") && i + 1 < argc) passes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draws") && i + 1 < argc) draws = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tex") && i + 1 < argc) tex = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--updates") && i + 1 < argc) updates = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--buf-kb") && i + 1 < argc) buf_kb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rt-size") && i + 1 < argc) rt_size = atoi(argv[++i]);
    }

    HMODULE d3dc = LoadLibraryA("d3dcompiler_47.dll");
    PFN_D3DCompile pCompile = d3dc ? (PFN_D3DCompile)GetProcAddress(d3dc, "D3DCompile") : NULL;
    if (!pCompile && strcmp(mode, "upload_stress") != 0) {
        fprintf(stderr, "d3dcompiler_47.dll / D3DCompile unavailable\n");
        return 2;
    }

    WNDCLASSA wc = {0};
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = GetModuleHandleA(NULL);
    wc.lpszClassName = "MaltDXMTKernelProbe";
    RegisterClassA(&wc);
    HWND hwnd = CreateWindowA(wc.lpszClassName, "Malt DXMT Kernel Probe", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                              CW_USEDEFAULT, CW_USEDEFAULT, 1280, 720, NULL, NULL, wc.hInstance, NULL);

    DXGI_SWAP_CHAIN_DESC sd = {0};
    sd.BufferCount = 3;
    sd.BufferDesc.Width = 1280; sd.BufferDesc.Height = 720;
    sd.BufferDesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hwnd; sd.SampleDesc.Count = 1; sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;

    D3D_FEATURE_LEVEL fl;
    IDXGISwapChain *sc = NULL;
    ID3D11Device *dev = NULL;
    ID3D11DeviceContext *ctx = NULL;
    HRESULT hr = D3D11CreateDeviceAndSwapChain(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, 0, NULL, 0,
                                               D3D11_SDK_VERSION, &sd, &sc, &dev, &fl, &ctx);
    if (FAILED(hr)) {
        fprintf(stderr, "D3D11CreateDeviceAndSwapChain failed: 0x%lx\n", (unsigned long)hr);
        return 1;
    }

    int rc = 0;
    if (!strcmp(mode, "frag_vs_barrier")) rc = run_barrier_test(dev, ctx, pCompile, iters);
    else if (!strcmp(mode, "frag_frag_barrier")) rc = run_frag_frag_barrier_test(dev, ctx, pCompile, iters);
    else if (!strcmp(mode, "msaa_resolve")) rc = run_msaa_resolve_test(dev, ctx, pCompile, iters);
    else if (!strcmp(mode, "upload_stress")) rc = run_upload_stress(dev, ctx, frames, warmup, updates, buf_kb);
    else rc = run_draw_stress(sc, dev, ctx, pCompile, frames, warmup, passes, draws, tex, updates, rt_size);

    ID3D11DeviceContext_Release(ctx);
    ID3D11Device_Release(dev);
    IDXGISwapChain_Release(sc);
    DestroyWindow(hwnd);
    return rc;
}
