/*
 * Copyright 2026 Feifan He for CodeWeavers
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301, USA
 */

#include "dxmt_context.hpp"
#include "Metal.hpp"
#include "dxmt_command_queue.hpp"
#include "dxmt_deptrack.hpp"
#include "dxmt_format.hpp"
#include "dxmt_occlusion_query.hpp"
#include "dxmt_presenter.hpp"
#include "util_env.hpp"
#include "wsi_platform.hpp"
#include <cstdint>
#include <cfloat>
#include <cstdio>

namespace dxmt {

ArgumentEncodingContext::ArgumentEncodingContext(CommandQueue &queue, WMT::Device device, InternalCommandLibrary &lib) :
    device_(device),
    lib(lib),
    emulated_cmd(device, lib, *this),
    clear_rt_cmd(device, *this),
    blit_depth_stencil_cmd(device, lib, *this),
    clear_uav_cmd(device, *this),
    mv_scale_cmd(device, lib, *this),
    tile_barrier_cmd(device, lib, *this),
    timestamp_state_(device),
    queue_(queue) {
  dummy_sampler_info_.support_argument_buffers = true;
  dummy_sampler_info_.border_color = WMTSamplerBorderColorTransparentBlack;
  dummy_sampler_info_.compare_function = WMTCompareFunctionNever;
  dummy_sampler_info_.normalized_coords = true;
  dummy_sampler_info_.r_address_mode = WMTSamplerAddressModeClampToEdge;
  dummy_sampler_info_.s_address_mode = WMTSamplerAddressModeClampToEdge;
  dummy_sampler_info_.t_address_mode = WMTSamplerAddressModeClampToEdge;
  dummy_sampler_info_.min_filter = WMTSamplerMinMagFilterNearest;
  dummy_sampler_info_.mag_filter = WMTSamplerMinMagFilterNearest;
  dummy_sampler_info_.mip_filter = WMTSamplerMipFilterNotMipmapped;
  dummy_sampler_info_.lod_min_clamp = 0.0f;
  dummy_sampler_info_.lod_max_clamp = FLT_MAX;
  dummy_sampler_info_.max_anisotroy = 1;
  dummy_sampler_info_.lod_average = false;
  dummy_sampler_ = device.newSamplerState(dummy_sampler_info_);
  dummy_cbuffer_host_ = wsi::aligned_malloc(65536, DXMT_PAGE_SIZE);
  dummy_cbuffer_info_.length = 65536;
  dummy_cbuffer_info_.memory.set(dummy_cbuffer_host_);
  dummy_cbuffer_info_.options = WMTResourceOptionCPUCacheModeWriteCombined | WMTResourceStorageModeShared |
                                WMTResourceHazardTrackingModeUntracked;
  dummy_cbuffer_ = device.newBuffer(dummy_cbuffer_info_);
  std::memset(dummy_cbuffer_info_.memory.get(), 0, 65536);
  WMTBufferInfo ts_dummy_info = {};
  ts_dummy_info.length = 256;
  ts_dummy_info.memory.set(nullptr);
  ts_dummy_info.options = WMTResourceStorageModePrivate | WMTResourceHazardTrackingModeUntracked;
  timestamp_dummy_buf_ = device.newBuffer(ts_dummy_info);
  timestamp_fence_ = device.newFence();
  cpu_buffer_chunks_.emplace_back();
  barrier_event_ = device_.newEvent();
  for (unsigned i = 0; i < kParityLane; i++) {
    fence_pool_[i] = device.newFence();
  }
  for (unsigned i = 0; i < split_fences_.size(); i++) {
    split_fences_[i] = device.newFence();
  }
  {
    auto batch_env = env::getEnvVar("DXMT_BATCH_ENCODE");
    if (!batch_env.empty() && batch_env == "0")
      batch_encode_enabled_ = false;
    auto trace_env = env::getEnvVar("DXMT_PRESENT_TRACE");
    trace_enabled_ = !trace_env.empty() && trace_env != "0";
  }
};

ArgumentEncodingContext::~ArgumentEncodingContext() {
  shutdownM4Backend();
  wsi::aligned_free(dummy_cbuffer_host_);
};

bool
ArgumentEncodingContext::initM4Backend() {
  auto m4_env = env::getEnvVar("DXMT_METAL4");
  if (m4_env.empty() || m4_env == "0")
    return false;
  m4_trace_enabled_ = (m4_env == "trace" || trace_enabled_);
  auto *mgr = residency_mgr_.load(std::memory_order_acquire);
  obj_handle_t rs_handle = (mgr && mgr->enabled()) ? mgr->handle() : NULL_OBJECT_HANDLE;
  m4_backend_ = WMT4Backend_create(device_.handle, rs_handle, 12);
  if (m4_backend_ == NULL_OBJECT_HANDLE) {
    WARN("DXMT_METAL4 requested but Metal 4 backend unavailable; falling back to Metal 3");
    return false;
  }
  m4_handoff_event_ = device_.newSharedEvent();
  m4_last_gpu_seq_ = 0;
  m4_pending_legacy_seq_ = 0;
  fprintf(stderr, "[dxmt-m4] Metal 4 backend ENABLED (Phase 0 PoC, residencySet=%s)\n",
          rs_handle ? "attached" : "none");
  fflush(stderr);
  return true;
}

void
ArgumentEncodingContext::shutdownM4Backend() {
  if (m4_backend_ != NULL_OBJECT_HANDLE) {
    struct WMT4BackendInfo info{};
    WMT4Backend_getInfo(m4_backend_, &info);
    if (m4_trace_enabled_ || info.submit_count > 0) {
      fprintf(stderr,
              "[dxmt-m4] shutdown submits=%llu passes=%llu splits=%llu stateSkip=%llu fallbackRS=%llu maxAllocKB=%llu\n",
              (unsigned long long)info.submit_count,
              (unsigned long long)info.pass_count,
              (unsigned long long)info.split_count,
              (unsigned long long)info.state_skip_count,
              (unsigned long long)info.fallback_residency_adds,
              (unsigned long long)(info.max_allocator_bytes / 1024));
      fflush(stderr);
    }
    WMT4Backend_destroy(m4_backend_);
    m4_backend_ = NULL_OBJECT_HANDLE;
  }
  m4_handoff_event_ = nullptr;
}

template void ArgumentEncodingContext::encodeVertexBuffers<PipelineKind::Ordinary>(uint32_t slot_mask, uint64_t argument_buffer_offset);
template void ArgumentEncodingContext::encodeVertexBuffers<PipelineKind::Tessellation>(uint32_t slot_mask, uint64_t argument_buffer_offset);
template void ArgumentEncodingContext::encodeVertexBuffers<PipelineKind::Geometry>(uint32_t slot_mask, uint64_t argument_buffer_offset);

template <PipelineKind kind>
void
ArgumentEncodingContext::encodeVertexBuffers(uint32_t slot_mask, uint64_t offset) {
  struct VERTEX_BUFFER_ENTRY {
    uint64_t buffer_handle;
    uint32_t stride;
    uint32_t length;
  };
  uint32_t max_slot = 32 - __builtin_clz(slot_mask);

  VERTEX_BUFFER_ENTRY *entries = getMappedArgumentBuffer<VERTEX_BUFFER_ENTRY>(offset);

  for (unsigned slot = 0, index = 0; slot < max_slot; slot++) {
    if (!(slot_mask & (1 << slot)))
      continue;
    auto &state = vbuf_[slot];
    auto &buffer = state.buffer;
    if (!buffer.ptr()) {
      entries[index].buffer_handle = 0;
      entries[index].stride = 0;
      entries[index++].length = 0;
      continue;
    }
    auto valid_length = buffer->length() > state.offset ? buffer->length() - state.offset : 0;
    auto [buffer_alloc, buffer_offset] =
        access<PipelineStage::Vertex>(buffer, state.offset, valid_length, ResourceAccess::Read);
    entries[index].buffer_handle = buffer_alloc->gpuAddress() + buffer_offset + state.offset;
    entries[index].stride = state.stride;
    entries[index++].length = valid_length;
    // FIXME: did we intended to use the whole buffer?
    makeResident<PipelineStage::Vertex, kind>(buffer.ptr());
  };
  {
    auto &cmd = encodeRenderCommand<wmtcmd_render_setbufferoffset>();
    cmd.offset = getFinalArgumentBufferOffset(offset);
    cmd.index = SM50_BINDING_INDEX_VERTEX_BUFFER;
    if constexpr (kind == PipelineKind::Geometry || kind == PipelineKind::Tessellation)
      cmd.type = WMTRenderCommandSetObjectBufferOffset;
    else
      cmd.type = WMTRenderCommandSetVertexBufferOffset;
  }
}
struct SO_BUFFER_ENTRY {
  uint64_t buffer_handle;
  uint64_t counter_handle;
};

template <>
void
ArgumentEncodingContext::encodeStreamOutputBuffers<PipelineKind::Ordinary>(uint64_t offset) {

  SO_BUFFER_ENTRY *entries = getMappedArgumentBuffer<SO_BUFFER_ENTRY>(offset);

  for (unsigned slot = 0; slot < kStreamOutputSlots; slot++) {
    auto &state = so_[slot];
    auto &buffer = state.buffer;
    if (!buffer.ptr()) {
      entries[slot].buffer_handle = 0;
      entries[slot].counter_handle = 0;
      continue;
    }
    auto [buffer_alloc, buffer_offset] = access<PipelineStage::Vertex>(buffer, state.offset, 0, ResourceAccess::Write);
    entries[slot].buffer_handle = buffer_alloc->gpuAddress() + buffer_offset + state.offset;
    entries[slot].counter_handle = 0; // TODO(stream-output): counter & buffer_filled_size
    makeResident<PipelineStage::Vertex, PipelineKind::Ordinary>(buffer.ptr(), false, true);
  };
  {
    auto &cmd = encodeRenderCommand<wmtcmd_render_setbufferoffset>();
    cmd.offset = getFinalArgumentBufferOffset(offset);
    cmd.index = SM50_BINDING_INDEX_STREAM_OUTPUT0;
    cmd.type = WMTRenderCommandSetVertexBufferOffset;
  }

  currentRenderEncoder()->use_emulated_so = 1;
}

template <>
void
ArgumentEncodingContext::encodeStreamOutputBuffers<PipelineKind::Tessellation>(uint64_t offset) {
  ERR("unimplemented stream output from tessellation pipeline");
}
template <>
void
ArgumentEncodingContext::encodeStreamOutputBuffers<PipelineKind::Geometry>(uint64_t offset) {
  ERR("unimplemented stream output from geometry pipeline");
}

template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Vertex, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Pixel, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Vertex, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Pixel, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Hull, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Domain, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Compute, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Vertex, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Geometry, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Pixel, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);

template <PipelineStage stage, PipelineKind kind>
void
ArgumentEncodingContext::encodeConstantBuffers(const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT * constant_buffers, uint64_t offset) {
  uint64_t *encoded_buffer = getMappedArgumentBuffer<uint64_t, stage == PipelineStage::Compute>(offset);

  for (unsigned i = 0; i < reflection->NumConstantBuffers; i++) {
    auto &arg = constant_buffers[i];
    auto slot = 14 * unsigned(stage) + arg.SM50BindingSlot;
    switch (arg.Type) {
    case SM50BindingType::ConstantBuffer: {
      auto &cbuf = cbuf_[slot];
      if (!cbuf.buffer.ptr()) {
        encoded_buffer[arg.StructurePtrOffset] = dummy_cbuffer_info_.gpu_address;
        if (auto *mgr = residency_mgr_.load(std::memory_order_acquire); !mgr || !mgr->enabled())
          makeResident<stage, kind>(dummy_cbuffer_, GetResidencyMask<kind>(stage, true, false));
        continue;
      }
      auto argbuf = cbuf.buffer;
      auto valid_length = argbuf->length() > cbuf.offset ? argbuf->length() - cbuf.offset : 0;
      auto [argbuf_alloc, argbuf_offset] = access<stage>(argbuf, cbuf.offset, valid_length, ResourceAccess::Read);
      encoded_buffer[arg.StructurePtrOffset] = argbuf_alloc->gpuAddress() + argbuf_offset + cbuf.offset;
      makeResident<stage, kind>(argbuf.ptr());
      break;
    }
    default:
      DXMT_UNREACHABLE
    }
  }

  if constexpr (stage == PipelineStage::Compute) {
    auto &cmd = encodeComputeCommand<wmtcmd_compute_setbufferoffset>();
    cmd.type = WMTComputeCommandSetBufferOffset;
    cmd.offset = getFinalArgumentBufferOffset<true>(offset);
    cmd.index = SM50_BINDING_INDEX_CONSTANT_BUFFER;
  } else {
    auto &cmd = encodeRenderCommand<wmtcmd_render_setbufferoffset>();
    cmd.offset = getFinalArgumentBufferOffset(offset);
    cmd.index = SM50_BINDING_INDEX_CONSTANT_BUFFER;
    if constexpr (stage == PipelineStage::Vertex) {
      if constexpr (kind == PipelineKind::Geometry)
        cmd.type = WMTRenderCommandSetObjectBufferOffset;
      else if constexpr (kind == PipelineKind::Tessellation) {
        cmd.type = WMTRenderCommandSetObjectBufferOffset;
        cmd.index = SM50_BINDING_INDEX_CONSTANT_BUFFER2;
      } else
        cmd.type = WMTRenderCommandSetVertexBufferOffset;
    } else if constexpr (stage == PipelineStage::Pixel) {
      cmd.type = WMTRenderCommandSetFragmentBufferOffset;
    } else if constexpr (stage == PipelineStage::Hull) {
      cmd.type = WMTRenderCommandSetObjectBufferOffset;
    } else if constexpr (stage == PipelineStage::Domain) {
      cmd.type = WMTRenderCommandSetMeshBufferOffset;
    } else if constexpr (stage == PipelineStage::Geometry) {
      cmd.type = WMTRenderCommandSetMeshBufferOffset;
    } else {
      assert(0 && "Not implemented or unreachable");
    }
  }
};

template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Vertex, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Pixel, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Vertex, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Pixel, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Hull, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Domain, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Compute, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Vertex, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Geometry, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Pixel, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);

inline uint64_t
TextureMetadata(uint32_t array_length, float min_lod) {
  return ((uint64_t)array_length << 32) | (uint64_t)std::bit_cast<uint32_t>(min_lod);
}

template <PipelineStage stage, PipelineKind kind>
void
ArgumentEncodingContext::encodeShaderResources(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t offset
) {
  auto BindingCount = reflection->NumArguments;
  uint64_t *encoded_buffer = getMappedArgumentBuffer<uint64_t, stage == PipelineStage::Compute>(offset);

  auto &UAVBindingSet = stage == PipelineStage::Compute ? cs_uav_ : om_uav_;

  for (unsigned i = 0; i < BindingCount; i++) {
    auto &arg = arguments[i];
    switch (arg.Type) {
    case SM50BindingType::ConstantBuffer: {
      DXMT_UNREACHABLE
    }
    case SM50BindingType::Sampler: {
      auto slot = 16 * unsigned(stage) + arg.SM50BindingSlot;
      auto &sampler = sampler_[slot].sampler;
      if (!sampler) {
        encoded_buffer[arg.StructurePtrOffset] = dummy_sampler_info_.gpu_resource_id;
        encoded_buffer[arg.StructurePtrOffset + 1] = dummy_sampler_info_.gpu_resource_id;
        encoded_buffer[arg.StructurePtrOffset + 2] = (uint64_t)std::bit_cast<uint32_t>(0.0f);
        break;
      }
      encoded_buffer[arg.StructurePtrOffset] = sampler->sampler_state_handle;
      encoded_buffer[arg.StructurePtrOffset + 1] = sampler->sampler_state_cube_handle;
      encoded_buffer[arg.StructurePtrOffset + 2] = (uint64_t)std::bit_cast<uint32_t>(sampler->lod_bias);
      break;
    }
    case SM50BindingType::SRV: {
      auto slot = 128 * unsigned(stage) + arg.SM50BindingSlot;
      auto &srv = resview_[slot];

      if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_BUFFER) {
        if (srv.buffer.ptr()) {
          auto [srv_alloc, offset] = access<stage>(srv.buffer, srv.slice.byteOffset, srv.slice.byteLength, ResourceAccess::Read);
          encoded_buffer[arg.StructurePtrOffset] = srv_alloc->gpuAddress() + offset + srv.slice.byteOffset;
          encoded_buffer[arg.StructurePtrOffset + 1] = srv.slice.byteLength;
          makeResident<stage, kind>(srv.buffer.ptr());
        } else {
          encoded_buffer[arg.StructurePtrOffset] = 0;
          encoded_buffer[arg.StructurePtrOffset + 1] = 0;
        }
      } else if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE) {
        if (srv.buffer.ptr()) {
          assert(arg.Flags & MTL_SM50_SHADER_ARGUMENT_TBUFFER_OFFSET);
          auto [view, offset] = access<stage>(srv.buffer, srv.viewId, ResourceAccess::Read);
          encoded_buffer[arg.StructurePtrOffset] = view.gpu_resource_id;
          encoded_buffer[arg.StructurePtrOffset + 1] =
              ((uint64_t)srv.slice.elementCount << 32) | (uint64_t)(srv.slice.firstElement + offset);
          makeResident<stage, kind>(srv.buffer.ptr(), srv.viewId);
        } else if (srv.texture.ptr()) {
          assert(arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE_MINLOD_CLAMP);
          auto viewIdChecked = srv.texture->checkViewUseArray(srv.viewId, arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE_ARRAY);
          encoded_buffer[arg.StructurePtrOffset] =
              access<stage>(srv.texture, viewIdChecked, ResourceAccess::Read).gpuResourceID;
          encoded_buffer[arg.StructurePtrOffset + 1] = TextureMetadata(srv.texture->arrayLength(viewIdChecked), 0);
          makeResident<stage, kind>(srv.texture.ptr(), viewIdChecked);
        } else {
          encoded_buffer[arg.StructurePtrOffset] = 0;
          encoded_buffer[arg.StructurePtrOffset + 1] = 0;
        }
      }
      if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_UAV_COUNTER) {
        assert(0 && "srv can not have counter associated");
      }
      break;
    }
    case SM50BindingType::UAV: {
      auto &uav = UAVBindingSet[arg.SM50BindingSlot];
      bool read = (arg.Flags >> 10) & 1, write = (arg.Flags >> 10) & 2;
      int access_flags =  ((arg.Flags >> 10) & 3) | ResourceAccess::UAV;

      if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_BUFFER) {
        if (uav.buffer.ptr()) {
          auto [uav_alloc, offset] = access<stage>(uav.buffer, uav.slice.byteOffset, uav.slice.byteLength, access_flags);
          encoded_buffer[arg.StructurePtrOffset] = uav_alloc->gpuAddress() + offset + uav.slice.byteOffset;
          encoded_buffer[arg.StructurePtrOffset + 1] = uav.slice.byteLength;
          makeResident<stage, kind>(uav.buffer.ptr(), read, write);
        } else {
          encoded_buffer[arg.StructurePtrOffset] = 0;
          encoded_buffer[arg.StructurePtrOffset + 1] = 0;
        }
      } else if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE) {
        if (uav.buffer.ptr()) {
          assert(arg.Flags & MTL_SM50_SHADER_ARGUMENT_TBUFFER_OFFSET);
          auto [view, offset] = access<stage>(uav.buffer, uav.viewId, access_flags);
          encoded_buffer[arg.StructurePtrOffset] = view.gpu_resource_id;
          encoded_buffer[arg.StructurePtrOffset + 1] =
              ((uint64_t)uav.slice.elementCount << 32) | (uint64_t)(uav.slice.firstElement + offset);
          makeResident<stage, kind>(uav.buffer.ptr(), uav.viewId, read, write);
        } else if (uav.texture.ptr()) {
          assert(arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE_MINLOD_CLAMP);
          auto viewIdChecked = uav.texture->checkViewUseArray(uav.viewId, arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE_ARRAY);
          encoded_buffer[arg.StructurePtrOffset] = access<stage>(uav.texture, viewIdChecked, access_flags).gpuResourceID;
          encoded_buffer[arg.StructurePtrOffset + 1] = TextureMetadata(uav.texture->arrayLength(viewIdChecked), 0);
          makeResident<stage, kind>(uav.texture.ptr(), viewIdChecked, read, write);
        } else {
          encoded_buffer[arg.StructurePtrOffset] = 0;
          encoded_buffer[arg.StructurePtrOffset + 1] = 0;
        }
      }
      if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_UAV_COUNTER) {
        if (uav.counter) {
          auto [counter_alloc, offset] = access<stage>(uav.counter);
          encoded_buffer[arg.StructurePtrOffset + 2] = counter_alloc->gpuAddress() + offset;
          makeResident<stage, kind>(uav.counter.ptr());
        } else {
          /*
           * potentially cause gpu pagefault, even providing a dummy buffer doesn't improve since the returned
           * counter value is likely to be used as an index to another read/write operation.
           */
          encoded_buffer[arg.StructurePtrOffset + 2] = 0;
        }
      }
      break;
    }
    }
  }

  if constexpr (stage == PipelineStage::Compute) {
    auto &cmd = encodeComputeCommand<wmtcmd_compute_setbufferoffset>();
    cmd.type = WMTComputeCommandSetBufferOffset;
    cmd.offset = getFinalArgumentBufferOffset<true>(offset);
    cmd.index = SM50_BINDING_INDEX_ARGUMENT_TABLE;
  } else {
    auto &cmd = encodeRenderCommand<wmtcmd_render_setbufferoffset>();
    cmd.offset = getFinalArgumentBufferOffset(offset);
    cmd.index = SM50_BINDING_INDEX_ARGUMENT_TABLE;
    if constexpr (stage == PipelineStage::Vertex) {
      if constexpr (kind == PipelineKind::Geometry)
        cmd.type = WMTRenderCommandSetObjectBufferOffset;
      else if constexpr (kind == PipelineKind::Tessellation) {
        cmd.type = WMTRenderCommandSetObjectBufferOffset;
        cmd.index = SM50_BINDING_INDEX_ARGUMENT_TABLE2;
      } else
        cmd.type = WMTRenderCommandSetVertexBufferOffset;
    } else if constexpr (stage == PipelineStage::Pixel) {
      cmd.type = WMTRenderCommandSetFragmentBufferOffset;
    } else if constexpr (stage == PipelineStage::Hull) {
      cmd.type = WMTRenderCommandSetObjectBufferOffset;
    } else if constexpr (stage == PipelineStage::Domain) {
      cmd.type = WMTRenderCommandSetMeshBufferOffset;
    } else if constexpr (stage == PipelineStage::Geometry) {
      cmd.type = WMTRenderCommandSetMeshBufferOffset;
    } else {
      assert(0 && "Not implemented or unreachable");
    }
  }
}

CounterAllocation *
ArgumentEncodingContext::getCounterAllocation(Rc<Counter> const &counter) {
  return queue_.counter_pool.getCurrentAllocation(counter);
}

void
ArgumentEncodingContext::retainAllocation(Allocation* allocation) {
  if (allocation->checkRetained(seq_id_))
    return;
  queue_.Retain(seq_id_, allocation);
}

void
ArgumentEncodingContext::clearColor(Rc<Texture> &&texture, uint64_t viewId, unsigned arrayLength, WMTClearColor color) {
  assert(!encoder_current);
  auto encoder_info = allocate<ClearEncoderData>();
  encoder_info->type = EncoderType::Clear;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->clear_dsv = 0;
  encoder_info->color = color;
  SanitizeRTVClearColor(texture->pixelFormat(viewId), encoder_info->color);
  encoder_info->array_length = arrayLength;
  encoder_info->width = texture->width(viewId);
  encoder_info->height = texture->height(viewId);
  encoder_current = encoder_info;

  encoder_info->attachment = access(texture, viewId, ResourceAccess::Write);

  currentFrameStatistics().clear_pass_count++;

  endPass();
}

void
ArgumentEncodingContext::clearDepthStencil(
    Rc<Texture> &&texture, uint64_t viewId, unsigned arrayLength, unsigned flag, float depth, uint8_t stencil
) {
  assert(!encoder_current);
  auto encoder_info = allocate<ClearEncoderData>();
  encoder_info->type = EncoderType::Clear;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->clear_dsv = flag & DepthStencilPlanarFlags(texture->pixelFormat());
  encoder_info->depth_stencil = {depth, stencil};
  encoder_info->array_length = arrayLength;
  encoder_info->width = texture->width(viewId);
  encoder_info->height = texture->height(viewId);
  encoder_current = encoder_info;

  encoder_info->attachment = access(texture, viewId, ResourceAccess::Write);

  currentFrameStatistics().clear_pass_count++;
  
  endPass();
}

void
ArgumentEncodingContext::resolveTexture(
    Rc<Texture> &&src, TextureViewKey src_view, Rc<Texture> &&dst, TextureViewKey dst_view
) {
  assert(!encoder_current);
  auto encoder_info = allocate<ResolveEncoderData>();
  encoder_info->type = EncoderType::Resolve;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_current = encoder_info;

  encoder_info->src = access(src, src_view, ResourceAccess::Read);
  encoder_info->dst = access(dst, dst_view, ResourceAccess::Write);

  endPass();
};

void
ArgumentEncodingContext::present(
    Rc<Texture> &texture, Rc<Presenter> &presenter, double after, DXMTPresentMetadata metadata,
    bool allow_mailbox, bool allow_zerocopy_alloc
) {
  assert(!encoder_current);
  auto encoder_info = allocate<PresentData>();
  encoder_info->type = EncoderType::Present;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->presenter = presenter;
  encoder_info->after = after;
  encoder_info->allow_mailbox = allow_mailbox;
  encoder_info->metadata = metadata;

  encoder_current = encoder_info;
  auto &view = access(texture, texture->fullView, ResourceAccess::Read);
  encoder_info->backbuffer = view.texture;
  if (allow_zerocopy_alloc)
    encoder_info->backbuffer_alloc = view.allocation;
  endPass();
}

void
ArgumentEncodingContext::addPresentCompletion(void *semaphore, CpuFence *swapchain_fence, uint64_t swapchain_frame_id) {
  pending_present_completions_.push_back({semaphore, swapchain_fence, swapchain_frame_id});
}

std::vector<Presenter::MailboxTicket>
ArgumentEncodingContext::takeMailboxTickets() {
  std::vector<Presenter::MailboxTicket> out;
  if (!pending_mailbox_tickets_.empty())
    out.swap(pending_mailbox_tickets_);
  return out;
}

std::vector<PresentCompletion>
ArgumentEncodingContext::takePresentCompletions() {
  std::vector<PresentCompletion> out;
  if (!pending_present_completions_.empty())
    out.swap(pending_present_completions_);
  return out;
}

void
ArgumentEncodingContext::upscale(Rc<Texture> &texture, Rc<Texture> &upscaled, Rc<SpatialScaler> &scaler) {
  assert(!encoder_current);
  auto encoder_info = allocate<SpatialUpscaleData>();
  encoder_info->type = EncoderType::SpatialUpscale;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->scaler = scaler;

  encoder_current = encoder_info;
  encoder_info->backbuffer = access(texture, texture->fullView, ResourceAccess::Read).texture;
  encoder_info->upscaled = access(upscaled, upscaled->fullView, ResourceAccess::Write).texture;
  endPass();
}

void
ArgumentEncodingContext::upscaleAndPresent(
    Rc<Texture> &texture, Rc<Texture> &upscaled, Rc<SpatialScaler> &scaler,
    Rc<Presenter> &presenter, double after, DXMTPresentMetadata metadata,
    bool allow_mailbox
) {
  assert(!encoder_current);
  auto encoder_info = allocate<SpatialUpscaleData>();
  encoder_info->type = EncoderType::SpatialUpscale;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->scaler = scaler;
  encoder_info->presenter = presenter;
  encoder_info->after = after;
  encoder_info->metadata = metadata;
  encoder_info->allow_mailbox = allow_mailbox;

  encoder_current = encoder_info;
  encoder_info->backbuffer = access(texture, texture->fullView, ResourceAccess::Read).texture;
  encoder_info->upscaled = access(upscaled, upscaled->fullView, ResourceAccess::Write).texture;
  endPass();
}

void
ArgumentEncodingContext::upscaleTemporal(
    Rc<Texture> &input, Rc<Texture> &output, Rc<Texture> &depth, Rc<Texture> &motion_vector, TextureViewKey mvViewId,
    Rc<Texture> &exposure, Rc<TemporalScaler> &scaler, const WMTFXTemporalScalerProps &props
) {
  assert(!encoder_current);
  auto encoder_info = allocate<TemporalUpscaleData>();
  encoder_info->type = EncoderType::TemporalUpscale;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->scaler = scaler;
  encoder_info->props = props;

  encoder_current = encoder_info;
  encoder_info->input = access(input, input->fullView, ResourceAccess::Read).texture;
  encoder_info->depth = access(depth, depth->fullView, ResourceAccess::Read).texture;
  encoder_info->motion_vector = access(motion_vector, mvViewId, ResourceAccess::Read).texture;
  encoder_info->output = access(output, output->fullView, ResourceAccess::Write).texture;
  if (exposure) {
    encoder_info->exposure = access(exposure, exposure->fullView, ResourceAccess::Read).texture;
  }
  endPass();
}

void
ArgumentEncodingContext::signalEvent(uint64_t value) {
  assert(!encoder_current);
  auto encoder_info = allocate<SignalEventData>();
  encoder_info->type = EncoderType::SignalEvent;
  encoder_info->id = ~0ull;
  encoder_info->event = queue_.event;
  encoder_info->value = value;

  encoder_current = encoder_info;
  endPass();
}

void
ArgumentEncodingContext::signalEvent(WMT::Reference<WMT::Event> &&event, uint64_t value) {
  assert(!encoder_current);
  auto encoder_info = allocate<SignalEventData>();
  encoder_info->type = EncoderType::SignalEvent;
  encoder_info->id = ~0ull;
  encoder_info->event = std::move(event);
  encoder_info->value = value;

  encoder_current = encoder_info;
  endPass();
}

void
ArgumentEncodingContext::waitEvent(WMT::Reference<WMT::Event> &&event, uint64_t value) {
  assert(!encoder_current);
  auto encoder_info = allocate<WaitForEventData>();
  encoder_info->type = EncoderType::WaitForEvent;
  encoder_info->id = ~0ull;
  encoder_info->event = std::move(event);
  encoder_info->value = value;

  encoder_current = encoder_info;
  endPass();
}

RenderEncoderData *
ArgumentEncodingContext::startRenderPass(
    uint8_t dsv_planar_flags, uint8_t dsv_readonly_flags, uint8_t render_target_count, uint64_t encoder_argbuf_size
) {
  assert(!encoder_current);
  auto encoder_info = allocate<RenderEncoderData>();
  encoder_info->type = EncoderType::Render;
  encoder_info->encoder_id_vertex = nextEncoderId();
  encoder_info->fence_wait_vertex = {};
  encoder_info->fence_update_vertex = {encoder_info->encoder_id_vertex};
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->cmd_head.type = WMTRenderCommandNop;
  encoder_info->cmd_head.next.set(0);
  encoder_info->cmd_tail = (wmtcmd_base *)&encoder_info->cmd_head;
  encoder_info->dsv_planar_flags = dsv_planar_flags;
  encoder_info->dsv_readonly_flags = dsv_readonly_flags;
  encoder_info->render_target_count = render_target_count;
  auto [gpu_buffer_contents, gpu_buffer_, offset] = queue_.AllocateArgumentBuffer(seq_id_, encoder_argbuf_size);
  encoder_info->allocated_argbuf = gpu_buffer_;
  encoder_info->allocated_argbuf_offset = offset;
  encoder_info->allocated_argbuf_mapping = gpu_buffer_contents;
  encoder_current = encoder_info;

  currentFrameStatistics().render_pass_count++;

  vro_state_.beginEncoder();

  return encoder_info;
}

EncoderData *
ArgumentEncodingContext::startComputePass(uint64_t encoder_argbuf_size) {
  assert(!encoder_current);
  auto encoder_info = allocate<ComputeEncoderData>();
  encoder_info->type = EncoderType::Compute;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->cmd_head.type = WMTComputeCommandNop;
  encoder_info->cmd_head.next.set(0);
  encoder_info->cmd_tail = (wmtcmd_base *)&encoder_info->cmd_head;
  auto [gpu_buffer_contents, gpu_buffer_, offset] = queue_.AllocateArgumentBuffer(seq_id_, encoder_argbuf_size);
  encoder_info->allocated_argbuf = gpu_buffer_;
  encoder_info->allocated_argbuf_offset = offset;
  encoder_info->allocated_argbuf_mapping = gpu_buffer_contents;
  encoder_current = encoder_info;

  currentFrameStatistics().compute_pass_count++;

  return encoder_info;
}

EncoderData *
ArgumentEncodingContext::startBlitPass() {
  assert(!encoder_current);
  auto encoder_info = allocate<BlitEncoderData>();
  encoder_info->type = EncoderType::Blit;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->cmd_head.type = WMTBlitCommandNop;
  encoder_info->cmd_head.next.set(0);
  encoder_info->cmd_tail = (wmtcmd_base *)&encoder_info->cmd_head;
  encoder_current = encoder_info;

  currentFrameStatistics().blit_pass_count++;

  return encoder_info;
}

void
ArgumentEncodingContext::endPass() {
  assert(encoder_current);
  encoder_last->next = encoder_current;
  encoder_last = encoder_current;

  if (encoder_current->id != ~0ull) {
    if (encoder_current->type == EncoderType::Render) {
      vro_state_.endEncoder();
      auto render_encoder = static_cast<RenderEncoderData *>(encoder_current);

      if (render_encoder->depth.attachment && !(render_encoder->dsv_readonly_flags & 1))
        access<PipelineStage::Pixel>(
            render_encoder->depth.attachment->allocation->descriptor, render_encoder->depth.attachment->key,
            ResourceAccess::Write
        );
      if (render_encoder->stencil.attachment && !(render_encoder->dsv_readonly_flags & 2))
        access<PipelineStage::Pixel>(
            render_encoder->stencil.attachment->allocation->descriptor, render_encoder->stencil.attachment->key,
            ResourceAccess::Write
        );

      render_encoder->fence_wait_vertex =
          fence_locality_.collectAndSimplifyWaits(render_encoder->fence_wait_vertex, render_encoder->encoder_id_vertex);
      encoder_current->fence_wait =
          fence_locality_.collectAndSimplifyWaits(encoder_current->fence_wait, encoder_last->id, true);
    } else {
      encoder_current->fence_wait =
          fence_locality_.collectAndSimplifyWaits(encoder_current->fence_wait, encoder_last->id);
    }
  }

  encoder_current = nullptr;
  encoder_count_++;
}

std::pair<WMT::Buffer, size_t>
ArgumentEncodingContext::allocateTempBuffer(size_t size, size_t alignment) {
  return queue_.AllocateTempBuffer(seq_id_, size, alignment);
};

AllocatedTempBufferSlice
ArgumentEncodingContext::allocateTempBuffer1(size_t size, size_t alignment) {
  return queue_.AllocateTempBuffer1(seq_id_, size, alignment);
};

void
ArgumentEncodingContext::beginVisibilityResultQuery(Rc<VisibilityResultQuery> &&query) {
  query->begin(seq_id_, vro_state_.getNextReadOffset());
  active_visibility_query_count_++;
  pending_queries_.push_back(std::move(query));
}
void
ArgumentEncodingContext::endVisibilityResultQuery(Rc<VisibilityResultQuery> &&query) {
  query->end(seq_id_, vro_state_.getNextReadOffset());
  assert(active_visibility_query_count_);
  active_visibility_query_count_--;
}
void
ArgumentEncodingContext::bumpVisibilityResultOffset() {
  auto render_encoder = currentRenderEncoder();
  render_encoder->use_visibility_result = render_encoder->use_visibility_result || bool(active_visibility_query_count_);

  uint64_t offset;
  if (vro_state_.tryGetNextWriteOffset(active_visibility_query_count_, offset)) {
    auto &cmd = encodeRenderCommand<wmtcmd_render_setvisibilitymode>();
    cmd.type = WMTRenderCommandSetVisibilityMode;
    if (~offset == 0) {
      cmd.mode = WMTVisibilityResultModeDisabled;
      cmd.offset = 0;
    } else {
      cmd.mode = WMTVisibilityResultModeCounting;
      cmd.offset = offset << 3;
    }
  }
}

FrameStatistics&
ArgumentEncodingContext::currentFrameStatistics() {
  return queue_.statistics.at(frame_id_);
}

void
ArgumentEncodingContext::sampleTimestamp(Rc<TimestampQuery> &&query) {
  assert(!encoder_current);
  if (encoder_last && encoder_last->type == EncoderType::SampleTimestamp) {
    timestamp_state_.coalesceQuery(query.ptr());
    static_cast<SampleTimestampData *>(encoder_last)->queries.push_back(std::move(query));
    return;
  }
  auto encoder_info = allocate<SampleTimestampData>();
  encoder_info->type = EncoderType::SampleTimestamp;
  encoder_info->id = ~0ull;
  encoder_info->readback_index = timestamp_state_.addQuery(query.ptr());
  encoder_info->queries = {};
  encoder_info->queries.push_back(std::move(query));

  encoder_current = encoder_info;
  endPass();
}

void
ArgumentEncodingContext::resolveComputePassBarrier() {
  assert(encoder_current);
  assert(encoder_current->type == EncoderType::Compute);
  auto &barrier_state = encoder_current->barrier_state;
  if (barrier_state.barrierSet & ~intrapass_barrier_control_bits_) {
    auto &cmd = encodeComputeCommand<wmtcmd_compute_memory_barrier>();
    cmd.type = WMTComputeCommandMemoryBarrier;
    cmd.scope = WMTBarrierScopeBuffers | WMTBarrierScopeTextures;
    barrier_state.barrierSet = 0;
  }
}

void
ArgumentEncodingContext::resolveRenderPassBarrier() {
  assert(encoder_current);
  assert(encoder_current->type == EncoderType::Render);
  auto &barrier_state = encoder_current->barrier_state;
  if ((barrier_state.barrierPreRasterAfterFragmentSet | barrier_state.barrierSet) & ~intrapass_barrier_control_bits_) {
    auto &cmd = encodeRenderCommand<wmtcmd_render_split_pass>();
    cmd.type = WMTRenderCommandSplitPass;
    cmd.fence = split_fences_[split_fence_cursor_++ & 3];
    split_barrier_count_++;
    barrier_state.barrierSet = 0;
    barrier_state.barrierPreRasterSet = 0;
    barrier_state.barrierFragmentAfterPreRasterSet = 0;
    barrier_state.barrierPreRasterAfterFragmentSet = 0;
    return;
  }
  // Individual barriers
  if (barrier_state.barrierSet & ~intrapass_barrier_control_bits_) {
    tile_barrier_cmd.dispatch();
    barrier_state.barrierSet = 0;
  }
  if (barrier_state.barrierPreRasterSet & ~intrapass_barrier_control_bits_) {
    auto &cmd = encodeRenderCommand<wmtcmd_render_memory_barrier>();
    cmd.type = WMTRenderCommandMemoryBarrier;
    cmd.scope = WMTBarrierScopeBuffers | WMTBarrierScopeTextures;
    cmd.stages_before = WMTRenderStagePreRaster;
    cmd.stages_after = WMTRenderStagePreRaster;
    barrier_state.barrierPreRasterSet = 0;
  }
  if (barrier_state.barrierFragmentAfterPreRasterSet & ~intrapass_barrier_control_bits_) {
    auto &cmd = encodeRenderCommand<wmtcmd_render_memory_barrier>();
    cmd.type = WMTRenderCommandMemoryBarrier;
    cmd.scope = WMTBarrierScopeBuffers | WMTBarrierScopeTextures;
    cmd.stages_before = WMTRenderStageFragment;
    cmd.stages_after = WMTRenderStagePreRaster;
    barrier_state.barrierFragmentAfterPreRasterSet = 0;
  }
}

void
ArgumentEncodingContext::$$setEncodingContext(uint64_t seq_id, uint64_t frame_id) {
  current_buffer_chunk_ = 0;
  cpu_buffer_ = cpu_buffer_chunks_[current_buffer_chunk_].ptr;
  cpu_buffer_offset_ = 0;
  seq_id_ = seq_id;
  frame_id_ = frame_id;
}

constexpr unsigned kEncoderOptimizerThreshold = 64;

QueryReadbacks
ArgumentEncodingContext::flushCommands(WMT::CommandBuffer &cmdbuf, uint64_t seqId, uint64_t event_seq_id) {
  assert(!encoder_current);
  last_flush_pure_m4_ = false;

  unsigned encoder_count = encoder_count_;
  unsigned encoder_index = 0;
  EncoderData **encoders =
      reinterpret_cast<EncoderData **>(allocate_cpu_heap(sizeof(EncoderData *) * encoder_count, alignof(EncoderData *))
      );

  {
    EncoderData *current = encoder_head.next;
    while (current) {
      encoders[encoder_index++] = current;
      current = current->next;
    }
    assert(encoder_index == encoder_count);
  }

  if (encoder_count > 1) {
    static const bool linear_graph = []() {
      auto v = env::getEnvVar("DXMT_LINEAR_PASS_GRAPH");
      return v.empty() || v != "0";
    }();
    static uint64_t g_pg_frames = 0, g_pg_passes = 0, g_pg_clears = 0, g_pg_renders = 0, g_pg_resolves = 0, g_pg_scans = 0;

    if (!linear_graph) {
      unsigned j, i;
      for (j = encoder_count - 2; j != ~0u; j--) {
        if (encoders[j]->type != EncoderType::Clear && encoders[j]->type != EncoderType::Render)
          continue;
        for (i = j + 1; i < encoder_count; i++) {
          if (encoders[i]->type == EncoderType::Null)
            continue;
          g_pg_scans++;
          if (checkEncoderRelation(encoders[j], encoders[i]) == DXMT_ENCODER_LIST_OP_SYNCHRONIZE)
            break;
        }
      }
    } else {
      constexpr size_t kTableSize = 256;
      constexpr size_t kTableMask = kTableSize - 1;
      constexpr uint32_t kInvalidIdx = ~0u;

      struct Slot {
        uintptr_t key = 0;
        uint32_t idx = kInvalidIdx;
        uint32_t epoch = 0;
      };
      std::array<Slot, kTableSize> clear_map = {};
      std::array<Slot, kTableSize> depth_clear_map = {};
      std::array<Slot, kTableSize> stencil_clear_map = {};
      std::array<Slot, kTableSize> render_map = {};
      std::array<Slot, kTableSize> resolve_render_map = {};
      std::array<Slot, kTableSize> dsv_render_map = {};
      for (auto &s : clear_map) s.idx = kInvalidIdx;
      for (auto &s : depth_clear_map) s.idx = kInvalidIdx;
      for (auto &s : stencil_clear_map) s.idx = kInvalidIdx;
      for (auto &s : render_map) s.idx = kInvalidIdx;
      for (auto &s : resolve_render_map) s.idx = kInvalidIdx;
      for (auto &s : dsv_render_map) s.idx = kInvalidIdx;

      auto hash_key = [](uintptr_t k) -> size_t {
        uint64_t h = static_cast<uint64_t>(k);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return static_cast<size_t>(h) & kTableMask;
      };
      auto lookup_slot = [&](std::array<Slot, kTableSize> &tbl, uintptr_t key, uint32_t ep) -> uint32_t {
        if (!key) return kInvalidIdx;
        size_t pos = hash_key(key);
        for (size_t probe = 0; probe < 8; probe++) {
          auto &s = tbl[(pos + probe) & kTableMask];
          if (s.key == key && s.epoch == ep && s.idx != kInvalidIdx)
            return s.idx;
          if (s.key == 0)
            return kInvalidIdx;
        }
        return kInvalidIdx;
      };
      auto insert_slot = [&](std::array<Slot, kTableSize> &tbl, uintptr_t key, uint32_t idx, uint32_t ep) {
        if (!key) return;
        size_t pos = hash_key(key);
        size_t free_pos = kTableSize;
        for (size_t probe = 0; probe < 8; probe++) {
          size_t cur_pos = (pos + probe) & kTableMask;
          auto &s = tbl[cur_pos];
          if (s.key == key) {
            s = {key, idx, ep};
            return;
          }
          if (s.key == 0) {
            tbl[free_pos < kTableSize ? free_pos : cur_pos] = {key, idx, ep};
            return;
          }
          if (free_pos == kTableSize && (s.epoch != ep || s.idx == kInvalidIdx))
            free_pos = cur_pos;
        }
        tbl[free_pos < kTableSize ? free_pos : pos] = {key, idx, ep};
      };
      auto clear_slot = [&](std::array<Slot, kTableSize> &tbl, uintptr_t key) {
        if (!key) return;
        size_t pos = hash_key(key);
        for (size_t probe = 0; probe < 8; probe++) {
          auto &s = tbl[(pos + probe) & kTableMask];
          if (s.key == key) {
            s.idx = kInvalidIdx;
            return;
          }
          if (s.key == 0)
            return;
        }
      };

      constexpr uint32_t kMaxReorderScan = 24;
      auto can_reorder_across = [&](uint32_t from, uint32_t to) -> bool {
        if (to <= from + 1)
          return true;
        if (to - from > kMaxReorderScan)
          return false;
        EncoderData *former = encoders[from];
        EncoderData *latter = encoders[to];
        for (uint32_t k = from + 1; k < to; k++) {
          EncoderData *mid = encoders[k];
          if (mid->type == EncoderType::Null)
            continue;
          g_pg_scans++;
          if (hasDataDependency(mid, former) || hasDataDependency(latter, mid))
            return false;
        }
        return true;
      };

      auto primary_rt_key = [](RenderEncoderData *r) -> uintptr_t {
        for (unsigned c = 0; c < r->render_target_count; c++) {
          if (r->colors[c].attachment)
            return reinterpret_cast<uintptr_t>(r->colors[c].attachment.ptr());
        }
        if (r->depth.attachment)
          return reinterpret_cast<uintptr_t>(r->depth.attachment.ptr());
        if (r->stencil.attachment)
          return reinterpret_cast<uintptr_t>(r->stencil.attachment.ptr());
        return 0;
      };

      uint32_t cur_epoch = 1;
      for (uint32_t i = 0; i < encoder_count; i++) {
        EncoderData *cur = encoders[i];
        if (cur->type == EncoderType::SignalEvent || cur->type == EncoderType::WaitForEvent ||
            cur->type == EncoderType::SampleTimestamp) {
          cur_epoch++;
          continue;
        }
        if (cur->type == EncoderType::Clear) {
          auto *clr = static_cast<ClearEncoderData *>(cur);
          uintptr_t key = reinterpret_cast<uintptr_t>(clr->attachment.ptr());
          if (clr->clear_dsv) {
            uint32_t ridx = lookup_slot(dsv_render_map, key, cur_epoch);
            if (ridx != kInvalidIdx && encoders[ridx]->type == EncoderType::Render && can_reorder_across(ridx, i)) {
              g_pg_scans++;
              checkEncoderRelation(encoders[ridx], cur);
            }
            if (clr->clear_dsv & 1)
              insert_slot(depth_clear_map, key, i, cur_epoch);
            if (clr->clear_dsv & 2)
              insert_slot(stencil_clear_map, key, i, cur_epoch);
          } else {
            insert_slot(clear_map, key, i, cur_epoch);
          }
          continue;
        }
        if (cur->type == EncoderType::Resolve) {
          auto *res = static_cast<ResolveEncoderData *>(cur);
          uintptr_t src_alloc = reinterpret_cast<uintptr_t>(res->src->allocation);
          uint32_t ridx = lookup_slot(resolve_render_map, src_alloc, cur_epoch);
          if (ridx != kInvalidIdx && encoders[ridx]->type == EncoderType::Render && can_reorder_across(ridx, i)) {
            g_pg_scans++;
            auto op = checkEncoderRelation(encoders[ridx], cur);
            if (cur->type == EncoderType::Null) {
              g_pg_resolves++;
              (void)op;
            }
          }
          continue;
        }
        if (cur->type == EncoderType::Render) {
          auto *r = static_cast<RenderEncoderData *>(cur);
          // 1) Fold pending Clear passes targeting any attachment of this Render pass.
          auto try_fold_clear = [&](std::array<Slot, kTableSize> &tbl, uintptr_t att_key) {
            uint32_t cidx = lookup_slot(tbl, att_key, cur_epoch);
            if (cidx != kInvalidIdx && encoders[cidx]->type == EncoderType::Clear && can_reorder_across(cidx, i)) {
              g_pg_scans++;
              checkEncoderRelation(encoders[cidx], cur);
              if (encoders[cidx]->type == EncoderType::Null) {
                g_pg_clears++;
                clear_slot(tbl, att_key);
              }
            }
          };
          for (unsigned c = 0; c < r->render_target_count; c++) {
            if (r->colors[c].attachment)
              try_fold_clear(clear_map, reinterpret_cast<uintptr_t>(r->colors[c].attachment.ptr()));
          }
          if (r->depth.attachment)
            try_fold_clear(depth_clear_map, reinterpret_cast<uintptr_t>(r->depth.attachment.ptr()));
          if (r->stencil.attachment)
            try_fold_clear(stencil_clear_map, reinterpret_cast<uintptr_t>(r->stencil.attachment.ptr()));

          // 2) Merge with previous compatible Render pass sharing the same primary attachment.
          uintptr_t rkey = primary_rt_key(r);
          uint32_t prev_idx = lookup_slot(render_map, rkey, cur_epoch);
          if (prev_idx != kInvalidIdx && encoders[prev_idx]->type == EncoderType::Render &&
              can_reorder_across(prev_idx, i)) {
            g_pg_scans++;
            checkEncoderRelation(encoders[prev_idx], cur);
            if (encoders[prev_idx]->type == EncoderType::Null)
              g_pg_renders++;
          }
          insert_slot(render_map, rkey, i, cur_epoch);
          for (unsigned c = 0; c < r->render_target_count; c++) {
            if (!r->colors[c].attachment)
              continue;
            uintptr_t alloc_c = reinterpret_cast<uintptr_t>(r->colors[c].attachment->allocation);
            insert_slot(resolve_render_map, alloc_c, i, cur_epoch);
          }
          if (r->depth.attachment)
            insert_slot(dsv_render_map, reinterpret_cast<uintptr_t>(r->depth.attachment.ptr()), i, cur_epoch);
          if (r->stencil.attachment)
            insert_slot(dsv_render_map, reinterpret_cast<uintptr_t>(r->stencil.attachment.ptr()), i, cur_epoch);
        }
      }
    }

    g_pg_frames++;
    g_pg_passes += encoder_count;
    if (trace_enabled_ && (g_pg_frames == 1 || (g_pg_frames % 120) == 0)) {
      fprintf(stderr, "[dxmt-pass] mode=%s frames=%llu passes=%llu clearFold=%llu renderMerge=%llu resolveFold=%llu avgScan=%.2f\n",
              linear_graph ? "linear" : "legacy",
              (unsigned long long)g_pg_frames,
              (unsigned long long)g_pg_passes,
              (unsigned long long)g_pg_clears,
              (unsigned long long)g_pg_renders,
              (unsigned long long)g_pg_resolves,
              g_pg_frames ? (double)g_pg_scans / (double)g_pg_frames : 0.0);
      fflush(stderr);
    }
  }

  QueryReadbacks readbacks{};

  if (auto count = vro_state_.reset()) {
    readbacks.visibility = std::make_unique<VisibilityResultReadback>(
        device_, seqId, count, pending_queries_
    );
  }
  std::erase_if(pending_queries_, [=](auto &query) -> bool { return query->queryEndAt() == seqId; });

  auto ensure_legacy_cmdbuf = [&]() {
    if (!cmdbuf.handle)
      cmdbuf = queue_.createLegacyCommandBuffer();
  };
  if (timestamp_state_.hasPendingSamples()) {
    if (m4_backend_ == NULL_OBJECT_HANDLE)
      ensure_legacy_cmdbuf();
  }
  readbacks.timestamp = timestamp_state_.flush(cmdbuf, m4_backend_);

  std::vector<WMTBatchPassDesc> batch;
  std::vector<EncoderData *> deferred_destroy;
  if (batch_encode_enabled_ && encoder_index > 0) {
    batch.reserve(std::min<unsigned>(encoder_index, 256));
    deferred_destroy.reserve(std::min<unsigned>(encoder_index, 256));
  }

  auto alloc_fences = [&](const std::vector<obj_handle_t> &vec, struct WMTMemoryPointer &ptr_out, uint32_t &cnt_out) {
    cnt_out = static_cast<uint32_t>(vec.size());
    if (vec.empty()) {
      ptr_out.set(nullptr);
      return;
    }
    auto *dst = static_cast<obj_handle_t *>(allocate_cpu_heap(sizeof(obj_handle_t) * vec.size(), alignof(obj_handle_t)));
    memcpy(dst, vec.data(), sizeof(obj_handle_t) * vec.size());
    ptr_out.set(dst);
  };

  auto destroy_deferred = [&]() {
    for (EncoderData *enc : deferred_destroy) {
      switch (enc->type) {
      case EncoderType::Render: static_cast<RenderEncoderData *>(enc)->~RenderEncoderData(); break;
      case EncoderType::Compute: static_cast<ComputeEncoderData *>(enc)->~ComputeEncoderData(); break;
      case EncoderType::Blit: static_cast<BlitEncoderData *>(enc)->~BlitEncoderData(); break;
      case EncoderType::Clear: static_cast<ClearEncoderData *>(enc)->~ClearEncoderData(); break;
      case EncoderType::Resolve: static_cast<ResolveEncoderData *>(enc)->~ResolveEncoderData(); break;
      case EncoderType::SignalEvent: static_cast<SignalEventData *>(enc)->~SignalEventData(); break;
      case EncoderType::WaitForEvent: static_cast<WaitForEventData *>(enc)->~WaitForEventData(); break;
      default: break;
      }
    }
    deferred_destroy.clear();
  };

  std::vector<obj_handle_t> f_w_pre, f_w_frag, f_u_pre, f_u_frag;
  FenceSet pending_ts_wait;
  bool wait_ts_fence = false;
  FenceSet active_chunk_fences;
  bool chunk_barrier_triggered = false;
  uint64_t chunk_min_enc_id = ~0ull;
  uint64_t chunk_max_enc_id = 0;
  bool chunk_uses_legacy = false;
  bool chunk_used_m4 = false;
  bool m4_finalized = false;
  obj_handle_t pending_present_drawable = NULL_OBJECT_HANDLE;
  double pending_present_after = 0.0;
  auto flush_batch_ex = [&](bool finalize_chunk) {
    if (m4_backend_ != NULL_OBJECT_HANDLE && !chunk_uses_legacy) {
      if (batch.empty() && !finalize_chunk && pending_present_drawable == NULL_OBJECT_HANDLE)
        return;
      if (auto *mgr = residency_mgr_.load(std::memory_order_acquire))
        mgr->flush();
      struct WMT4EventWait waits[2];
      uint32_t wait_count = 0;
      if (pending_init_event_val_ != 0 && pending_init_event_ != NULL_OBJECT_HANDLE) {
        waits[wait_count++] = {pending_init_event_, pending_init_event_val_};
        pending_init_event_val_ = 0;
      }
      if (m4_pending_legacy_seq_ != 0 && m4_handoff_event_) {
        waits[wait_count++] = {m4_handoff_event_.handle, m4_pending_legacy_seq_};
        m4_pending_legacy_seq_ = 0;
      }
      obj_handle_t sig_ev = finalize_chunk ? queue_.event.handle : (m4_handoff_event_ ? m4_handoff_event_.handle : NULL_OBJECT_HANDLE);
      uint64_t sig_val = finalize_chunk ? event_seq_id : (m4_handoff_event_ ? ++m4_last_gpu_seq_ : 0);
      obj_handle_t mon = finalize_chunk ? completion_monitor_ : NULL_OBJECT_HANDLE;
      uint64_t mon_seq = finalize_chunk ? completion_seq_ : 0;
      if (pending_present_drawable != NULL_OBJECT_HANDLE) {
        WMT4Backend_submitBatchPresent(
            m4_backend_, batch.empty() ? nullptr : batch.data(), static_cast<uint32_t>(batch.size()),
            wait_count ? waits : nullptr, wait_count,
            sig_ev, sig_val, mon, mon_seq,
            pending_present_drawable, pending_present_after
        );
        pending_present_drawable = NULL_OBJECT_HANDLE;
        pending_present_after = 0.0;
      } else {
        WMT4Backend_submitBatchEx(
            m4_backend_, batch.empty() ? nullptr : batch.data(), static_cast<uint32_t>(batch.size()),
            wait_count ? waits : nullptr, wait_count,
            sig_ev, sig_val, mon, mon_seq
        );
      }
      if (finalize_chunk)
        m4_finalized = true;
      chunk_used_m4 = true;
    } else if (!batch.empty()) {
      ensure_legacy_cmdbuf();
      cmdbuf.encodeBatch(batch.data(), static_cast<uint32_t>(batch.size()));
    }
    if (!batch.empty()) {
      batch_encode_calls_++;
      batch_encode_passes_ += batch.size();
      batch.clear();
      destroy_deferred();
    }
  };
  auto flush_batch = [&]() { flush_batch_ex(false); };
  auto encode_m4_direct_present = [&](WMT::Texture src, DXMTPresentMetadata metadata, double after,
                                      FenceSet &w_fences, FenceSet &u_fences,
                                      const Rc<Presenter> &presenter, bool allow_mailbox) -> bool {
    Presenter::M4DirectPresentInfo info;
    Presenter::MailboxTicket mb_ticket;
    bool use_mailbox = false;
    if (allow_mailbox && presenter->tryAcquireMailboxRenderTarget(src, true, info, mb_ticket)) {
      presenter->ensureMailboxSlotResident(mb_ticket.slot, residency_mgr_.load(std::memory_order_acquire));
      use_mailbox = true;
    } else {
      auto t0 = clock::now();
      bool ok = presenter->acquireM4DirectPresent(src, info);
      auto t1 = clock::now();
      currentFrameStatistics().drawable_blocking_interval += (t1 - t0);
      if (!ok)
        return false;
    }
    presenter->ensureGammaLutResident(residency_mgr_.load(std::memory_order_acquire));
    active_chunk_fences.merge(u_fences);
    pending_ts_wait.merge(u_fences);
    f_w_pre.clear(); f_w_frag.clear(); f_u_pre.clear(); f_u_frag.clear();
    if (info.fast_copy) {
      if (wait_ts_fence && timestamp_fence_)
        f_w_pre.push_back(timestamp_fence_.handle);
      w_fences.forEach([&](auto id) { f_w_pre.push_back(fence_pool_[id].handle); });
      u_fences.forEach([&](auto id) { f_u_pre.push_back(fence_pool_[id].handle); });
      auto *copy_cmd = static_cast<wmtcmd_blit_copy_texture *>(
          allocate_cpu_heap(sizeof(wmtcmd_blit_copy_texture), 16));
      *copy_cmd = {};
      copy_cmd->type = WMTBlitCommandCopyTexture;
      copy_cmd->next.set(nullptr);
      copy_cmd->src = src.handle;
      copy_cmd->dst = info.target_texture.handle;
      WMTBatchPassDesc bp{};
      bp.type = WMTBatchPassBlit;
      bp.flags = WMTBatchFlagDstNoResidency;
      bp.cmd_head.set(copy_cmd);
      alloc_fences(f_w_pre, bp.wait_fences_pre, bp.wait_fences_pre_count);
      alloc_fences(f_u_pre, bp.update_fences_pre, bp.update_fences_pre_count);
      batch.push_back(bp);
    } else {
      if (wait_ts_fence && timestamp_fence_)
        f_w_frag.push_back(timestamp_fence_.handle);
      w_fences.forEach([&](auto id) { f_w_frag.push_back(fence_pool_[id].handle); });
      u_fences.forEach([&](auto id) { f_u_frag.push_back(fence_pool_[id].handle); });
      auto *rp_storage = static_cast<WMTRenderPassInfo *>(
          allocate_cpu_heap(sizeof(WMTRenderPassInfo), alignof(WMTRenderPassInfo)));
      WMT::InitializeRenderPassInfo(*rp_storage);
      rp_storage->colors[0].load_action = WMTLoadActionDontCare;
      rp_storage->colors[0].store_action = WMTStoreActionStore;
      rp_storage->colors[0].texture = info.target_texture;
      auto *meta = static_cast<DXMTPresentMetadata *>(
          allocate_cpu_heap(sizeof(DXMTPresentMetadata), alignof(DXMTPresentMetadata)));
      *meta = metadata;
      auto *c_tex0 = static_cast<wmtcmd_render_settexture *>(allocate_cpu_heap(sizeof(wmtcmd_render_settexture), 16));
      auto *c_tex1 = static_cast<wmtcmd_render_settexture *>(allocate_cpu_heap(sizeof(wmtcmd_render_settexture), 16));
      auto *c_bytes = static_cast<wmtcmd_render_setbytes *>(allocate_cpu_heap(sizeof(wmtcmd_render_setbytes), 16));
      auto *c_pso = static_cast<wmtcmd_render_setpso *>(allocate_cpu_heap(sizeof(wmtcmd_render_setpso), 16));
      auto *c_vp = static_cast<wmtcmd_render_setviewport *>(allocate_cpu_heap(sizeof(wmtcmd_render_setviewport), 16));
      auto *c_draw = static_cast<wmtcmd_render_draw *>(allocate_cpu_heap(sizeof(wmtcmd_render_draw), 16));
      *c_tex0 = {}; c_tex0->type = WMTRenderCommandSetFragmentTexture; c_tex0->texture = src.handle; c_tex0->index = 0; c_tex0->next.set(c_tex1);
      *c_tex1 = {}; c_tex1->type = WMTRenderCommandSetFragmentTexture; c_tex1->texture = info.gamma_lut.handle; c_tex1->index = 1; c_tex1->next.set(c_bytes);
      *c_bytes = {}; c_bytes->type = WMTRenderCommandSetFragmentBytes; c_bytes->bytes.set(meta); c_bytes->length = sizeof(DXMTPresentMetadata); c_bytes->index = 0; c_bytes->next.set(c_pso);
      *c_pso = {}; c_pso->type = WMTRenderCommandSetPSO; c_pso->pso = info.pso.handle; c_pso->next.set(c_vp);
      *c_vp = {}; c_vp->type = WMTRenderCommandSetViewport; c_vp->viewport = {0, 0, info.width, info.height, 0, 1}; c_vp->next.set(c_draw);
      *c_draw = {}; c_draw->type = WMTRenderCommandDraw; c_draw->primitive_type = WMTPrimitiveTypeTriangle; c_draw->vertex_start = 0; c_draw->vertex_count = 3; c_draw->instance_count = 1; c_draw->base_instance = 0; c_draw->next.set(nullptr);
      WMTBatchPassDesc bp{};
      bp.type = WMTBatchPassRender;
      bp.flags = use_mailbox ? 0 : WMTBatchFlagDstNoResidency;
      bp.render_pass_info.set(rp_storage);
      bp.cmd_head.set(c_tex0);
      alloc_fences(f_w_frag, bp.wait_fences_frag, bp.wait_fences_frag_count);
      alloc_fences(f_u_frag, bp.update_fences_frag, bp.update_fences_frag_count);
      batch.push_back(bp);
    }
    if (use_mailbox) {
      mb_ticket.presenter = presenter;
      pending_mailbox_tickets_.push_back(std::move(mb_ticket));
    } else {
      pending_present_drawable = info.drawable.handle;
      pending_present_after = after;
    }
    return true;
  };
  auto enter_legacy = [&]() {
    flush_batch();
    ensure_legacy_cmdbuf();
    if (m4_backend_ != NULL_OBJECT_HANDLE && !chunk_uses_legacy) {
      if (pending_init_event_val_ != 0 && pending_init_event_ != NULL_OBJECT_HANDLE) {
        cmdbuf.encodeWaitForEvent(queue_.initializer.event(), pending_init_event_val_);
        pending_init_event_val_ = 0;
      }
      if (chunk_used_m4 && m4_handoff_event_)
        cmdbuf.encodeWaitForEvent(m4_handoff_event_, m4_last_gpu_seq_);
      chunk_uses_legacy = true;
    }
  };

  while (encoder_index) {
    auto current = encoders[encoder_count - encoder_index];
    if (current->id != ~0ull) {
      if (chunk_min_enc_id == ~0ull) {
        chunk_min_enc_id = current->id;
        chunk_max_enc_id = current->id;
      } else {
        uint64_t next_min = std::min(chunk_min_enc_id, current->id);
        uint64_t next_max = std::max(chunk_max_enc_id, current->id);
        if ((next_max - next_min) >= (kParityLane - 32)) {
          // Guard against intra-command-buffer fence_pool_ wraparound when > ~240 render passes occur.
          if (m4_backend_ != NULL_OBJECT_HANDLE && !chunk_uses_legacy) {
            flush_batch();
          } else {
            flush_batch();
            barrierOnQueue(cmdbuf);
          }
          pending_ts_wait = {};
          wait_ts_fence = false;
          active_chunk_fences = {};
          chunk_barrier_triggered = true;
          chunk_min_enc_id = current->id;
          chunk_max_enc_id = current->id;
        } else {
          chunk_min_enc_id = next_min;
          chunk_max_enc_id = next_max;
        }
      }
    }
    if (chunk_barrier_triggered) {
      // Pre-barrier passes are ordered by barrierOnQueue; drop stale fence waits so wrapped IDs cannot self-wait.
      current->fence_wait.intersect(active_chunk_fences);
      if (current->type == EncoderType::Render)
        static_cast<RenderEncoderData *>(current)->fence_wait_vertex.intersect(active_chunk_fences);
    }
    switch (current->type) {
    case EncoderType::Render: {
      auto data = static_cast<RenderEncoderData *>(current);
      auto *rp_storage = static_cast<WMTRenderPassInfo *>(
          allocate_cpu_heap(sizeof(WMTRenderPassInfo), alignof(WMTRenderPassInfo))
      );
      WMTRenderPassInfo &render_pass_info = *rp_storage;
      WMT::InitializeRenderPassInfo(render_pass_info);
      {
        for (unsigned i = 0; i < std::size(render_pass_info.colors); i++) {
          auto &color_data = data->colors[i];
          if (!color_data.attachment)
            continue;
          auto &color_info = render_pass_info.colors[i];
          color_info.texture = color_data.attachment.texture();
          color_info.load_action = color_data.load_action;
          color_info.store_action = color_data.store_action;
          color_info.level = color_data.level;
          color_info.slice = color_data.slice;
          color_info.depth_plane = color_data.depth_plane;
          color_info.clear_color = color_data.clear_color;
          color_info.resolve_texture = color_data.resolve_attachment.texture();
          color_info.resolve_level = color_data.resolve_level;
          color_info.resolve_slice = color_data.resolve_slice;
          color_info.resolve_depth_plane = color_data.resolve_depth_plane;
        }
        if (data->depth.attachment) {
          auto &depth_info = render_pass_info.depth;
          auto &depth_data = data->depth;
          depth_info.texture = depth_data.attachment.texture();
          depth_info.load_action = depth_data.load_action;
          depth_info.store_action = depth_data.store_action;
          depth_info.level = depth_data.level;
          depth_info.slice = depth_data.slice;
          depth_info.depth_plane = depth_data.depth_plane;
          depth_info.clear_depth = depth_data.clear_depth;
        }
        if (data->stencil.attachment) {
          auto &stencil_info = render_pass_info.stencil;
          auto &stencil_data = data->stencil;
          stencil_info.texture = stencil_data.attachment.texture();
          stencil_info.load_action = stencil_data.load_action;
          stencil_info.store_action = stencil_data.store_action;
          stencil_info.level = stencil_data.level;
          stencil_info.slice = stencil_data.slice;
          stencil_info.depth_plane = stencil_data.depth_plane;
          stencil_info.clear_stencil = stencil_data.clear_stencil;
        }
        render_pass_info.default_raster_sample_count = data->default_raster_sample_count;
        render_pass_info.render_target_array_length = data->render_target_array_length;
        render_pass_info.render_target_width = data->render_target_width;
        render_pass_info.render_target_height = data->render_target_height;
      }
      if (data->use_visibility_result) {
        assert(readbacks.visibility);
        render_pass_info.visibility_buffer = readbacks.visibility->visibility_result_heap;
      }
      auto has_split_pass = [](wmtcmd_base *next) -> bool {
        while (next) {
          if (static_cast<WMTRenderCommandType>(next->type) == WMTRenderCommandSplitPass)
            return true;
          next = static_cast<wmtcmd_base *>(next->next.get());
        }
        return false;
      };
      bool has_gs_ts_tasks = !data->gs_arg_marshal_tasks.empty() || !data->ts_arg_marshal_tasks.empty();
      bool needs_split = has_split_pass(reinterpret_cast<wmtcmd_base *>(&data->cmd_head));
      if ((batch_encode_enabled_ || needs_split) && !has_gs_ts_tasks) {
        f_w_pre.clear(); f_w_frag.clear(); f_u_pre.clear(); f_u_frag.clear();
        if (wait_ts_fence && timestamp_fence_)
          f_w_pre.push_back(timestamp_fence_.handle);
        data->fence_wait.forEach(
            data->fence_wait_vertex,
            [&](auto id) { f_w_pre.push_back(fence_pool_[id].handle); },
            [&](auto id) { f_w_frag.push_back(fence_pool_[id].handle); }
        );
        data->fence_update_vertex.forEach(
            data->fence_update,
            [&](auto id) { f_u_frag.push_back(fence_pool_[id].handle); },
            [&](auto id) { f_u_pre.push_back(fence_pool_[id].handle); }
        );
        active_chunk_fences.merge(data->fence_update_vertex);
        active_chunk_fences.merge(data->fence_update);
        pending_ts_wait.merge(data->fence_update_vertex);
        pending_ts_wait.merge(data->fence_update);
        WMTBatchPassDesc p{};
        p.type = WMTBatchPassRender;
        p.flags = (data->use_geometry ? WMTBatchFlagHasGeom : 0u) |
                  (data->use_tessellation ? WMTBatchFlagHasTess : 0u) |
                  (data->use_emulated_so ? WMTBatchFlagHasSO : 0u);
        p.argbuf = data->allocated_argbuf.handle;
        p.render_pass_info.set(rp_storage);
        p.cmd_head.set(&data->cmd_head);
        alloc_fences(f_w_pre, p.wait_fences_pre, p.wait_fences_pre_count);
        alloc_fences(f_w_frag, p.wait_fences_frag, p.wait_fences_frag_count);
        alloc_fences(f_u_pre, p.update_fences_pre, p.update_fences_pre_count);
        alloc_fences(f_u_frag, p.update_fences_frag, p.update_fences_frag_count);
        if (batch_encode_enabled_) {
          batch.push_back(p);
          deferred_destroy.push_back(data);
        } else {
          // Non-batch path with SplitPass: still run single-pass encodeBatch so SplitPass splits cleanly on Apple Silicon.
          cmdbuf.encodeBatch(&p, 1);
          data->~RenderEncoderData();
        }
        break;
      }
      enter_legacy();
      auto gpu_buffer_ = data->allocated_argbuf;
      WMTRenderPassInfo marshal_rp_info;
      if (needs_split) {
        marshal_rp_info = render_pass_info;
        for (unsigned i = 0; i < std::size(marshal_rp_info.colors); i++) {
          if (marshal_rp_info.colors[i].texture) {
            marshal_rp_info.colors[i].store_action = WMTStoreActionStore;
            marshal_rp_info.colors[i].resolve_texture = NULL_OBJECT_HANDLE;
          }
        }
        if (marshal_rp_info.depth.texture)
          marshal_rp_info.depth.store_action = WMTStoreActionStore;
        if (marshal_rp_info.stencil.texture)
          marshal_rp_info.stencil.store_action = WMTStoreActionStore;
      }
      auto encoder = cmdbuf.renderCommandEncoder(needs_split ? marshal_rp_info : render_pass_info);
      if (wait_ts_fence && timestamp_fence_)
        encoder.waitForFence(timestamp_fence_, WMTRenderStagePreRaster);
      data->fence_wait.forEach(
          data->fence_wait_vertex, // if a fence is waited pre-raster, no need to wait again at fragment
          [&](auto id) { encoder.waitForFence(fence_pool_[id], WMTRenderStagePreRaster); },
          [&](auto id) { encoder.waitForFence(fence_pool_[id], WMTRenderStageFragment); }
      );
      encoder.setVertexBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_VERTEX_BUFFER);
      encoder.setVertexBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_CONSTANT_BUFFER);
      encoder.setVertexBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_ARGUMENT_TABLE);
      if (data->use_emulated_so)
        encoder.setVertexBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_STREAM_OUTPUT0);
      encoder.setFragmentBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_CONSTANT_BUFFER);
      encoder.setFragmentBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_ARGUMENT_TABLE);
      if (data->use_geometry || data->use_tessellation) {
        encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_VERTEX_BUFFER);
        encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_DRAW_ARGUMENTS);
        if (data->use_tessellation) {
          encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_CONSTANT_BUFFER2);
          encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_ARGUMENT_TABLE2);
        }
        encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_CONSTANT_BUFFER);
        encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_ARGUMENT_TABLE);
        encoder.setMeshBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_CONSTANT_BUFFER);
        encoder.setMeshBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_ARGUMENT_TABLE);
      }
      if (data->gs_arg_marshal_tasks.size()) {
        auto task_count = data->gs_arg_marshal_tasks.size();
        struct GS_MARSHAL_TASK {
          uint64_t draw_args;
          uint64_t dispatch_args_out;
          uint64_t max_object_threadgroups;
          uint32_t vertex_count_per_warp;
          uint32_t end_of_command;
        };
        auto [mapped_task_data, task_data_buffer, task_data_buffer_offset] =
            queue_.AllocateArgumentBuffer(seq_id_, sizeof(GS_MARSHAL_TASK) * task_count);
        auto tasks_data = (GS_MARSHAL_TASK *)mapped_task_data;
        for (unsigned i = 0; i<task_count; i++) {
          auto & task = data->gs_arg_marshal_tasks[i];
          tasks_data[i].draw_args = task.draw_arguments_va;
          tasks_data[i].dispatch_args_out = task.dispatch_arguments_va;
          tasks_data[i].max_object_threadgroups = task.max_object_threadgroups;
          tasks_data[i].vertex_count_per_warp = task.vertex_count_per_warp;
          tasks_data[i].end_of_command = 0;
          encoder.useResource(task.draw_arguments, WMTResourceUsageRead, WMTRenderStageVertex);
          encoder.useResource(task.dispatch_arguments_buffer, WMTResourceUsageWrite, WMTRenderStageVertex);
        }
        tasks_data[task_count - 1].end_of_command = 1;
        emulated_cmd.MarshalGSDispatchArguments(encoder, task_data_buffer, task_data_buffer_offset);
      }
      if (data->ts_arg_marshal_tasks.size()) {
        auto task_count = data->ts_arg_marshal_tasks.size();
        struct TS_MARSHAL_TASK {
          uint64_t draw_args;
          uint64_t dispatch_args_out;
          uint64_t max_object_threadgroups;
          uint16_t control_point_count;
          uint16_t patch_per_group;
          uint32_t end_of_command;
        };
        auto [mapped_task_data, task_data_buffer, task_data_buffer_offset] =
            queue_.AllocateArgumentBuffer(seq_id_, sizeof(TS_MARSHAL_TASK) * task_count);
        auto tasks_data = (TS_MARSHAL_TASK *)mapped_task_data;
        for (unsigned i = 0; i<task_count; i++) {
          auto & task = data->ts_arg_marshal_tasks[i];
          tasks_data[i].draw_args = task.draw_arguments_va;
          tasks_data[i].dispatch_args_out = task.dispatch_arguments_va;
          tasks_data[i].max_object_threadgroups = task.max_object_threadgroups;
          tasks_data[i].control_point_count = task.control_point_count;
          tasks_data[i].patch_per_group = task.patch_per_group;
          tasks_data[i].end_of_command = 0;
          encoder.useResource(task.draw_arguments, WMTResourceUsageRead, WMTRenderStageVertex);
          encoder.useResource(task.dispatch_arguments_buffer, WMTResourceUsageWrite, WMTRenderStageVertex);
        }
        tasks_data[task_count - 1].end_of_command = 1;
        emulated_cmd.MarshalTSDispatchArguments(encoder, task_data_buffer, task_data_buffer_offset);
      }
      if (data->gs_arg_marshal_tasks.size() > 0 || data->ts_arg_marshal_tasks.size() > 0) {
        encoder.memoryBarrier(
            WMTBarrierScopeBuffers, WMTRenderStageVertex,
            WMTRenderStageVertex | WMTRenderStageMesh | WMTRenderStageObject
        );
      }
      if (needs_split) {
        WMT::Fence marshal_fence = split_fences_[split_fence_cursor_++ & 3];
        encoder.updateFence(marshal_fence, WMTRenderStagePreRaster);
        encoder.endEncoding();
        for (unsigned i = 0; i < std::size(render_pass_info.colors); i++) {
          if (render_pass_info.colors[i].texture)
            render_pass_info.colors[i].load_action = WMTLoadActionLoad;
        }
        if (render_pass_info.depth.texture)
          render_pass_info.depth.load_action = WMTLoadActionLoad;
        if (render_pass_info.stencil.texture)
          render_pass_info.stencil.load_action = WMTLoadActionLoad;
        f_w_pre.clear(); f_u_pre.clear(); f_u_frag.clear();
        f_w_pre.push_back(marshal_fence.handle);
        data->fence_update_vertex.forEach(
            data->fence_update,
            [&](auto id) { f_u_frag.push_back(fence_pool_[id].handle); },
            [&](auto id) { f_u_pre.push_back(fence_pool_[id].handle); }
        );
        WMTBatchPassDesc p{};
        p.type = WMTBatchPassRender;
        p.flags = (data->use_geometry ? WMTBatchFlagHasGeom : 0u) |
                  (data->use_tessellation ? WMTBatchFlagHasTess : 0u) |
                  (data->use_emulated_so ? WMTBatchFlagHasSO : 0u);
        p.argbuf = data->allocated_argbuf.handle;
        p.render_pass_info.set(rp_storage);
        p.cmd_head.set(&data->cmd_head);
        alloc_fences(f_w_pre, p.wait_fences_pre, p.wait_fences_pre_count);
        alloc_fences(f_u_pre, p.update_fences_pre, p.update_fences_pre_count);
        alloc_fences(f_u_frag, p.update_fences_frag, p.update_fences_frag_count);
        cmdbuf.encodeBatch(&p, 1);
      } else {
        encoder.encodeCommands(&data->cmd_head);
        data->fence_update_vertex.forEach(
            data->fence_update, // if a fence is updated at fragment, no need to update again pre-raster
            [&](auto id) { encoder.updateFence(fence_pool_[id], WMTRenderStageFragment); },
            [&](auto id) { encoder.updateFence(fence_pool_[id], WMTRenderStagePreRaster); }
        );
        encoder.endEncoding();
      }
      active_chunk_fences.merge(data->fence_update_vertex);
      active_chunk_fences.merge(data->fence_update);
      pending_ts_wait.merge(data->fence_update_vertex);
      pending_ts_wait.merge(data->fence_update);
      data->~RenderEncoderData();
      break;
    }
    case EncoderType::Compute: {
      auto data = static_cast<ComputeEncoderData *>(current);
      active_chunk_fences.merge(data->fence_update);
      pending_ts_wait.merge(data->fence_update);
      if (batch_encode_enabled_) {
        f_w_pre.clear(); f_u_pre.clear();
        if (wait_ts_fence && timestamp_fence_)
          f_w_pre.push_back(timestamp_fence_.handle);
        data->fence_wait.forEach([&](auto id) { f_w_pre.push_back(fence_pool_[id].handle); });
        data->fence_update.forEach([&](auto id) { f_u_pre.push_back(fence_pool_[id].handle); });
        WMTBatchPassDesc p{};
        p.type = WMTBatchPassCompute;
        p.flags = WMTBatchFlagComputeConcurrent;
        p.argbuf = data->allocated_argbuf.handle;
        p.cmd_head.set(&data->cmd_head);
        alloc_fences(f_w_pre, p.wait_fences_pre, p.wait_fences_pre_count);
        alloc_fences(f_u_pre, p.update_fences_pre, p.update_fences_pre_count);
        batch.push_back(p);
        deferred_destroy.push_back(data);
        break;
      }
      enter_legacy();
      auto encoder = cmdbuf.computeCommandEncoder(true);
      if (wait_ts_fence && timestamp_fence_)
        encoder.waitForFence(timestamp_fence_);
      data->fence_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id]); });
      struct wmtcmd_compute_setbuffer setcmd;
      setcmd.type = WMTComputeCommandSetBuffer;
      setcmd.next.set(nullptr);
      setcmd.buffer = data->allocated_argbuf;
      setcmd.offset = 0;
      setcmd.index = SM50_BINDING_INDEX_CONSTANT_BUFFER;
      encoder.encodeCommands((const wmtcmd_compute_nop *)&setcmd);
      setcmd.index = SM50_BINDING_INDEX_ARGUMENT_TABLE;
      encoder.encodeCommands((const wmtcmd_compute_nop *)&setcmd);
      encoder.encodeCommands(&data->cmd_head);
      data->fence_update.forEach([&](auto id) { encoder.updateFence(fence_pool_[id]); });
      encoder.endEncoding();
      data->~ComputeEncoderData();
      break;
    }
    case EncoderType::Blit: {
      auto data = static_cast<BlitEncoderData *>(current);
      active_chunk_fences.merge(data->fence_update);
      pending_ts_wait.merge(data->fence_update);
      if (batch_encode_enabled_) {
        f_w_pre.clear(); f_u_pre.clear();
        if (wait_ts_fence && timestamp_fence_)
          f_w_pre.push_back(timestamp_fence_.handle);
        data->fence_wait.forEach([&](auto id) { f_w_pre.push_back(fence_pool_[id].handle); });
        data->fence_update.forEach([&](auto id) { f_u_pre.push_back(fence_pool_[id].handle); });
        WMTBatchPassDesc p{};
        p.type = WMTBatchPassBlit;
        p.cmd_head.set(&data->cmd_head);
        alloc_fences(f_w_pre, p.wait_fences_pre, p.wait_fences_pre_count);
        alloc_fences(f_u_pre, p.update_fences_pre, p.update_fences_pre_count);
        batch.push_back(p);
        deferred_destroy.push_back(data);
        break;
      }
      enter_legacy();
      auto encoder = cmdbuf.blitCommandEncoder();
      if (wait_ts_fence && timestamp_fence_)
        encoder.waitForFence(timestamp_fence_);
      data->fence_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id]); });
      encoder.encodeCommands(&data->cmd_head);
      data->fence_update.forEach([&](auto id) { encoder.updateFence(fence_pool_[id]); });
      encoder.endEncoding();
      data->~BlitEncoderData();
      break;
    }
    case EncoderType::Present: {
      auto data = static_cast<PresentData *>(current);
      if (m4_backend_ != NULL_OBJECT_HANDLE && !chunk_uses_legacy && batch_encode_enabled_) {
        Presenter::MailboxTicket ticket;
        if (data->presenter->tryEnqueueZeroCopyMailbox(
                data->backbuffer, data->allow_mailbox, data->backbuffer_alloc, ticket)) {
          ticket.presenter = data->presenter;
          pending_mailbox_tickets_.push_back(std::move(ticket));
          data->~PresentData();
          break;
        }
        WMT::Texture mb_tex{NULL_OBJECT_HANDLE};
        if (data->presenter->tryAcquireMailboxFastCopy(
                data->backbuffer, data->allow_mailbox, mb_tex, ticket)) {
          data->presenter->ensureMailboxSlotResident(ticket.slot, residency_mgr_.load(std::memory_order_acquire));
          auto *copy_cmd = static_cast<wmtcmd_blit_copy_texture *>(
              allocate_cpu_heap(sizeof(wmtcmd_blit_copy_texture), 16));
          copy_cmd->type = WMTBlitCommandCopyTexture;
          copy_cmd->next.set(nullptr);
          copy_cmd->src = data->backbuffer.handle;
          copy_cmd->dst = mb_tex.handle;
          f_w_pre.clear(); f_u_pre.clear();
          if (wait_ts_fence && timestamp_fence_)
            f_w_pre.push_back(timestamp_fence_.handle);
          data->fence_wait.forEach([&](auto id) { f_w_pre.push_back(fence_pool_[id].handle); });
          data->fence_update.forEach([&](auto id) { f_u_pre.push_back(fence_pool_[id].handle); });
          active_chunk_fences.merge(data->fence_update);
          pending_ts_wait.merge(data->fence_update);
          WMTBatchPassDesc p{};
          p.type = WMTBatchPassBlit;
          p.cmd_head.set(copy_cmd);
          alloc_fences(f_w_pre, p.wait_fences_pre, p.wait_fences_pre_count);
          alloc_fences(f_u_pre, p.update_fences_pre, p.update_fences_pre_count);
          batch.push_back(p);
          ticket.presenter = data->presenter;
          pending_mailbox_tickets_.push_back(std::move(ticket));
          data->~PresentData();
          break;
        }
        if (encode_m4_direct_present(
                data->backbuffer, data->metadata, data->after,
                data->fence_wait, data->fence_update, data->presenter, data->allow_mailbox)) {
          data->~PresentData();
          break;
        }
      }
      enter_legacy();
      active_chunk_fences.merge(data->fence_update);
      pending_ts_wait.merge(data->fence_update);
      auto t0 = clock::now();
      Presenter::MailboxTicket ticket;
      auto drawable = data->presenter->encodeCommands(
          cmdbuf, data->backbuffer, data->metadata,
          [&](WMT::RenderCommandEncoder encoder) {
            if (wait_ts_fence && timestamp_fence_)
              encoder.waitForFence(timestamp_fence_, WMTRenderStageFragment);
            data->fence_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id], WMTRenderStageFragment); });
          },
          [&](WMT::RenderCommandEncoder encoder) {
            data->fence_update.forEach([&](auto id) { encoder.updateFence(fence_pool_[id], WMTRenderStageFragment); });
          },
          data->allow_mailbox, &ticket,
          [&](WMT::BlitCommandEncoder encoder) {
            if (wait_ts_fence && timestamp_fence_)
              encoder.waitForFence(timestamp_fence_);
            data->fence_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id]); });
          },
          [&](WMT::BlitCommandEncoder encoder) {
            data->fence_update.forEach([&](auto id) { encoder.updateFence(fence_pool_[id]); });
          },
          std::move(data->backbuffer_alloc)
      );
      auto t1 = clock::now();
      currentFrameStatistics().drawable_blocking_interval += (t1 - t0);
      if (ticket.slot >= 0 || (ticket.slot == Presenter::kZeroCopyExternalSlot && ticket.external_alloc)) {
        ticket.presenter = data->presenter;
        pending_mailbox_tickets_.push_back(std::move(ticket));
      } else if (drawable.handle) {
        if (data->after > 0)
          cmdbuf.presentDrawableAfterMinimumDuration(drawable, data->after);
        else
          cmdbuf.presentDrawable(drawable);
      }
      data->~PresentData();
      break;
    }
    case EncoderType::Clear: {
      auto data = static_cast<ClearEncoderData *>(current);
      active_chunk_fences.merge(data->fence_update);
      pending_ts_wait.merge(data->fence_update);
      {
        auto *rp_storage = static_cast<WMTRenderPassInfo *>(
            allocate_cpu_heap(sizeof(WMTRenderPassInfo), alignof(WMTRenderPassInfo))
        );
        WMTRenderPassInfo &info = *rp_storage;
        WMT::InitializeRenderPassInfo(info);
        if (data->clear_dsv) {
          if (data->clear_dsv & 1) {
            info.depth.clear_depth = data->depth_stencil.first;
            info.depth.texture = data->attachment.texture();
            info.depth.load_action = WMTLoadActionClear;
            info.depth.store_action = WMTStoreActionStore;
          }
          if (data->clear_dsv & 2) {
            info.stencil.clear_stencil = data->depth_stencil.second;
            info.stencil.texture = data->attachment.texture();
            info.stencil.load_action = WMTLoadActionClear;
            info.stencil.store_action = WMTStoreActionStore;
          }
          info.render_target_width = data->width;
          info.render_target_height = data->height;
        } else {
          info.colors[0].clear_color = data->color;
          info.colors[0].texture = data->attachment.texture();
          info.colors[0].load_action = WMTLoadActionClear;
          info.colors[0].store_action = WMTStoreActionStore;
        }
        info.render_target_array_length = data->array_length;
        if (batch_encode_enabled_) {
          f_w_frag.clear(); f_u_frag.clear();
          if (wait_ts_fence && timestamp_fence_)
            f_w_frag.push_back(timestamp_fence_.handle);
          data->fence_wait.forEach([&](auto id) { f_w_frag.push_back(fence_pool_[id].handle); });
          data->fence_update.forEach([&](auto id) { f_u_frag.push_back(fence_pool_[id].handle); });
          WMTBatchPassDesc p{};
          p.type = WMTBatchPassRender;
          p.render_pass_info.set(rp_storage);
          p.label.set(const_cast<char *>("ClearPass"));
          alloc_fences(f_w_frag, p.wait_fences_frag, p.wait_fences_frag_count);
          alloc_fences(f_u_frag, p.update_fences_frag, p.update_fences_frag_count);
          batch.push_back(p);
          deferred_destroy.push_back(data);
          break;
        }
        enter_legacy();
        auto encoder = cmdbuf.renderCommandEncoder(info);
        encoder.setLabel(WMT::String::string("ClearPass", WMTUTF8StringEncoding));
        if (wait_ts_fence && timestamp_fence_)
          encoder.waitForFence(timestamp_fence_, WMTRenderStageFragment);
        data->fence_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id], WMTRenderStageFragment); });
        data->fence_update.forEach([&](auto id) { encoder.updateFence(fence_pool_[id], WMTRenderStageFragment); });
        encoder.endEncoding();
      }
      data->~ClearEncoderData();
      break;
    }
    case EncoderType::Resolve: {
      auto data = static_cast<ResolveEncoderData *>(current);
      active_chunk_fences.merge(data->fence_update);
      pending_ts_wait.merge(data->fence_update);
      {
        auto *rp_storage = static_cast<WMTRenderPassInfo *>(
            allocate_cpu_heap(sizeof(WMTRenderPassInfo), alignof(WMTRenderPassInfo))
        );
        WMTRenderPassInfo &info = *rp_storage;
        WMT::InitializeRenderPassInfo(info);
        info.colors[0].texture = data->src.texture();
        info.colors[0].load_action = WMTLoadActionLoad;
        info.colors[0].store_action = WMTStoreActionStoreAndMultisampleResolve;
        info.colors[0].resolve_texture = data->dst.texture();

        if (batch_encode_enabled_) {
          f_w_frag.clear(); f_u_frag.clear();
          if (wait_ts_fence && timestamp_fence_)
            f_w_frag.push_back(timestamp_fence_.handle);
          data->fence_wait.forEach([&](auto id) { f_w_frag.push_back(fence_pool_[id].handle); });
          data->fence_update.forEach([&](auto id) { f_u_frag.push_back(fence_pool_[id].handle); });
          WMTBatchPassDesc p{};
          p.type = WMTBatchPassRender;
          p.render_pass_info.set(rp_storage);
          p.label.set(const_cast<char *>("ResolvePass"));
          alloc_fences(f_w_frag, p.wait_fences_frag, p.wait_fences_frag_count);
          alloc_fences(f_u_frag, p.update_fences_frag, p.update_fences_frag_count);
          batch.push_back(p);
          deferred_destroy.push_back(data);
          break;
        }
        enter_legacy();
        auto encoder = cmdbuf.renderCommandEncoder(info);
        encoder.setLabel(WMT::String::string("ResolvePass", WMTUTF8StringEncoding));
        if (wait_ts_fence && timestamp_fence_)
          encoder.waitForFence(timestamp_fence_, WMTRenderStageFragment);
        data->fence_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id], WMTRenderStageFragment); });
        data->fence_update.forEach([&](auto id) { encoder.updateFence(fence_pool_[id], WMTRenderStageFragment); });
        encoder.endEncoding();
      }
      data->~ResolveEncoderData();
      break;
    }
    case EncoderType::SpatialUpscale: {
      auto data = static_cast<SpatialUpscaleData *>(current);
      if (m4_backend_ != NULL_OBJECT_HANDLE && !chunk_uses_legacy && batch_encode_enabled_) {
        obj_handle_t m4_scaler = data->scaler->m4Scaler(m4_backend_);
        if (m4_scaler != NULL_OBJECT_HANDLE) {
          WMT::Texture direct_mailbox_tex{NULL_OBJECT_HANDLE};
          Presenter::MailboxTicket direct_ticket;
          bool used_direct_mailbox = false;
          if (data->presenter && data->allow_mailbox) {
            used_direct_mailbox =
                data->presenter->tryAcquireMailboxForUpscale(data->upscaled, direct_mailbox_tex, direct_ticket);
            if (used_direct_mailbox)
              data->presenter->ensureMailboxSlotResident(direct_ticket.slot, residency_mgr_.load(std::memory_order_acquire));
          }
          WMT::Texture dst_tex = used_direct_mailbox ? direct_mailbox_tex : data->upscaled;
          auto *sc = static_cast<wmt4_spatial_scale_cmd *>(
              allocate_cpu_heap(sizeof(wmt4_spatial_scale_cmd), alignof(wmt4_spatial_scale_cmd)));
          sc->scaler = m4_scaler;
          sc->color = data->backbuffer.handle;
          sc->output = dst_tex.handle;
          sc->fence = data->scaler->fence().handle;
          f_w_pre.clear(); f_u_pre.clear();
          if (wait_ts_fence && timestamp_fence_)
            f_w_pre.push_back(timestamp_fence_.handle);
          data->fence_wait.forEach([&](auto id) { f_w_pre.push_back(fence_pool_[id].handle); });
          data->fence_update.forEach([&](auto id) { f_u_pre.push_back(fence_pool_[id].handle); });
          active_chunk_fences.merge(data->fence_update);
          pending_ts_wait.merge(data->fence_update);
          WMTBatchPassDesc bp{};
          bp.type = WMTBatchPassSpatialScale;
          bp.cmd_head.set(sc);
          alloc_fences(f_w_pre, bp.wait_fences_pre, bp.wait_fences_pre_count);
          alloc_fences(f_u_pre, bp.update_fences_pre, bp.update_fences_pre_count);
          batch.push_back(bp);

          if (used_direct_mailbox) {
            direct_ticket.presenter = data->presenter;
            pending_mailbox_tickets_.push_back(std::move(direct_ticket));
            data->~SpatialUpscaleData();
            break;
          }
          if (!data->presenter) {
            data->~SpatialUpscaleData();
            break;
          }
          if (data->allow_mailbox) {
            WMT::Texture mb_tex{NULL_OBJECT_HANDLE};
            Presenter::MailboxTicket ticket;
            if (data->presenter->tryAcquireMailboxFastCopy(data->upscaled, true, mb_tex, ticket)) {
              data->presenter->ensureMailboxSlotResident(ticket.slot, residency_mgr_.load(std::memory_order_acquire));
              auto *copy_cmd = static_cast<wmtcmd_blit_copy_texture *>(
                  allocate_cpu_heap(sizeof(wmtcmd_blit_copy_texture), 16));
              *copy_cmd = {};
              copy_cmd->type = WMTBlitCommandCopyTexture;
              copy_cmd->next.set(nullptr);
              copy_cmd->src = data->upscaled.handle;
              copy_cmd->dst = mb_tex.handle;
              f_w_pre.clear(); f_u_pre.clear();
              data->fence_update.forEach([&](auto id) { f_w_pre.push_back(fence_pool_[id].handle); });
              WMTBatchPassDesc cp{};
              cp.type = WMTBatchPassBlit;
              cp.cmd_head.set(copy_cmd);
              alloc_fences(f_w_pre, cp.wait_fences_pre, cp.wait_fences_pre_count);
              batch.push_back(cp);
              ticket.presenter = data->presenter;
              pending_mailbox_tickets_.push_back(std::move(ticket));
              data->~SpatialUpscaleData();
              break;
            }
          }
          FenceSet empty_update;
          if (encode_m4_direct_present(
                  data->upscaled, data->metadata, data->after,
                  data->fence_update, empty_update, data->presenter, data->allow_mailbox)) {
            data->~SpatialUpscaleData();
            break;
          }
        }
      }
      enter_legacy();

      WMT::Texture direct_mailbox_tex{NULL_OBJECT_HANDLE};
      Presenter::MailboxTicket direct_ticket;
      bool used_direct_mailbox = false;
      if (data->presenter && data->allow_mailbox) {
        used_direct_mailbox =
            data->presenter->tryAcquireMailboxForUpscale(data->upscaled, direct_mailbox_tex, direct_ticket);
      }

      auto begin_scaler = cmdbuf.blitCommandEncoder();
      begin_scaler.setLabel(WMT::String::string("BeginScaler", WMTUTF8StringEncoding));
      if (wait_ts_fence && timestamp_fence_)
        begin_scaler.waitForFence(timestamp_fence_);
      data->fence_wait.forEach([&](auto id) { begin_scaler.waitForFence(fence_pool_[id]); });
      begin_scaler.updateFence(data->scaler->fence());
      begin_scaler.endEncoding();

      cmdbuf.encodeSpatialScale(
          data->scaler->scaler(), data->backbuffer,
          used_direct_mailbox ? direct_mailbox_tex : data->upscaled,
          data->scaler->fence()
      );

      auto end_scaler = cmdbuf.blitCommandEncoder();
      end_scaler.waitForFence(data->scaler->fence());
      end_scaler.setLabel(WMT::String::string("EndScaler", WMTUTF8StringEncoding));
      data->fence_update.forEach([&](auto id) { end_scaler.updateFence(fence_pool_[id]); });
      active_chunk_fences.merge(data->fence_update);
      pending_ts_wait.merge(data->fence_update);
      end_scaler.endEncoding();

      if (used_direct_mailbox) {
        direct_ticket.presenter = data->presenter;
        pending_mailbox_tickets_.push_back(std::move(direct_ticket));
      } else if (data->presenter) {
        auto t0 = clock::now();
        Presenter::MailboxTicket ticket;
        auto drawable = data->presenter->encodeCommands(
            cmdbuf, data->upscaled, data->metadata,
            [&](WMT::RenderCommandEncoder encoder) {
              data->fence_update.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id], WMTRenderStageFragment); });
            },
            [](WMT::RenderCommandEncoder) {},
            data->allow_mailbox, &ticket,
            [&](WMT::BlitCommandEncoder encoder) {
              data->fence_update.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id]); });
            },
            [](WMT::BlitCommandEncoder) {}
        );
        auto t1 = clock::now();
        currentFrameStatistics().drawable_blocking_interval += (t1 - t0);
        if (ticket.slot >= 0) {
          ticket.presenter = data->presenter;
          pending_mailbox_tickets_.push_back(std::move(ticket));
        } else if (drawable.handle) {
          if (data->after > 0)
            cmdbuf.presentDrawableAfterMinimumDuration(drawable, data->after);
          else
            cmdbuf.presentDrawable(drawable);
        }
      }

      data->~SpatialUpscaleData();
      break;
    }
    case EncoderType::SignalEvent: {
      auto data = static_cast<SignalEventData *>(current);
      if (wait_ts_fence) {
        if (m4_backend_ != NULL_OBJECT_HANDLE && !chunk_uses_legacy) {
          flush_batch();
        } else {
          enter_legacy();
          barrierOnQueue(cmdbuf);
        }
        pending_ts_wait = {};
        wait_ts_fence = false;
        active_chunk_fences = {};
        chunk_barrier_triggered = true;
        chunk_min_enc_id = ~0ull;
        chunk_max_enc_id = 0;
      } else if (batch_encode_enabled_) {
        WMTBatchPassDesc p{};
        p.type = WMTBatchPassSignalEvent;
        p.event = data->event.handle;
        p.event_value = data->value;
        batch.push_back(p);
        deferred_destroy.push_back(data);
        break;
      }
      enter_legacy();
      cmdbuf.encodeSignalEvent(data->event, data->value);
      data->~SignalEventData();
      break;
    }
    case EncoderType::WaitForEvent: {
      auto data = static_cast<WaitForEventData *>(current);
      if (wait_ts_fence) {
        if (m4_backend_ != NULL_OBJECT_HANDLE && !chunk_uses_legacy) {
          flush_batch();
        } else {
          enter_legacy();
          barrierOnQueue(cmdbuf);
        }
        pending_ts_wait = {};
        wait_ts_fence = false;
        active_chunk_fences = {};
        chunk_barrier_triggered = true;
        chunk_min_enc_id = ~0ull;
        chunk_max_enc_id = 0;
      } else if (batch_encode_enabled_) {
        WMTBatchPassDesc p{};
        p.type = WMTBatchPassWaitEvent;
        p.event = data->event.handle;
        p.event_value = data->value;
        batch.push_back(p);
        deferred_destroy.push_back(data);
        break;
      }
      enter_legacy();
      cmdbuf.encodeWaitForEvent(data->event, data->value);
      data->~WaitForEventData();
      break;
    }
    case EncoderType::TemporalUpscale: {
      enter_legacy();
      auto data = static_cast<TemporalUpscaleData *>(current);

      auto begin_scaler = cmdbuf.blitCommandEncoder();
      begin_scaler.setLabel(WMT::String::string("BeginScaler", WMTUTF8StringEncoding));
      if (wait_ts_fence && timestamp_fence_)
        begin_scaler.waitForFence(timestamp_fence_);
      data->fence_wait.forEach([&](auto id) { begin_scaler.waitForFence(fence_pool_[id]); });
      begin_scaler.updateFence(data->scaler->fence());
      begin_scaler.endEncoding();

      cmdbuf.encodeTemporalScale(
          data->scaler->scaler(), data->input, data->output, data->depth, data->motion_vector, data->exposure,
          data->scaler->fence(), data->props
      );

      auto end_scaler = cmdbuf.blitCommandEncoder();
      end_scaler.waitForFence(data->scaler->fence());
      end_scaler.setLabel(WMT::String::string("EndScaler", WMTUTF8StringEncoding));
      data->fence_update.forEach([&](auto id) { end_scaler.updateFence(fence_pool_[id]); });
      active_chunk_fences.merge(data->fence_update);
      pending_ts_wait.merge(data->fence_update);
      end_scaler.endEncoding();
      data->~TemporalUpscaleData();
      break;
    }
    case EncoderType::SampleTimestamp: {
      auto data = static_cast<SampleTimestampData *>(current);
      if (auto readback = readbacks.timestamp.get(); readback && readback->m4Heap() != NULL_OBJECT_HANDLE &&
                                                     m4_backend_ != NULL_OBJECT_HANDLE && !chunk_uses_legacy) {
        WMTBatchPassDesc bp{};
        bp.type = WMTBatchPassTimestamp;
        bp.event = readback->m4Heap();
        bp.event_value = data->readback_index;
        batch.push_back(bp);
      } else if (auto readback = readbacks.timestamp.get(); readback && readback->sampleBuffer()) {
        enter_legacy();

        WMTSampleBufferAttachmentInfo sample_buffer_info{};
        sample_buffer_info.sample_buffer = readback->sampleBuffer();
        sample_buffer_info.start_of_encoder_sample_index = data->readback_index;
        sample_buffer_info.end_of_encoder_sample_index = ~0ull; /* MTLCounterDontSample */
        auto encoder = cmdbuf.blitCommandEncoderWithSampleBuffers(&sample_buffer_info, 1);
        encoder.setLabel(WMT::String::string("SampleTimestamp", WMTUTF8StringEncoding));
        if (wait_ts_fence && timestamp_fence_)
          encoder.waitForFence(timestamp_fence_);
        pending_ts_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id]); });
        {
          /* sampleBufferAttachments requires at least one blit command; write a dedicated private dummy buffer. */
          struct wmtcmd_blit_fillbuffer fill;
          fill.next.set(nullptr);
          fill.type = WMTBlitCommandFillBuffer;
          fill.buffer = timestamp_dummy_buf_;
          fill.offset = 0;
          fill.length = 4;
          fill.value = 0;
          MTLBlitCommandEncoder_encodeCommands(encoder, (const struct wmtcmd_base *)&fill);
        }
        if (timestamp_fence_) {
          encoder.updateFence(timestamp_fence_);
          wait_ts_fence = true;
        }
        pending_ts_wait = {};
        encoder.endEncoding();
      } else {
        // Use timestamp from command buffer's `gpuEndTime`
      }
      data->~SampleTimestampData();
      break;
    }
    default:
      break;
    }
    encoder_index--;
  }
  if (m4_backend_ != NULL_OBJECT_HANDLE && !chunk_uses_legacy && !cmdbuf.handle) {
    flush_batch_ex(true);
    last_flush_pure_m4_ = m4_finalized;
    encoder_head.next = nullptr;
    encoder_last = &encoder_head;
    encoder_count_ = 0;
  } else {
    flush_batch();
    encoder_head.next = nullptr;
    encoder_last = &encoder_head;
    encoder_count_ = 0;

    ensure_legacy_cmdbuf();
    if (m4_backend_ != NULL_OBJECT_HANDLE) {
      if (pending_init_event_val_ != 0 && pending_init_event_ != NULL_OBJECT_HANDLE) {
        cmdbuf.encodeWaitForEvent(queue_.initializer.event(), pending_init_event_val_);
        pending_init_event_val_ = 0;
      }
      if (chunk_used_m4 && !chunk_uses_legacy && m4_handoff_event_) {
        cmdbuf.encodeWaitForEvent(m4_handoff_event_, m4_last_gpu_seq_);
      } else if (chunk_uses_legacy && m4_handoff_event_) {
        cmdbuf.encodeSignalEvent(m4_handoff_event_, ++m4_last_gpu_seq_);
        m4_pending_legacy_seq_ = m4_last_gpu_seq_;
      }
    }
    cmdbuf.encodeSignalEvent(queue_.event, event_seq_id);
  }
  if (m4_backend_ != NULL_OBJECT_HANDLE && m4_trace_enabled_ &&
      (batch_encode_calls_ == 1 || (batch_encode_calls_ % 120) == 0)) {
    struct WMT4BackendInfo info{};
    WMT4Backend_getInfo(m4_backend_, &info);
    auto &st = currentFrameStatistics();
    double prep_ms = st.encode_prepare_interval.count() / 1000000.0;
    double flush_ms = st.encode_flush_interval.count() / 1000000.0;
    double blk_ms = st.drawable_blocking_interval.count() / 1000000.0;
    fprintf(stderr,
            "[dxmt-m4] submits=%llu passes=%llu splits=%llu stateSkip=%llu fallbackRS=%llu maxAllocKB=%llu prepMs=%.2f flushMs=%.2f blkMs=%.2f\n",
            (unsigned long long)info.submit_count,
            (unsigned long long)info.pass_count,
            (unsigned long long)info.split_count,
            (unsigned long long)info.state_skip_count,
            (unsigned long long)info.fallback_residency_adds,
            (unsigned long long)(info.max_allocator_bytes / 1024),
            prep_ms, flush_ms, blk_ms);
    fflush(stderr);
  }
  if (trace_enabled_ && (batch_encode_calls_ == 1 || (batch_encode_calls_ % 120) == 0) && batch_encode_calls_ > 0) {
    fprintf(stderr, "[dxmt-batch] calls=%llu passes=%llu splits=%llu\n",
            (unsigned long long)batch_encode_calls_,
            (unsigned long long)batch_encode_passes_,
            (unsigned long long)split_barrier_count_);
    fflush(stderr);
  }

  for (size_t i = cpu_buffer_chunks_.size() - 1; i > current_buffer_chunk_; i--) {
    if (++cpu_buffer_chunks_[i].underused_times > kEncodingContextCPUHeapLifetime) {
      cpu_buffer_chunks_.pop_back();
    }
  }

  return readbacks;
}

DXMT_ENCODER_LIST_OP
ArgumentEncodingContext::checkEncoderRelation(EncoderData *former, EncoderData *latter) {

  if (former->type == EncoderType::Null)
    return DXMT_ENCODER_LIST_OP_SWAP;
  if (latter->type == EncoderType::Null)
    return DXMT_ENCODER_LIST_OP_SWAP;
  if (former->type == EncoderType::SignalEvent)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
  if (latter->type == EncoderType::SignalEvent)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
  if (former->type == EncoderType::WaitForEvent)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
  if (latter->type == EncoderType::WaitForEvent)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
  if (former->type == EncoderType::SampleTimestamp)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
  if (latter->type == EncoderType::SampleTimestamp)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;

  while (former->type != latter->type) {
    if (former->type == EncoderType::Clear && latter->type == EncoderType::Render) {
      auto render = reinterpret_cast<RenderEncoderData *>(latter);
      auto clear = reinterpret_cast<ClearEncoderData *>(former);

      if (render->render_target_array_length != clear->array_length)
        break;

      if (clear->clear_dsv) {
        if (auto depth_attachment = isClearDepthSignatureMatched(clear, render)) {
          if (depth_attachment->load_action == WMTLoadActionLoad) {
            depth_attachment->clear_depth = clear->depth_stencil.first;
            depth_attachment->load_action = WMTLoadActionClear;
          }
          clear->clear_dsv &= ~1;
        }
        if (auto stencil_attachment = isClearStencilSignatureMatched(clear, render)) {
          if (stencil_attachment->load_action == WMTLoadActionLoad) {
            stencil_attachment->clear_stencil = clear->depth_stencil.second;
            stencil_attachment->load_action = WMTLoadActionClear;
          }
          clear->clear_dsv &= ~2;
        }
        if (clear->clear_dsv == 0) {
          render->fence_update.merge(clear->fence_update);
          render->fence_wait.merge(clear->fence_wait);
          render->fence_wait.subtract(clear->fence_update);
          currentFrameStatistics().clear_pass_optimized++;
          clear->~ClearEncoderData();
          clear->next = nullptr;
          clear->type = EncoderType::Null;
          return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
        }
      } else {
        if (auto attachment = isClearColorSignatureMatched(clear, render)) {
          if (attachment->load_action == WMTLoadActionLoad) {
            attachment->load_action = WMTLoadActionClear;
            attachment->clear_color = clear->color;
          }
          render->fence_update.merge(clear->fence_update);
          render->fence_wait.merge(clear->fence_wait);
          render->fence_wait.subtract(clear->fence_update);
          currentFrameStatistics().clear_pass_optimized++;
          clear->~ClearEncoderData();
          clear->next = nullptr;
          clear->type = EncoderType::Null;
          return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
        }
      }
      break;
    }
    if (latter->type == EncoderType::Clear && former->type == EncoderType::Render) {
      auto render = reinterpret_cast<RenderEncoderData *>(former);
      auto clear = reinterpret_cast<ClearEncoderData *>(latter);

      // DontCare can only be used when the subsequent clear covers all rendered slices.
      if (clear->array_length >= render->render_target_array_length) {
        if (clear->clear_dsv & 1 && render->depth.attachment == clear->attachment)
          render->depth.store_action = WMTStoreActionDontCare;
        if (clear->clear_dsv & 2 && render->stencil.attachment == clear->attachment)
          render->stencil.store_action = WMTStoreActionDontCare;
      }
    }
    if (former->type == EncoderType::Render && latter->type == EncoderType::Resolve) {
      auto render = reinterpret_cast<RenderEncoderData *>(former);
      auto resolve = reinterpret_cast<ResolveEncoderData *>(latter);
      auto result = isResolveSignatureMatched(render, resolve);
      if (result.src) {
        result.src->store_action = WMTStoreActionStoreAndMultisampleResolve;
        result.src->resolve_attachment = result.dst;
        render->fence_update.merge(resolve->fence_update);
        render->fence_wait.merge(resolve->fence_wait);
        render->fence_wait.subtract(render->fence_update);
        render->fence_wait.subtract(render->fence_update_vertex);

        currentFrameStatistics().resolve_pass_optimized++;
        resolve->~ResolveEncoderData();
        resolve->next = nullptr;
        resolve->type = EncoderType::Null;
        return DXMT_ENCODER_LIST_OP_SWAP; // carry on (RENDER -> RESOLVE -> RESOLVE -> ...)
      }
    }
    return hasDataDependency(latter, former) ? DXMT_ENCODER_LIST_OP_SYNCHRONIZE : DXMT_ENCODER_LIST_OP_SWAP;
  }

  if (former->type == EncoderType::Render) {
    auto r1 = reinterpret_cast<RenderEncoderData *>(latter);
    auto r0 = reinterpret_cast<RenderEncoderData *>(former);

    if (isEncoderSignatureMatched(r0, r1) &&
        // can't merge if latter's vertex wait for former's fragment
        !r1->fence_wait_vertex.intersectedWith(r0->fence_update)) {
      for (unsigned i = 0; i < r0->render_target_count; i++) {
        auto &a0 = r0->colors[i];
        auto &a1 = r1->colors[i];
        a1.load_action = a0.load_action;
        a1.clear_color = a0.clear_color;
      }

      r1->depth.load_action = r0->depth.load_action;
      r1->depth.clear_depth = r0->depth.clear_depth;
      r1->stencil.load_action = r0->stencil.load_action;
      r1->stencil.clear_stencil = r0->stencil.clear_stencil;

      if ((void *)r0->cmd_tail != &r0->cmd_head) {
        r0->cmd_tail->next.set(r1->cmd_head.next.get());
        r1->cmd_head.next.set(r0->cmd_head.next.get());
        r0->cmd_head.next.set(nullptr);
        r0->cmd_tail = (wmtcmd_base *)&r0->cmd_head;
      }
      r1->use_tessellation = r0->use_tessellation || r1->use_tessellation;
      r1->use_geometry = r0->use_geometry || r1->use_geometry;
      r1->use_emulated_so = r0->use_emulated_so || r1->use_emulated_so;
      std::move(
        r1->gs_arg_marshal_tasks.begin(),
        r1->gs_arg_marshal_tasks.end(),
        std::back_inserter(r0->gs_arg_marshal_tasks)
      );
      std::move(
        r1->ts_arg_marshal_tasks.begin(),
        r1->ts_arg_marshal_tasks.end(),
        std::back_inserter(r0->ts_arg_marshal_tasks)
      );
      r1->gs_arg_marshal_tasks = std::move(r0->gs_arg_marshal_tasks);
      r1->ts_arg_marshal_tasks = std::move(r0->ts_arg_marshal_tasks);
      r1->use_visibility_result = r0->use_visibility_result || r1->use_visibility_result;

      r1->fence_update.merge(r0->fence_update);
      r1->fence_wait.merge(r0->fence_wait);
      r1->fence_wait.subtract(r0->fence_update);
      r1->fence_update_vertex.merge(r0->fence_update_vertex);
      r1->fence_wait_vertex.merge(r0->fence_wait_vertex);
      r1->fence_wait_vertex.subtract(r0->fence_update_vertex);

      // just in case
      r1->fence_wait.subtract(r0->fence_update_vertex);
      /* 
      r1->fence_wait_vertex.subtract(r0->fence_update);
      does not make sense
      */

      currentFrameStatistics().render_pass_optimized++;
      r0->~RenderEncoderData();
      r0->next = nullptr;
      r0->type = EncoderType::Null;

      return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
    }
  }

  return hasDataDependency(latter, former) ? DXMT_ENCODER_LIST_OP_SYNCHRONIZE : DXMT_ENCODER_LIST_OP_SWAP;
}

bool
ArgumentEncodingContext::hasDataDependency(EncoderData *latter, EncoderData *former) {
  if (former->type == EncoderType::Render) {
    auto r0 = reinterpret_cast<RenderEncoderData *>(former);
    FenceSet fence_wait_r0 = r0->fence_wait.unionOf(r0->fence_wait_vertex);
    FenceSet fence_update_r0 = r0->fence_update_vertex.unionOf(r0->fence_update);
    if (latter->type == EncoderType::Render) {
      auto r1 = reinterpret_cast<RenderEncoderData *>(latter);
      FenceSet fence_wait_r1 = r1->fence_wait.unionOf(r1->fence_wait_vertex);
      FenceSet fence_update_r1 = r1->fence_update_vertex.unionOf(r1->fence_update);
      return fence_update_r0.intersectedWith(fence_wait_r1) || fence_update_r1.intersectedWith(fence_wait_r0);
    }
    return fence_update_r0.intersectedWith(latter->fence_wait) || latter->fence_update.intersectedWith(fence_wait_r0);
  }
  if (latter->type == EncoderType::Render) {
    auto r1 = reinterpret_cast<RenderEncoderData *>(latter);
    FenceSet fence_wait = r1->fence_wait.unionOf(r1->fence_wait_vertex);
    FenceSet fence_update = r1->fence_update_vertex.unionOf(r1->fence_update);
    return former->fence_update.intersectedWith(fence_wait) || fence_update.intersectedWith(former->fence_wait);
  }
  return former->fence_update.intersectedWith(latter->fence_wait) ||
         latter->fence_update.intersectedWith(former->fence_wait);
}

bool
ArgumentEncodingContext::isEncoderSignatureMatched(RenderEncoderData *r0, RenderEncoderData *r1) {
  // FIXME: it can be different?
  if (r0->render_target_count != r1->render_target_count)
    return false;
  if (r0->dsv_planar_flags != r1->dsv_planar_flags)
    return false;
  if (r0->dsv_readonly_flags != r1->dsv_readonly_flags)
    return false;
  if (r0->render_target_array_length != r1->render_target_array_length)
    return false;
  if (r0->default_raster_sample_count != r1->default_raster_sample_count)
    return false;
  /**
  In case two encoder has different argument buffer
  It can be further optimized by inserting extra setBuffer() calls
  but let's just simplify it, as it's a rather rare case.
  */
  if (r0->allocated_argbuf != r1->allocated_argbuf)
    return false;
  if (r0->dsv_planar_flags & 1) {
    if (r0->depth.attachment != r1->depth.attachment)
      return false;
    if (r0->depth.level != r1->depth.level || r0->depth.slice != r1->depth.slice ||
        r0->depth.depth_plane != r1->depth.depth_plane)
      return false;
    if (r0->dsv_readonly_flags & 1) {
      if (r1->depth.load_action == WMTLoadActionClear)
        return false;
    } else {
      if (r0->depth.store_action != WMTStoreActionStore)
        return false;
      if (r1->depth.load_action != WMTLoadActionLoad)
        return false;
    }
  }
  if (r0->dsv_planar_flags & 2) {
    if (r0->stencil.attachment != r1->stencil.attachment)
      return false;
    if (r0->stencil.level != r1->stencil.level || r0->stencil.slice != r1->stencil.slice ||
        r0->stencil.depth_plane != r1->stencil.depth_plane)
      return false;
    if (r0->dsv_readonly_flags & 2) {
      if (r1->stencil.load_action == WMTLoadActionClear)
        return false;
    } else {
      if (r0->stencil.store_action != WMTStoreActionStore)
        return false;
      if (r1->stencil.load_action != WMTLoadActionLoad)
        return false;
    }
  }
  for (unsigned i = 0; i < r0->render_target_count; i++) {
    auto &a0 = r0->colors[i];
    auto &a1 = r1->colors[i];
    if (a0.attachment != a1.attachment)
      return false;
    if (a0.level != a1.level || a0.slice != a1.slice || a0.depth_plane != a1.depth_plane)
      return false;
    if (!a0.attachment)
      continue;
    if (a0.store_action != WMTStoreActionStore)
      return false;
    if (a1.load_action != WMTLoadActionLoad)
      return false;
  }
  return true;
}

RenderEncoderColorAttachmentData *
ArgumentEncodingContext::isClearColorSignatureMatched(ClearEncoderData *clear, RenderEncoderData *render) {
  for (unsigned i = 0; i < render->render_target_count; i++) {
    auto &attachment = render->colors[i];
    if (attachment.attachment == clear->attachment) {
      if (attachment.depth_plane != 0 &&
          clear->attachment->allocation->descriptor->textureType() == WMTTextureType3D)
        continue;
      return &attachment;
    }
  }
  return nullptr;
}

RenderEncoderDepthAttachmentData *
ArgumentEncodingContext::isClearDepthSignatureMatched(ClearEncoderData *clear, RenderEncoderData *render) {
  if ((clear->clear_dsv & 1) == 0)
    return nullptr;
  if (render->depth.attachment != clear->attachment)
    return nullptr;
  return &render->depth;
}

RenderEncoderStencilAttachmentData *
ArgumentEncodingContext::isClearStencilSignatureMatched(ClearEncoderData *clear, RenderEncoderData *render) {
  if ((clear->clear_dsv & 2) == 0)
    return nullptr;
  if (render->stencil.attachment != clear->attachment)
    return nullptr;
  return &render->stencil;
}

ArgumentEncodingContext::ResolveSignatureMatchResult
ArgumentEncodingContext::isResolveSignatureMatched(RenderEncoderData *render, ResolveEncoderData *resolve) {
  ResolveSignatureMatchResult ret{};
  for (unsigned i = 0; i < render->render_target_count; i++) {
    auto &color = render->colors[i];
    if (!color.attachment)
      continue;
    if (color.store_action != WMTStoreActionStore)
      continue;
    if (color.resolve_attachment)
      continue;
    if (color.attachment->allocation != resolve->src->allocation)
      continue;
    if (color.attachment->key == resolve->src->key) {
      ret.src = &color;
      ret.dst = resolve->dst;
      break;
    };
    auto &descriptor_src = resolve->src->allocation->descriptor;
    auto &descriptor_dst = resolve->dst->allocation->descriptor;
    auto color_format = descriptor_src->pixelFormat(color.attachment->key);
    auto view_src_in_color_format = descriptor_src->checkViewUseFormat(resolve->src->key, color_format);
    if (color.attachment->key == view_src_in_color_format) {
      auto view_dst_in_color_format = descriptor_dst->checkViewUseFormat(resolve->dst->key, color_format);
      ret.src = &color;
      ret.dst = descriptor_dst->view(view_dst_in_color_format, resolve->dst->allocation);
      break;
    }
  }
  return ret;
}

template <>
WMT::Reference<WMT::ComputePipelineState>
SimpleCommandContext<ArgumentEncodingContext>::getComputePipeline(std::string name) {
  auto lib = ctx.lib.getLibrary();
  auto func = lib.newFunction(name.c_str());
  if (!func)
    return {};
  WMT::Reference<WMT::Error> err;
  auto pso = ctx.device_.newComputePipelineState(func, err);
  if (err) {
    ERR("Failed to create compute PSO: ", err.description().getUTF8String());
  }
  return pso;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::startComputePass() {
  ctx.startComputePass(0);
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::endPass() {
  ctx.endPass();
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setComputePSO(WMT::ComputePipelineState pso, WMTSize tgsize) {
  auto &setpso = ctx.encodeComputeCommand<wmtcmd_compute_setpso>();
  setpso.type = WMTComputeCommandSetPSO;
  setpso.pso = pso;
  setpso.threadgroup_size = tgsize;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::dispatch(WMTSize size) {
  auto &dispatch = ctx.encodeComputeCommand<wmtcmd_compute_dispatch>();
  dispatch.type = WMTComputeCommandDispatchThreads;
  dispatch.size = size;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setComputeTexture(
    uint32_t index, const Rc<Texture> &texture, uint64_t viewId, int flags
) {
  auto &dst_ = ctx.access(texture, viewId, flags);
  auto &settex = ctx.encodeComputeCommand<wmtcmd_compute_settexture>();
  settex.type = WMTComputeCommandSetTexture;
  settex.texture = dst_.texture;
  settex.index = index;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setComputeTexelBuffer(
    uint32_t index, const Rc<Buffer> &buffer, uint64_t viewId, int flags
) {
  auto [dst_, dst_sub_offset] = ctx.access(buffer, viewId, flags);
  auto &settexbuf = ctx.encodeComputeCommand<wmtcmd_compute_settexture>();
  settexbuf.type = WMTComputeCommandSetTexture;
  settexbuf.texture = dst_.texture;
  settexbuf.index = index;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setComputeBuffer(
    uint32_t index, const Rc<Buffer> &buffer, uint32_t offset, uint32_t length, int flags
) {
  auto [dst_, dst_sub_offset] = ctx.access(buffer, offset, length, flags);
  auto &setbuf = ctx.encodeComputeCommand<wmtcmd_compute_setbuffer>();
  setbuf.type = WMTComputeCommandSetBuffer;
  setbuf.buffer = dst_->buffer();
  setbuf.index = index;
  setbuf.offset = 0; // the `offset` and `length` parameter of this function are just for (potential) hazard tracking,
                     // which we don't need here
}

template <>
void *
SimpleCommandContext<ArgumentEncodingContext>::setComputeBytes(uint32_t index, uint32_t length) {
  auto &setmeta = ctx.encodeComputeCommand<wmtcmd_compute_setbytes>();
  setmeta.type = WMTComputeCommandSetBytes;
  void *temp = ctx.allocate_cpu_heap(length, 16);
  setmeta.bytes.set(temp);
  setmeta.length = length;
  setmeta.index = index;
  return temp;
}

template <>
WMT::Library
SimpleCommandContext<ArgumentEncodingContext>::getDefaultLibrary() {
  return ctx.lib.getLibrary();
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::startRenderPass() {
  auto render = ctx.startRenderPass(0, 0, 0, 0);
  render->render_target_width = 16384;
  render->render_target_height = 16384;
  render->render_target_array_length = 0;
  render->default_raster_sample_count = 1;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setColorAttachment(
    uint32_t index, const Rc<Texture> &texture, uint64_t viewId, uint32_t depth_plane
) {
  auto encoder = static_cast<RenderEncoderData *>(ctx.encoder_current);

  encoder->colors[index].attachment = ctx.access<PipelineStage::Pixel>(texture, viewId, ResourceAccess::Write);
  encoder->colors[index].depth_plane = depth_plane;
  encoder->colors[index].load_action = WMTLoadActionLoad;
  encoder->colors[index].store_action = WMTStoreActionStore;
  encoder->render_target_count = std::max<uint32_t>(encoder->render_target_count, index + 1);
  encoder->render_target_width = std::min<uint32_t>(encoder->render_target_width, texture->width(viewId));
  encoder->render_target_height = std::min<uint32_t>(encoder->render_target_height, texture->height(viewId));
  encoder->render_target_array_length = texture->textureType() == WMTTextureType3D
                                            ? (texture->depth(viewId) - depth_plane)
                                            : texture->arrayLength(viewId);
  encoder->default_raster_sample_count = texture->sampleCount();
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setDepthStencilAttachment(
    const Rc<Texture> &texture, uint64_t viewId, uint32_t dsv_flag
) {
  auto encoder = static_cast<RenderEncoderData *>(ctx.encoder_current);
  if (dsv_flag & 1) {
    encoder->depth.attachment = ctx.access<PipelineStage::Pixel>(texture, viewId, ResourceAccess::Write);
    encoder->depth.load_action = WMTLoadActionLoad;
    encoder->depth.store_action = WMTStoreActionStore;
  }
  if (dsv_flag & 2) {
    encoder->stencil.attachment = ctx.access<PipelineStage::Pixel>(texture, viewId, ResourceAccess::Write);
    encoder->stencil.load_action = WMTLoadActionLoad;
    encoder->stencil.store_action = WMTStoreActionStore;
  }
  encoder->dsv_planar_flags = dsv_flag;
  encoder->render_target_width = std::min<uint32_t>(encoder->render_target_width, texture->width(viewId));
  encoder->render_target_height = std::min<uint32_t>(encoder->render_target_height, texture->height(viewId));
  encoder->render_target_array_length = texture->arrayLength(viewId);
  encoder->default_raster_sample_count = texture->sampleCount();
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setRenderPSO(WMT::RenderPipelineState pso) {
  auto &cmd = ctx.encodeRenderCommand<wmtcmd_render_setpso>();
  cmd.type = WMTRenderCommandSetPSO;
  cmd.pso = pso;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setViewport(WMTViewport viewport) {
  auto &cmd = ctx.encodeRenderCommand<wmtcmd_render_setviewport>();
  cmd.type = WMTRenderCommandSetViewport;
  cmd.viewport = viewport;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setDepthStencilState(WMT::DepthStencilState dsso) {
  auto &cmd = ctx.encodeRenderCommand<wmtcmd_render_setdepthstencilstate>();
  cmd.type = WMTRenderCommandSetDepthStencilState;
  cmd.depth_stencil_state = dsso;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setScissorRect(WMTScissorRect rect) {
  auto &cmd = ctx.encodeRenderCommand<wmtcmd_render_setscissorrect>();
  cmd.type = WMTRenderCommandSetScissorRect;
  cmd.scissor_rect = rect;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setStencilReference(uint8_t stencil_ref) {
  auto &cmd = ctx.encodeRenderCommand<wmtcmd_render_setstencilref>();
  cmd.type = WMTRenderCommandSetStencilRef;
  cmd.stencil_ref = stencil_ref;
}

template <>
void *
SimpleCommandContext<ArgumentEncodingContext>::setFragmentBytes(uint32_t index, uint32_t length) {
  auto &setmeta = ctx.encodeRenderCommand<wmtcmd_render_setbytes>();
  setmeta.type = WMTRenderCommandSetFragmentBytes;
  void *temp = ctx.allocate_cpu_heap(length, 16);
  setmeta.bytes.set(temp);
  setmeta.length = length;
  setmeta.index = index;
  return temp;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::draw(
    WMTPrimitiveType primitive, uint32_t vertex_start, uint32_t vertex_count, int32_t base_instance,
    uint32_t instance_count
) {
  auto &draw = ctx.encodeRenderCommand<wmtcmd_render_draw>();
  draw.type = WMTRenderCommandDraw;
  draw.primitive_type = primitive;
  draw.vertex_start = vertex_start;
  draw.vertex_count = vertex_count;
  draw.base_instance = base_instance;
  draw.instance_count = instance_count;
}

} // namespace dxmt