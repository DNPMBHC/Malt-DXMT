#pragma once

#include "Metal.hpp"
#include <atomic>

namespace dxmt {

class SpatialScaler {
public:
  void incRef();
  void decRef();

  SpatialScaler(WMT::Device device, const WMTFXSpatialScalerInfo &info);
  ~SpatialScaler();

  WMT::FXSpatialScaler scaler() {
    return scaler_;
  }

  obj_handle_t m4Scaler(obj_handle_t m4_backend);

  WMT::Fence fence() {
    return fence_;
  }

private:
  WMTFXSpatialScalerInfo info_{};
  WMT::Reference<WMT::FXSpatialScaler> scaler_;
  obj_handle_t m4_scaler_ = NULL_OBJECT_HANDLE;
  bool m4_scaler_tried_ = false;
  WMT::Reference<WMT::Fence> fence_;
  std::atomic<uint32_t> refcount_{0};
};

class TemporalScaler {
public:
  void incRef();
  void decRef();

  TemporalScaler(WMT::Device device, const WMTFXTemporalScalerInfo &info);

  WMT::FXTemporalScaler scaler() {
    return scaler_;
  }

  WMT::Fence fence() {
    return fence_;
  }

private:
  WMT::Reference<WMT::FXTemporalScaler> scaler_;
  WMT::Reference<WMT::Fence> fence_;
  std::atomic<uint32_t> refcount_;
};

} // namespace dxmt