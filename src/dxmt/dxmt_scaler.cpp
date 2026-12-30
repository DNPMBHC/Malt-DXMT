#include "dxmt_scaler.hpp"

namespace dxmt {

void
SpatialScaler::incRef() {
  refcount_.fetch_add(1u, std::memory_order_acquire);
}

void
SpatialScaler::decRef() {
  if (refcount_.fetch_sub(1u, std::memory_order_release) == 1u)
    delete this;
}

SpatialScaler::SpatialScaler(WMT::Device device, const WMTFXSpatialScalerInfo &info) : info_(info) {
  scaler_ = device.newSpatialScaler(info);
  fence_ = device.newFence();
};

SpatialScaler::~SpatialScaler() {
  if (m4_scaler_ != NULL_OBJECT_HANDLE) {
    NSObject_release(m4_scaler_);
    m4_scaler_ = NULL_OBJECT_HANDLE;
  }
}

obj_handle_t
SpatialScaler::m4Scaler(obj_handle_t m4_backend) {
  if (!m4_scaler_tried_ && m4_backend != NULL_OBJECT_HANDLE) {
    m4_scaler_tried_ = true;
    m4_scaler_ = WMT4Backend_newSpatialScaler(m4_backend, &info_);
  }
  return m4_scaler_;
}

void
TemporalScaler::incRef() {
  refcount_.fetch_add(1u, std::memory_order_acquire);
}

void
TemporalScaler::decRef() {
  if (refcount_.fetch_sub(1u, std::memory_order_release) == 1u)
    delete this;
}

TemporalScaler::TemporalScaler(WMT::Device device, const WMTFXTemporalScalerInfo &info) {
  scaler_ = device.newTemporalScaler(info);
  fence_ = device.newFence();
}

} // namespace dxmt
