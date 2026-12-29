# ulie::ops: op names, SIMD levels, the device interface (layer 1: Device, DeviceCaps, Buffer,
# Stream, Event), the GPU architecture tables, the device registry and the ops registry with its
# fallback chain (T10, T19). Vendor-neutral (D31): no CUDA, HIP or BLAS headers here.
ulie_add_module(ops SOURCES
  op_kind.cpp
  simd_level.cpp
  impl_select.cpp
  device.cpp
  gpu_arch_caps.cpp
  device_registry.cpp
  ops_registry.cpp
  q4_pick.cpp
  DEPENDS ulie::core)
# Other modules include these headers as "ops/<name>.h".
target_include_directories(ulie_ops PUBLIC "${PROJECT_SOURCE_DIR}/src")
