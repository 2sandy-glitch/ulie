# ulie::ops: op names, SIMD levels and the fallback chain walk (T10). Vendor-neutral (D31): no
# CUDA, HIP or BLAS headers here. The full registry with DeviceCaps comes with T19.
ulie_add_module(ops SOURCES
  op_kind.cpp
  simd_level.cpp
  impl_select.cpp
  DEPENDS ulie::core)
# Other modules include these headers as "ops/<name>.h".
target_include_directories(ulie_ops PUBLIC "${PROJECT_SOURCE_DIR}/src")
