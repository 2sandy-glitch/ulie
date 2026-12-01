# libFuzzer targets, built only with -DULIE_BUILD_FUZZERS=ON and Clang (cmake/UlieFuzzing.cmake).
# Run: build/<dir>/tests/fuzz/safetensors_fuzz tests/fuzz/corpus/safetensors -max_total_time=60
# (copy the corpus folder first if new inputs should not be written into the repo).

add_executable(safetensors_fuzz safetensors_fuzz.cpp)
target_link_libraries(safetensors_fuzz PRIVATE ulie::loader)
target_include_directories(safetensors_fuzz PRIVATE "${PROJECT_SOURCE_DIR}/src/loader")
target_link_options(safetensors_fuzz PRIVATE -fsanitize=fuzzer)
ulie_set_warnings(safetensors_fuzz)

# KV cache operations (T12): the same driver as tests/unit/kv_cache/kv_property_test.cpp.
# Run: build/<dir>/tests/fuzz/kv_ops_fuzz -max_total_time=60
add_executable(kv_ops_fuzz kv_ops_fuzz.cpp)
target_link_libraries(kv_ops_fuzz PRIVATE ulie::kv_cache)
target_include_directories(kv_ops_fuzz PRIVATE "${PROJECT_SOURCE_DIR}/tests/unit/kv_cache")
target_link_options(kv_ops_fuzz PRIVATE -fsanitize=fuzzer)
ulie_set_warnings(kv_ops_fuzz)
