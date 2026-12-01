# libFuzzer targets, built only with -DULIE_BUILD_FUZZERS=ON and Clang (cmake/UlieFuzzing.cmake).
# Run: build/<dir>/tests/fuzz/safetensors_fuzz tests/fuzz/corpus/safetensors -max_total_time=60
# (copy the corpus folder first if new inputs should not be written into the repo).

add_executable(safetensors_fuzz safetensors_fuzz.cpp)
target_link_libraries(safetensors_fuzz PRIVATE ulie::loader)
target_include_directories(safetensors_fuzz PRIVATE "${PROJECT_SOURCE_DIR}/src/loader")
target_link_options(safetensors_fuzz PRIVATE -fsanitize=fuzzer)
ulie_set_warnings(safetensors_fuzz)
