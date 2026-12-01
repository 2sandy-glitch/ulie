# ULIE_BUILD_FUZZERS: libFuzzer targets in tests/fuzz/ (docs/developer-guide/building.md).
# Clang only. Every ULIE target (and the pinned dependencies) gets fuzzer coverage instrumentation
# plus ASan and UBSan, so a bug found in a library shows up with a full report; only the fuzz
# executables link the libFuzzer main (-fsanitize=fuzzer).

if(NOT ULIE_BUILD_FUZZERS)
  return()
endif()
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  message(FATAL_ERROR "ULIE_BUILD_FUZZERS needs Clang (libFuzzer); this compiler is "
                      "${CMAKE_CXX_COMPILER_ID}. Configure with -DCMAKE_CXX_COMPILER=clang++.")
endif()
if(ULIE_SANITIZE)
  message(FATAL_ERROR "ULIE_BUILD_FUZZERS already turns on ASan + UBSan; leave ULIE_SANITIZE empty.")
endif()
message(STATUS "ULIE: fuzz targets on (libFuzzer + ASan + UBSan)")
add_compile_options(-fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=all
                    -fno-omit-frame-pointer -g)
add_link_options(-fsanitize=address,undefined)
