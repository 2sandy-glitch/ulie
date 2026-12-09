# Warning flags for ULIE targets. ULIE_WERROR turns warnings into errors (CI sets it).

function(ulie_set_warnings target)
  if(MSVC)
    set(cxx_flags /W4 /permissive- /utf-8)
    if(ULIE_WERROR)
      list(APPEND cxx_flags /WX)
    endif()
  else()
    set(cxx_flags
      -Wall
      -Wextra
      -Wpedantic
      -Wshadow
      -Wconversion
      -Wsign-conversion
      -Wnon-virtual-dtor
      -Wold-style-cast
      -Wcast-align
      -Woverloaded-virtual
      -Wnull-dereference
      -Wdouble-promotion
      -Wformat=2
      -Wimplicit-fallthrough)
    if(ULIE_WERROR)
      list(APPEND cxx_flags -Werror)
      # GCC 13 (Ubuntu 24.04's default) reports a false null dereference inside libstdc++'s own
      # <streambuf> at -O3. Keep the warning, but do not fail the build on it there.
      if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
        list(APPEND cxx_flags -Wno-error=null-dereference)
      endif()
    endif()
  endif()
  target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${cxx_flags}>")

  # GPU sources: nvcc's own warnings plus a light host set; ROCm clang takes clang flags.
  if(ULIE_BACKEND_CUDA)
    set(cuda_flags "")
    if(NOT MSVC)
      list(APPEND cuda_flags "-Xcompiler=-Wall,-Wextra")
    endif()
    if(ULIE_WERROR)
      list(APPEND cuda_flags "-Werror=all-warnings")
      if(NOT MSVC)
        list(APPEND cuda_flags "-Xcompiler=-Werror")
      endif()
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${cuda_flags}>")
  endif()
  if(ULIE_BACKEND_HIP)
    set(hip_flags -Wall -Wextra -Wshadow)
    if(ULIE_WERROR)
      list(APPEND hip_flags -Werror)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:${hip_flags}>")
  endif()
endfunction()
