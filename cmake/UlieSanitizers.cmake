# Sanitizer flags from ULIE_SANITIZE: "" (off), "address;undefined", "thread" (GCC/Clang only).

set(_ulie_known_sanitizers address undefined thread)
foreach(_san IN LISTS ULIE_SANITIZE)
  if(NOT _san IN_LIST _ulie_known_sanitizers)
    message(FATAL_ERROR "ULIE_SANITIZE: unknown sanitizer '${_san}'. "
                        "Use \"\", \"address;undefined\" or \"thread\".")
  endif()
endforeach()
if("thread" IN_LIST ULIE_SANITIZE AND "address" IN_LIST ULIE_SANITIZE)
  message(FATAL_ERROR "ULIE_SANITIZE: 'thread' cannot be combined with 'address'.")
endif()
if(ULIE_SANITIZE AND MSVC)
  message(FATAL_ERROR "ULIE_SANITIZE is supported with GCC and Clang only, not MSVC. "
                      "Use the cpu-asan / cpu-tsan presets on Linux or macOS.")
endif()
if(ULIE_SANITIZE)
  message(STATUS "ULIE: sanitizers on: ${ULIE_SANITIZE}")
endif()

function(ulie_enable_sanitizers target)
  if(NOT ULIE_SANITIZE)
    return()
  endif()
  list(JOIN ULIE_SANITIZE "," san_list)
  set(flags -fsanitize=${san_list} -fno-omit-frame-pointer)
  if("undefined" IN_LIST ULIE_SANITIZE)
    # Stop at the first report of any kind, so a sanitizer finding always fails the test.
    list(APPEND flags -fno-sanitize-recover=all)
  endif()
  target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${flags}>")
  target_link_options(${target} PRIVATE -fsanitize=${san_list})
endfunction()
