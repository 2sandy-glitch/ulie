# Builds the Rust tokenizer shim (src/tokenizer/shim) with cargo and imports it as ulie::tok_shim.
# No CMake-Rust helper library is used (a new dependency would need an RFC, D35): one custom
# command runs `cargo build --release --locked`, and an IMPORTED static library points at the
# result. Cargo.lock pins every crate; cargo itself decides whether anything needs rebuilding.
# Docs: docs/developer-guide/building.md (Rust toolchain).

set(ULIE_TOK_SHIM_DIR "${PROJECT_SOURCE_DIR}/src/tokenizer/shim")
set(ULIE_CARGO_TARGET_DIR "${CMAKE_BINARY_DIR}/cargo")

find_program(ULIE_CARGO cargo HINTS "$ENV{CARGO_HOME}/bin" "$ENV{HOME}/.cargo/bin"
                                    "$ENV{USERPROFILE}/.cargo/bin")
if(NOT ULIE_CARGO)
  message(FATAL_ERROR
    "ULIE needs the Rust toolchain (cargo) to build the tokenizer shim (ADR-0006), and cargo was "
    "not found.\n"
    "Install Rust for your user from https://rustup.rs, for example:\n"
    "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal\n"
    "  (Windows: download and run rustup-init.exe from https://rustup.rs)\n"
    "then open a new shell, or pass -DULIE_CARGO=/path/to/cargo.")
endif()
execute_process(COMMAND "${ULIE_CARGO}" --version OUTPUT_VARIABLE _ulie_cargo_version
                OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _ulie_cargo_rc)
if(NOT _ulie_cargo_rc EQUAL 0)
  message(FATAL_ERROR "ULIE: '${ULIE_CARGO} --version' failed; check the Rust installation.")
endif()
message(STATUS "ULIE: Rust tokenizer shim with ${_ulie_cargo_version}")

if(WIN32)
  set(_ulie_tok_lib "${ULIE_CARGO_TARGET_DIR}/release/ulie_tok_shim.lib")
else()
  set(_ulie_tok_lib "${ULIE_CARGO_TARGET_DIR}/release/libulie_tok_shim.a")
endif()

# Offline only on request: cargo reads CARGO_NET_OFFLINE itself at build time too, but --offline
# makes the choice visible in the build log.
set(_ulie_cargo_flags --release --locked)
if("$ENV{CARGO_NET_OFFLINE}" MATCHES "^(1|true|TRUE|yes|on|ON)$")
  list(APPEND _ulie_cargo_flags --offline)
endif()

# MSVC: cargo must link with the same link.exe as the C++ code and use the same C runtime.
# - Linker: rustc calls plain `link.exe`, which in Git Bash (the CI shell, also common locally)
#   resolves to Git's coreutils `/usr/bin/link` before the MSVC one (#41). CARGO_TARGET_<triple>_
#   LINKER pins it to CMAKE_LINKER, which CMake found next to cl.exe.
# - C runtime: the Rust static library follows CMAKE_MSVC_RUNTIME_LIBRARY, so it never mixes the
#   DLL runtime (/MD, the CMake default; GoogleTest uses it via gtest_force_shared_crt) with the
#   static one (/MT). Rust's msvc default is the DLL runtime; the flag makes the choice explicit.
set(_ulie_cargo_env "")
if(MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
  execute_process(COMMAND "${ULIE_CARGO}" -vV OUTPUT_VARIABLE _ulie_cargo_vv
                  RESULT_VARIABLE _ulie_cargo_vv_rc)
  if(NOT _ulie_cargo_vv_rc EQUAL 0 OR NOT _ulie_cargo_vv MATCHES "host: ([^\r\n]+)")
    message(FATAL_ERROR "ULIE: '${ULIE_CARGO} -vV' did not report the host triple.")
  endif()
  string(TOUPPER "${CMAKE_MATCH_1}" _ulie_rust_host)
  string(REPLACE "-" "_" _ulie_rust_host "${_ulie_rust_host}")
  if(NOT CMAKE_LINKER OR NOT IS_ABSOLUTE "${CMAKE_LINKER}" OR NOT EXISTS "${CMAKE_LINKER}")
    message(FATAL_ERROR "ULIE: no MSVC linker for cargo (CMAKE_LINKER='${CMAKE_LINKER}'). "
                        "Configure from an MSVC developer environment.")
  endif()
  if(DEFINED CMAKE_MSVC_RUNTIME_LIBRARY AND NOT CMAKE_MSVC_RUNTIME_LIBRARY MATCHES "DLL")
    set(_ulie_crt_static "+crt-static")
  else()
    set(_ulie_crt_static "-crt-static")
  endif()
  message(STATUS "ULIE: cargo links with ${CMAKE_LINKER} (${_ulie_crt_static})")
  set(_ulie_cargo_env
    "CARGO_TARGET_${_ulie_rust_host}_LINKER=${CMAKE_LINKER}"
    "CARGO_TARGET_${_ulie_rust_host}_RUSTFLAGS=-Ctarget-feature=${_ulie_crt_static}")
endif()

file(GLOB _ulie_tok_sources CONFIGURE_DEPENDS "${ULIE_TOK_SHIM_DIR}/src/*.rs"
     "${PROJECT_SOURCE_DIR}/src/loader/gguf/rust/src/*.rs")
add_custom_command(
  OUTPUT "${_ulie_tok_lib}"
  COMMAND "${CMAKE_COMMAND}" -E env ${_ulie_cargo_env}
          "${ULIE_CARGO}" build ${_ulie_cargo_flags}
          --manifest-path "${ULIE_TOK_SHIM_DIR}/Cargo.toml"
          --target-dir "${ULIE_CARGO_TARGET_DIR}"
  DEPENDS ${_ulie_tok_sources} "${ULIE_TOK_SHIM_DIR}/Cargo.toml" "${ULIE_TOK_SHIM_DIR}/Cargo.lock"
          "${PROJECT_SOURCE_DIR}/src/loader/gguf/rust/Cargo.toml"
  COMMENT "Building the Rust tokenizer shim (cargo build --release --locked)"
  USES_TERMINAL
  VERBATIM)
add_custom_target(ulie_tok_shim_build DEPENDS "${_ulie_tok_lib}")

add_library(ulie_tok_shim STATIC IMPORTED GLOBAL)
add_library(ulie::tok_shim ALIAS ulie_tok_shim)
set_target_properties(ulie_tok_shim PROPERTIES
  IMPORTED_LOCATION "${_ulie_tok_lib}"
  INTERFACE_INCLUDE_DIRECTORIES "${ULIE_TOK_SHIM_DIR}")
add_dependencies(ulie_tok_shim ulie_tok_shim_build)

# System libraries the Rust standard library needs (`rustc --print native-static-libs`).
if(WIN32)
  # synchronization: WaitOnAddress / WakeByAddress*, used by the Rust std mutex and condvar.
  target_link_libraries(ulie_tok_shim INTERFACE ws2_32 userenv bcrypt ntdll advapi32 synchronization)
elseif(APPLE)
  target_link_libraries(ulie_tok_shim INTERFACE m)
else()
  find_package(Threads REQUIRED)
  target_link_libraries(ulie_tok_shim INTERFACE Threads::Threads ${CMAKE_DL_LIBS} m rt)
endif()
