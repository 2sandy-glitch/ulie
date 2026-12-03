# Third-party C++ libraries, fetched with FetchContent and pinned by release archive SHA-256.
# Policy and licences: third_party/README.md (ADR-0018, ADR-0022). Each declaration below is the
# hand-kept SBOM entry: name, version, URL, hash, licence. Change all of them through an RFC (D35).
#
# Downloads land in build/<preset>/_deps (or FETCHCONTENT_BASE_DIR). Offline or cached builds:
# -DFETCHCONTENT_FULLY_DISCONNECTED=ON with a filled FETCHCONTENT_BASE_DIR.
#
# Every dependency is SYSTEM (its headers do not trigger our warnings in our targets) and
# EXCLUDE_FROM_ALL (only what a ULIE target links is built). None gets ULIE's warning flags or
# -Werror: those are set per ULIE target by ulie_set_warnings().

include(FetchContent)

# nlohmann/json 3.12.0, MIT. json.tar.xz is the release's small archive (headers + CMake files).
set(JSON_BuildTests OFF CACHE INTERNAL "")
set(JSON_Install OFF CACHE INTERNAL "")
FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SYSTEM
  EXCLUDE_FROM_ALL)

# CLI11 2.7.2, BSD-3-Clause. Header-only.
set(CLI11_PRECOMPILED OFF CACHE INTERNAL "")
set(CLI11_BUILD_TESTS OFF CACHE INTERNAL "")
set(CLI11_BUILD_EXAMPLES OFF CACHE INTERNAL "")
set(CLI11_BUILD_DOCS OFF CACHE INTERNAL "")
set(CLI11_INSTALL OFF CACHE INTERNAL "")
FetchContent_Declare(cli11
  URL https://github.com/CLIUtils/CLI11/releases/download/v2.7.2/CLI11-2.7.2-Source.tar.gz
  URL_HASH SHA256=0cb0ef44c4c7129ea972505ee81e6d09c71b2e7fe59ca3a13c47d8a994d682b2
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SYSTEM
  EXCLUDE_FROM_ALL)

# cpp-httplib 0.69.0, MIT. Header-only. The project publishes no release asset, so this is the
# tag source archive. No TLS or compression in the engine (ADR-0020): every optional library off.
set(HTTPLIB_COMPILE OFF CACHE INTERNAL "")
set(HTTPLIB_INSTALL OFF CACHE INTERNAL "")
set(HTTPLIB_TEST OFF CACHE INTERNAL "")
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE INTERNAL "")
set(HTTPLIB_USE_WOLFSSL_IF_AVAILABLE OFF CACHE INTERNAL "")
set(HTTPLIB_USE_MBEDTLS_IF_AVAILABLE OFF CACHE INTERNAL "")
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE INTERNAL "")
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE INTERNAL "")
set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF CACHE INTERNAL "")
FetchContent_Declare(httplib
  URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.69.0.tar.gz
  URL_HASH SHA256=b3c60c5bc4c86dfa5b84281229d31c5ac975bc1b99707104fa912f9982e342f1
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SYSTEM
  EXCLUDE_FROM_ALL)

FetchContent_MakeAvailable(nlohmann_json cli11 httplib)

# GoogleTest 1.18.0, BSD-3-Clause. Tests only.
if(ULIE_BUILD_TESTS)
  set(BUILD_GMOCK OFF CACHE INTERNAL "")
  set(INSTALL_GTEST OFF CACHE INTERNAL "")
  # Use the same MSVC runtime (/MD) as ULIE targets.
  set(gtest_force_shared_crt ON CACHE INTERNAL "")
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz
    URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM
    EXCLUDE_FROM_ALL)
  FetchContent_MakeAvailable(googletest)
endif()

foreach(_ulie_dep_target IN ITEMS nlohmann_json::nlohmann_json CLI11::CLI11 httplib::httplib)
  if(NOT TARGET ${_ulie_dep_target})
    message(FATAL_ERROR "ULIE: dependency target ${_ulie_dep_target} is missing after FetchContent")
  endif()
endforeach()
if(ULIE_BUILD_TESTS AND NOT TARGET GTest::gtest_main)
  message(FATAL_ERROR "ULIE: dependency target GTest::gtest_main is missing after FetchContent")
endif()
