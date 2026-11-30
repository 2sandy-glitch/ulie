# ULIE tests: GoogleTest unit tests (found by gtest_discover_tests) and smoke tests of the ulie
# program. Labels: unit, third_party, smoke (docs/developer-guide/testing.md).

include(GoogleTest)

# ulie_add_gtest(<target> SOURCES <files...> [LINK <targets...>] [LABELS <labels...>])
# A GoogleTest executable with ULIE warnings and sanitizers. Tests are listed when ctest runs
# (PRE_TEST), so cross and sanitizer builds never run test binaries at build time.
function(ulie_add_gtest target)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;LINK;LABELS")
  add_executable(${target} ${arg_SOURCES})
  target_link_libraries(${target} PRIVATE GTest::gtest_main ${arg_LINK})
  ulie_set_warnings(${target})
  ulie_enable_sanitizers(${target})
  gtest_discover_tests(${target}
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "${arg_LABELS}")
endfunction()

ulie_add_gtest(ulie_core_tests
  SOURCES
    unit/core/version_test.cpp
    unit/core/status_test.cpp
    unit/core/dtype_test.cpp
    unit/core/tensor_view_test.cpp
    unit/core/checked_math_test.cpp
  LINK ulie::core
  LABELS unit)
# checked_math.h is private to src/core; its unit test reaches it directly.
target_include_directories(ulie_core_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/core")

ulie_add_gtest(ulie_third_party_smoke_test
  SOURCES unit/third_party_smoke_test.cpp
  LINK nlohmann_json::nlohmann_json CLI11::CLI11 httplib::httplib
  LABELS third_party)

add_test(NAME smoke.version COMMAND ulie --version)
set_tests_properties(smoke.version PROPERTIES
  LABELS smoke
  PASS_REGULAR_EXPRESSION "ulie 0\\.1\\.0")

add_test(NAME smoke.help COMMAND ulie --help)
set_tests_properties(smoke.help PROPERTIES
  LABELS smoke
  PASS_REGULAR_EXPRESSION "Usage: ulie")

add_test(NAME smoke.unknown_argument COMMAND ulie --bogus)
set_tests_properties(smoke.unknown_argument PROPERTIES
  LABELS smoke
  WILL_FAIL TRUE)
