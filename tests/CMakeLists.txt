# ULIE tests. T01: one unit test without a framework and two smoke tests of the ulie program.
# GoogleTest arrives with T02.

add_executable(ulie_version_test unit/core/version_test.cpp)
target_link_libraries(ulie_version_test PRIVATE ulie::core)
ulie_set_warnings(ulie_version_test)
ulie_enable_sanitizers(ulie_version_test)

add_test(NAME core.version COMMAND ulie_version_test)
set_tests_properties(core.version PROPERTIES LABELS unit)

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
