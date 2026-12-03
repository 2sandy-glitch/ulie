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
    unit/core/config_test.cpp
    unit/core/log_test.cpp
  LINK ulie::core nlohmann_json::nlohmann_json
  LABELS unit)
# checked_math.h is private to src/core; its unit test reaches it directly.
target_include_directories(ulie_core_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/core")

ulie_add_gtest(ulie_third_party_smoke_test
  SOURCES unit/third_party_smoke_test.cpp
  LINK nlohmann_json::nlohmann_json CLI11::CLI11 httplib::httplib
  LABELS third_party)

# Smoke tests of the ulie program. ulie_smoke_test(<name> EXIT <code> [JSON] [OUTPUT <regex>]
# [ENV <VAR=value>...] ARGS <args...>) runs it through smoke/run_ulie.cmake, which checks the
# exit code, and that stdout is JSON when JSON is given.
function(ulie_smoke_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "JSON" "EXIT;OUTPUT" "ARGS;ENV")
  list(JOIN arg_ARGS "|" joined_args)
  set(defines -DULIE=$<TARGET_FILE:ulie> "-DARGS=${joined_args}" -DEXPECT_EXIT=${arg_EXIT})
  if(arg_JSON)
    list(APPEND defines -DEXPECT_JSON=ON)
  endif()
  if(DEFINED arg_OUTPUT)
    list(APPEND defines "-DEXPECT_OUTPUT=${arg_OUTPUT}")
  endif()
  add_test(NAME smoke.${name}
    COMMAND ${CMAKE_COMMAND} ${defines} -P "${CMAKE_CURRENT_SOURCE_DIR}/smoke/run_ulie.cmake")
  set_tests_properties(smoke.${name} PROPERTIES LABELS smoke ENVIRONMENT "${arg_ENV}")
endfunction()

ulie_smoke_test(version EXIT 0 OUTPUT "^ulie 0\\.1\\.0\n" ARGS --version)
ulie_smoke_test(help EXIT 0 OUTPUT "ulie \\[OPTIONS\\] \\[SUBCOMMAND\\].*--print-config.*--max-num-seqs.*serve" ARGS --help)
ulie_smoke_test(no_arguments EXIT 0 OUTPUT "ulie \\[OPTIONS\\]" ARGS)
ulie_smoke_test(unknown_argument EXIT 2 OUTPUT "unknown flag --bogus" ARGS --bogus)
ulie_smoke_test(unknown_flag_hint EXIT 2 OUTPUT "did you mean --max-num-seqs" ARGS
  serve --max-num-seq 4)
ulie_smoke_test(bad_value EXIT 2 OUTPUT "port from flag --port must be an integer" ARGS
  --port abc)
ulie_smoke_test(unknown_env EXIT 2 OUTPUT "ULIE_PORTT" ENV ULIE_PORTT=1 ARGS --print-config)
ulie_smoke_test(missing_config_file EXIT 2 OUTPUT "does not exist" ARGS
  --config "${CMAKE_CURRENT_BINARY_DIR}/no-such-file.toml" --print-config)
ulie_smoke_test(print_config EXIT 0 JSON OUTPUT "\"log-level\"" ARGS --print-config)
# default < file < env < flag through the real program: port from the flag, host from the file,
# max-num-seqs from the env, log-format default.
ulie_smoke_test(print_config_precedence EXIT 0 JSON
  OUTPUT "\"host\": {[^}]*\"0\\.0\\.0\\.0\",[^}]*\"file\".*\"port\": {[^}]*9002,[^}]*\"flag\".*\"max-num-seqs\": {[^}]*5,[^}]*\"env\""
  ENV ULIE_PORT=9001 ULIE_MAX_NUM_SEQS=5
  ARGS serve --config "${CMAKE_CURRENT_SOURCE_DIR}/smoke/ulie.toml" --port 9002 --print-config)
foreach(command IN ITEMS serve generate doctor selftest bench)
  ulie_smoke_test(placeholder_${command} EXIT 3 OUTPUT "not implemented yet \\(task T[0-9]+\\)"
    ARGS ${command})
endforeach()
