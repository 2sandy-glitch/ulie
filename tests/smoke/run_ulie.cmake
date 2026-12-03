# run_ulie.cmake: runs the ulie program once and checks its exit code and output.
# Used by the smoke tests in tests/CMakeLists.txt as `cmake -D... -P run_ulie.cmake`.
#   ULIE          path of the ulie binary
#   ARGS          arguments, separated by '|' (a ';' list does not survive add_test)
#   EXPECT_EXIT   expected exit code
#   EXPECT_JSON   if ON, stdout must parse as JSON (checked with CMake's string(JSON))
#   EXPECT_OUTPUT optional regular expression that stdout + stderr must match

string(REPLACE "|" ";" ulie_args "${ARGS}")
execute_process(
  COMMAND "${ULIE}" ${ulie_args}
  RESULT_VARIABLE exit_code
  OUTPUT_VARIABLE out
  ERROR_VARIABLE err)
message("exit code: ${exit_code}\nstdout:\n${out}\nstderr:\n${err}")

if(NOT exit_code STREQUAL "${EXPECT_EXIT}")
  message(FATAL_ERROR "expected exit code ${EXPECT_EXIT}, got ${exit_code}")
endif()
if(EXPECT_JSON)
  string(JSON json_type ERROR_VARIABLE json_error TYPE "${out}")
  if(json_error OR NOT json_type STREQUAL "OBJECT")
    message(FATAL_ERROR "stdout is not a JSON object: ${json_error}")
  endif()
endif()
if(DEFINED EXPECT_OUTPUT AND NOT "${out}${err}" MATCHES "${EXPECT_OUTPUT}")
  message(FATAL_ERROR "output does not match: ${EXPECT_OUTPUT}")
endif()
