# run_sdk.cmake: the official openai SDK test (T17) against `ulie serve`.
# Used by the sdk.* tests: cmake -DULIE=... -DSDK_DIR=... [-DMODEL_GLOB=...] -P run_sdk.cmake
#   ULIE        path of the ulie binary
#   SDK_DIR     tools/sdk-test (requirements.txt, run_sdk_test.py, .venv)
#   MODEL_GLOB  optional: serve the first folder matching this glob (a Hugging Face cache
#               snapshot) instead of the fake engine; SKIPPED when nothing matches
# The venv is made with uv on first use (needs the network once). Without uv or Python the test
# prints SKIPPED and is reported as skipped, not passed.

if(WIN32)
  set(venv_python "${SDK_DIR}/.venv/Scripts/python.exe")
else()
  set(venv_python "${SDK_DIR}/.venv/bin/python")
endif()

if(NOT EXISTS "${venv_python}")
  find_program(UV uv)
  if(NOT UV)
    message("SKIPPED: uv is not installed; run `make sdk-venv` or install uv")
    return()
  endif()
  execute_process(COMMAND "${UV}" venv --python 3.12 "${SDK_DIR}/.venv" RESULT_VARIABLE rc)
  if(rc EQUAL 0)
    execute_process(COMMAND "${UV}" pip install --python "${venv_python}"
                            -r "${SDK_DIR}/requirements.txt" RESULT_VARIABLE rc)
  endif()
  if(NOT rc EQUAL 0 OR NOT EXISTS "${venv_python}")
    message("SKIPPED: could not create ${SDK_DIR}/.venv (offline or no Python 3.12)")
    return()
  endif()
endif()

set(serve_args --fake-engine)
if(DEFINED MODEL_GLOB AND NOT MODEL_GLOB STREQUAL "")
  file(GLOB model_dirs LIST_DIRECTORIES true "${MODEL_GLOB}")
  if(NOT model_dirs)
    message("SKIPPED: no model matches ${MODEL_GLOB}; download it with `hf download`")
    return()
  endif()
  list(GET model_dirs 0 model_dir)
  set(serve_args --model "${model_dir}")
endif()
if(DEFINED DEVICE AND NOT DEVICE STREQUAL "")  # T25: the same test against the GPU path
  list(APPEND serve_args --device "${DEVICE}")
endif()

execute_process(
  COMMAND "${venv_python}" "${SDK_DIR}/run_sdk_test.py" --launch "${ULIE}" -- ${serve_args}
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "openai SDK test failed (exit ${rc})")
endif()
