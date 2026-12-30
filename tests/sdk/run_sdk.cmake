# run_sdk.cmake: the official openai SDK test (T17) against `ulie serve`.
# Used by the sdk.* tests: cmake -DULIE=... -DSDK_DIR=... [-DMODEL_GLOB=...] -P run_sdk.cmake
#   ULIE        path of the ulie binary
#   SDK_DIR     tools/sdk-test (requirements.txt, run_sdk_test.py, .venv)
#   MODEL_GLOB  optional: serve the first path matching this glob (a Hugging Face cache snapshot
#               or a GGUF file) instead of the fake engine; SKIPPED when nothing matches
# The venv is made with uv on first use (needs the network once). Without uv or Python the test
# prints SKIPPED and is reported as skipped, not passed.
#
# Both sdk.* tests share the venv and ctest runs them in parallel, so creating it is guarded by a
# file lock (also across ctest runs), and the venv counts as ready only after its packages are
# installed (.ulie-ready). Before, the second test could import a half-installed openai package.

set(venv_dir "${SDK_DIR}/.venv")
set(venv_ready "${venv_dir}/.ulie-ready")
if(WIN32)
  set(venv_python "${venv_dir}/Scripts/python.exe")
else()
  set(venv_python "${venv_dir}/bin/python")
endif()

if(NOT EXISTS "${venv_ready}")
  file(LOCK "${SDK_DIR}/.venv.lock" GUARD PROCESS TIMEOUT 600 RESULT_VARIABLE lock_rc)
  if(NOT lock_rc STREQUAL "0")
    message(FATAL_ERROR "could not lock ${SDK_DIR}/.venv.lock: ${lock_rc}")
  endif()
  if(NOT EXISTS "${venv_ready}")  # another test may have made it while this one waited
    find_program(UV uv)
    if(NOT UV)
      message("SKIPPED: uv is not installed; run `make sdk-venv` or install uv")
      return()
    endif()
    file(REMOVE_RECURSE "${venv_dir}")  # a venv left half-made by an earlier run
    execute_process(COMMAND "${UV}" venv --python 3.12 "${venv_dir}" RESULT_VARIABLE rc)
    if(rc EQUAL 0)
      execute_process(COMMAND "${UV}" pip install --python "${venv_python}"
                              -r "${SDK_DIR}/requirements.txt" RESULT_VARIABLE rc)
    endif()
    if(NOT rc EQUAL 0 OR NOT EXISTS "${venv_python}")
      message("SKIPPED: could not create ${venv_dir} (offline or no Python 3.12)")
      return()
    endif()
    file(TOUCH "${venv_ready}")
  endif()
  file(LOCK "${SDK_DIR}/.venv.lock" RELEASE)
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
