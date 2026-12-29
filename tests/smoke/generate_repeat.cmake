# generate_repeat.cmake: runs `ulie generate` twice on a model from the Hugging Face cache and
# compares the generated text (stdout without the JSON summary line).
# Used by the T16 smoke tests in tests/CMakeLists.txt as `cmake -D... -P generate_repeat.cmake`.
#   ULIE          path of the ulie binary
#   HUB_FOLDER    cache folder name, e.g. models--org--name
#   REVISION      pinned snapshot sha
#   ARGS_A        arguments of run A after --model, separated by '|'
#   ARGS_B        arguments of run B
#   EXPECT        SAME or DIFFERENT
# Prints "SKIPPED: ..." (the test's skip pattern) when the snapshot is not in the cache.

if(DEFINED ENV{HF_HUB_CACHE})
  set(hub "$ENV{HF_HUB_CACHE}")
elseif(DEFINED ENV{HF_HOME})
  set(hub "$ENV{HF_HOME}/hub")
elseif(DEFINED ENV{XDG_CACHE_HOME})
  set(hub "$ENV{XDG_CACHE_HOME}/huggingface/hub")
elseif(DEFINED ENV{USERPROFILE})
  set(hub "$ENV{USERPROFILE}/.cache/huggingface/hub")
else()
  set(hub "$ENV{HOME}/.cache/huggingface/hub")
endif()
set(model "${hub}/${HUB_FOLDER}/snapshots/${REVISION}")
if(NOT EXISTS "${model}/config.json" OR NOT EXISTS "${model}/model.safetensors")
  message("SKIPPED: ${model} is not in the cache. Download it with:\n"
          "  uvx --from huggingface_hub hf download <repo> --revision ${REVISION}")
  return()
endif()

function(run_once label joined result_var)
  string(REPLACE "|" ";" args "${joined}")
  execute_process(
    COMMAND "${ULIE}" generate --model "${model}" ${args}
    RESULT_VARIABLE code
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err)
  message("run ${label}: exit ${code}\nstdout:\n${out}")
  if(NOT code EQUAL 0)
    message(FATAL_ERROR "run ${label} failed with exit ${code}:\n${err}")
  endif()
  # Drop the JSON summary (the last line); keep the text.
  string(REGEX REPLACE "\n{\"[^\n]*}\n$" "" text "${out}")
  if(text STREQUAL out)
    message(FATAL_ERROR "run ${label}: no JSON summary line at the end of stdout")
  endif()
  # The summary says where the run was done (#192).
  if(NOT out MATCHES "\n{[^\n]*\"device\":\"cpu\"[^\n]*}\n$")
    message(FATAL_ERROR "run ${label}: the summary line does not name the device")
  endif()
  set(${result_var} "${text}" PARENT_SCOPE)
endfunction()

run_once(A "${ARGS_A}" text_a)
run_once(B "${ARGS_B}" text_b)
if(EXPECT STREQUAL "SAME" AND NOT text_a STREQUAL text_b)
  message(FATAL_ERROR "the two runs differ:\nA: [${text_a}]\nB: [${text_b}]")
endif()
if(EXPECT STREQUAL "DIFFERENT" AND text_a STREQUAL text_b)
  message(FATAL_ERROR "the two runs were expected to differ but both gave:\n[${text_a}]")
endif()
