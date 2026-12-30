# quality_run.cmake: the whole ulie-quality program (T50) on a model from the Hugging Face cache and
# a text made here. Used by smoke.quality_run in tests/CMakeLists.txt.
#   QUALITY       path of the ulie-quality binary
#   HUB_FOLDER    cache folder name, e.g. models--org--name
#   REVISION      pinned snapshot sha
#   WORK_DIR      folder for the text, the reference and the reports
# Prints "SKIPPED: ..." (the test's skip pattern) when the snapshot is not in the cache.

if(DEFINED ENV{HF_HUB_CACHE})
  set(hub "$ENV{HF_HUB_CACHE}")
elseif(DEFINED ENV{HF_HOME})
  set(hub "$ENV{HF_HOME}/hub")
elseif(DEFINED ENV{USERPROFILE})
  set(hub "$ENV{USERPROFILE}/.cache/huggingface/hub")
else()
  set(hub "$ENV{HOME}/.cache/huggingface/hub")
endif()
set(model "${hub}/${HUB_FOLDER}/snapshots/${REVISION}")
if(NOT EXISTS "${model}/tokenizer.json" OR NOT EXISTS "${model}/model.safetensors")
  message("SKIPPED: ${model} is not in the cache. Download it with:\n"
          "  uvx --from huggingface_hub hf download <repo> --revision ${REVISION}")
  return()
endif()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
set(text "")
foreach(i RANGE 200)
  string(APPEND text "Line ${i}: the river was ${i} metres wide when they crossed it.\n")
endforeach()
file(WRITE "${WORK_DIR}/text.txt" "${text}")
file(SHA256 "${WORK_DIR}/text.txt" text_sha)

function(run_quality want_exit want_text)
  execute_process(COMMAND "${QUALITY}" ${ARGN}
    RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  message("exit code: ${code}\nstdout:\n${out}\nstderr:\n${err}")
  if(NOT code EQUAL want_exit)
    message(FATAL_ERROR "expected exit code ${want_exit}: ${ARGN}")
  endif()
  if(NOT "${out}${err}" MATCHES "${want_text}")
    message(FATAL_ERROR "the output does not match '${want_text}'")
  endif()
endfunction()

function(expect_json file want)
  file(READ "${WORK_DIR}/${file}" report)
  string(JSON got GET "${report}" ${ARGN})
  if(NOT got STREQUAL want)
    message(FATAL_ERROR "${file}: ${ARGN} is ${got}, expected ${want}")
  endif()
endfunction()

set(make_reference reference --model "${model}" --weights f32 --text "${WORK_DIR}/text.txt"
  --chunk 32 --chunks 2 --output "${WORK_DIR}/f32.ref")
run_quality(2 "--output is required" reference --model "${model}" --weights f32 --text x)
run_quality(1 "SHA-256" ${make_reference})  # not the pinned text, and nobody said so
run_quality(0 "32 positions" ${make_reference} --text-sha256 ${text_sha} --label pc-0)

run_quality(0 "same best token +100%" compare --model "${model}" --weights f32
  --reference "${WORK_DIR}/f32.ref" --output "${WORK_DIR}/f32.json")
expect_json(f32.json 0.0 result kl_nats max)
expect_json(f32.json 32 result positions)
expect_json(f32.json ${text_sha} text sha256)
expect_json(f32.json ${REVISION} candidate model revision)
expect_json(f32.json pc-0 reference machine_label)

run_quality(0 "int8 weights on cpu" compare --model "${model}" --weights int8
  --reference "${WORK_DIR}/f32.ref" --output "${WORK_DIR}/int8.json"
  --positions "${WORK_DIR}/int8.csv")
file(READ "${WORK_DIR}/int8.json" report)
string(JSON kl GET "${report}" result kl_nats mean)
if(NOT kl GREATER 0)
  message(FATAL_ERROR "INT8 weights give a mean KL of ${kl}")
endif()
file(STRINGS "${WORK_DIR}/int8.csv" rows)
list(LENGTH rows n_rows)
if(NOT n_rows EQUAL 33)
  message(FATAL_ERROR "the CSV has ${n_rows} lines, expected a header and 32 positions")
endif()

# A report must not name a weight type that the model does not have, and the original is never a
# GGUF file.
run_quality(1 "GPTQ or AWQ" compare --model "${model}" --weights int4
  --reference "${WORK_DIR}/f32.ref")
file(WRITE "${WORK_DIR}/text.gguf" "not a model")
run_quality(1 "GGUF" compare --model "${WORK_DIR}/text.gguf" --weights gguf
  --reference "${WORK_DIR}/f32.ref")
run_quality(1 "original safetensors model" reference --model "${WORK_DIR}/text.gguf" --weights gguf
  --text "${WORK_DIR}/text.txt" --output "${WORK_DIR}/gguf.ref")

file(SIZE "${WORK_DIR}/f32.ref" size)
math(EXPR cut "${size} - 1")
execute_process(COMMAND head -c ${cut} "${WORK_DIR}/f32.ref" OUTPUT_FILE "${WORK_DIR}/cut.ref"
  RESULT_VARIABLE code)
if(code EQUAL 0)  # no `head` on Windows
  run_quality(1 "error" compare --model "${model}" --weights f32 --reference "${WORK_DIR}/cut.ref")
endif()
# Large for a random model: its probabilities are nearly equal, so almost every token is kept.
file(REMOVE "${WORK_DIR}/f32.ref" "${WORK_DIR}/cut.ref")
