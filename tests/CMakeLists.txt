# ULIE tests: GoogleTest unit tests (found by gtest_discover_tests) and smoke tests of the ulie
# program. Labels: unit, third_party, smoke, guards (docs/developer-guide/testing.md).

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

ulie_add_gtest(ulie_loader_tests
  SOURCES
    unit/loader/safetensors_parser_test.cpp
    unit/loader/weight_source_test.cpp
    unit/loader/integrity_test.cpp
  LINK ulie::loader
  LABELS unit)
# The parser, SHA-256 and test helpers are private to src/loader; the tests reach them directly.
target_include_directories(ulie_loader_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/loader"
                                                     "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader")
target_compile_definitions(ulie_loader_tests PRIVATE "ULIE_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}\"")

# Loads the real Qwen3-0.6B from the Hugging Face cache or ULIE_TEST_MODEL_DIR; skipped with
# download instructions when the model is not on the machine.
ulie_add_gtest(ulie_loader_integration_tests
  SOURCES integration/loader/qwen3_load_test.cpp
  LINK ulie::loader
  LABELS integration)
target_compile_definitions(ulie_loader_integration_tests
  PRIVATE "ULIE_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}\"")

ulie_add_gtest(ulie_models_tests
  SOURCES
    unit/models/model_config_test.cpp
    unit/models/generation_config_test.cpp
    unit/models/arch_registry_test.cpp
    unit/models/weight_validator_test.cpp
  LINK ulie::models nlohmann_json::nlohmann_json
  LABELS unit)
# Config samples live in tests/data/configs; the safetensors builders come from the loader tests.
target_include_directories(ulie_models_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader"
                                                     "${CMAKE_CURRENT_SOURCE_DIR}/unit/models")
target_compile_definitions(ulie_models_tests PRIVATE "ULIE_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}\"")

# Normalises and validates the real Qwen3-0.6B and the tiny random Qwen3, Qwen2.5 and Llama 3.2
# from the Hugging Face cache; each is skipped with download instructions when absent.
ulie_add_gtest(ulie_models_integration_tests
  SOURCES integration/models/real_model_config_test.cpp
  LINK ulie::models
  LABELS integration)

# CPU forward pieces (T11): FP32 weight store, contiguous KV cache, one decoder layer vs a naive
# double loop, greedy generation on a tiny random model.
ulie_add_gtest(ulie_models_cpu_tests
  SOURCES
    unit/models_cpu/weight_store_test.cpp
    unit/models_cpu/contiguous_kv_cache_test.cpp
    unit/models_cpu/decoder_layer_test.cpp
    unit/models_cpu/greedy_generate_test.cpp
  LINK ulie::models_cpu ulie::engine
  LABELS unit)
target_include_directories(ulie_models_cpu_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader")

# CPU FP32 forward pass and greedy generation (T11) against the locked goldens (D27): exact greedy
# ids, top-20 and full logits, per-layer activations within tests/golden/tolerances.json. Weights
# come from the Hugging Face cache at the pinned revision; without them each model is skipped.
ulie_add_gtest(ulie_forward_golden_tests
  SOURCES integration/models/golden_forward_test.cpp
  LINK ulie::engine ulie::models_cpu nlohmann_json::nlohmann_json
  LABELS golden integration)
target_compile_definitions(ulie_forward_golden_tests PRIVATE
  ULIE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")

# Tokenizer (T09). The unit tests also call the C shim directly (ulie_tok.h) for its error paths.
ulie_add_gtest(ulie_tokenizer_tests
  SOURCES
    unit/tokenizer/tokenizer_test.cpp
    unit/tokenizer/chat_template_test.cpp
  LINK ulie::tokenizer ulie::tok_shim nlohmann_json::nlohmann_json
  LABELS unit)

# Golden tests against tests/golden/<model>/manifest.json (D27). Tokenizer files come from the
# Hugging Face cache at the pinned revision; without them the tests are skipped, not passed.
ulie_add_gtest(ulie_tokenizer_golden_tests
  SOURCES integration/tokenizer/golden_tokenizer_test.cpp
  LINK ulie::tokenizer nlohmann_json::nlohmann_json
  LABELS golden integration)
target_include_directories(ulie_tokenizer_golden_tests PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/unit/tokenizer")
target_compile_definitions(ulie_tokenizer_golden_tests PRIVATE
  ULIE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden"
  ULIE_GOLDEN_MODELS_JSON="${PROJECT_SOURCE_DIR}/tools/golden/models.json")

# Ops registry and device layer (T10, T19): SIMD levels, op names, the fallback chain walk, GPU
# arch tables, fake devices, the device registry, ULIE_FORCE_IMPL and the dtype check at load.
ulie_add_gtest(ulie_ops_tests
  SOURCES
    unit/ops/simd_level_test.cpp
    unit/ops/impl_select_test.cpp
    unit/ops/gpu_arch_caps_test.cpp
    unit/ops/ops_registry_test.cpp
    unit/ops/device_registry_test.cpp
  LINK ulie::ops nlohmann_json::nlohmann_json
  LABELS unit)

# CPU kernels (T10): every SIMD variant vs its scalar reference, known values, GEMM, attention,
# feature detection and dispatch.
ulie_add_gtest(ulie_backend_cpu_tests
  SOURCES
    unit/backend_cpu/simd_variants_test.cpp
    unit/backend_cpu/reference_kernels_test.cpp
    unit/backend_cpu/gemm_test.cpp
    unit/backend_cpu/attention_test.cpp
    unit/backend_cpu/dispatch_test.cpp
    unit/backend_cpu/cpu_device_test.cpp
  LINK ulie::backend_cpu nlohmann_json::nlohmann_json
  LABELS unit)
# The device-layer test helpers (FakeDevice, CapturedLog) live with the ops tests.
target_include_directories(ulie_backend_cpu_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/ops")

# GPU device layer (T19), only in CUDA or HIP builds: the real probe runs on any machine; with no
# driver or no GPU it reports zero devices and a note, never a crash.
if(ULIE_BACKEND_CUDA)
  ulie_add_gtest(ulie_backend_gpu_tests
    SOURCES unit/backend_gpu/gpu_probe_test.cpp
    LINK ulie::backend_cuda ulie::backend_cpu nlohmann_json::nlohmann_json
    LABELS unit)
elseif(ULIE_BACKEND_HIP)
  ulie_add_gtest(ulie_backend_gpu_tests
    SOURCES unit/backend_gpu/gpu_probe_test.cpp
    LINK ulie::backend_hip ulie::backend_cpu nlohmann_json::nlohmann_json
    LABELS unit)
endif()
if(TARGET ulie_backend_gpu_tests)
  target_include_directories(ulie_backend_gpu_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/ops")
endif()

# Paged KV bookkeeping (T12): block pool, block tables with copy-on-write, versioned block hash
# with locked vectors, staged diffs, CSR export, and a seeded random-operation property test with
# the full invariant check after every step.
ulie_add_gtest(ulie_kv_cache_tests
  SOURCES
    unit/kv_cache/block_hash_test.cpp
    unit/kv_cache/block_pool_test.cpp
    unit/kv_cache/block_table_test.cpp
    unit/kv_cache/block_table_diff_test.cpp
    unit/kv_cache/csr_page_table_test.cpp
    unit/kv_cache/kv_manager_test.cpp
    unit/kv_cache/kv_property_test.cpp
  LINK ulie::kv_cache
  LABELS unit)

# ulie doctor through run_cli (T19): the --json output parses and holds the documented sections.
ulie_add_gtest(ulie_app_tests
  SOURCES unit/app/doctor_test.cpp
  LINK ulie_cli nlohmann_json::nlohmann_json
  LABELS unit)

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
foreach(command IN ITEMS serve selftest bench)
  ulie_smoke_test(placeholder_${command} EXIT 3 OUTPUT "not implemented yet \\(task T[0-9]+\\)"
    ARGS ${command})
endforeach()

# ulie doctor (T19): text and JSON on any machine (CPU always usable, so exit 0); a forced kernel
# shows up in the report; a malformed force-impl is a usage error.
ulie_smoke_test(doctor_text EXIT 0 OUTPUT "Device cpu: usable.*kernels.*gemm" ARGS doctor)
ulie_smoke_test(doctor_json EXIT 0 JSON OUTPUT "\"devices\".*\"verdict\"" ARGS doctor --json)
ulie_smoke_test(doctor_forced_impl EXIT 0 JSON OUTPUT "\"impl\": \"blocked\"" ENV
  ULIE_FORCE_IMPL=gemm:blocked ARGS doctor --json)
ulie_smoke_test(doctor_bad_force_impl EXIT 2 OUTPUT "unknown op \"matmul\"" ARGS
  --force-impl matmul:x doctor)
ulie_smoke_test(doctor_unsupported_dtype EXIT 3 OUTPUT "dtype bf16 is not supported on cpu" ARGS
  --dtype bf16 doctor)

# ulie generate (T11): usage errors exit 2 before any model is read; a missing folder exits 4.
ulie_smoke_test(generate_needs_model EXIT 2 OUTPUT "--model DIR is required" ARGS
  generate --prompt hi)
ulie_smoke_test(generate_needs_prompt EXIT 2 OUTPUT "--prompt TEXT is required" ARGS
  generate --model "${CMAKE_CURRENT_BINARY_DIR}")
ulie_smoke_test(generate_bad_max_new_tokens EXIT 2 OUTPUT "--max-new-tokens must be" ARGS
  generate --model "${CMAKE_CURRENT_BINARY_DIR}" --prompt hi --max-new-tokens 0)
ulie_smoke_test(generate_missing_model EXIT 4 OUTPUT "config.json" ARGS
  generate --model "${CMAKE_CURRENT_BINARY_DIR}/no-such-model" --prompt hi)
ulie_smoke_test(generate_unsupported_dtype EXIT 3 OUTPUT "f32 only" ARGS
  generate --model "${CMAKE_CURRENT_BINARY_DIR}" --prompt hi --dtype bf16)

# Guard scripts (T05, D27 and D31): scripts/check_vendor_isolation.sh and check_golden_lock.sh
# against planted files in a temporary folder (tests/guards/guard_case.sh). They need bash, so on
# Windows (or with no bash) each case is reported as skipped, not passed.
set(ulie_guard_cases
  vendor_planted_cuda_include_fails
  vendor_planted_hip_include_fails
  vendor_include_in_backends_passes
  vendor_spikes_and_third_party_skipped
  golden_change_without_approval_fails
  golden_change_with_approval_passes
  golden_no_locked_change_passes)
if(NOT WIN32)
  find_program(ULIE_BASH bash)
endif()
foreach(case IN LISTS ulie_guard_cases)
  if(ULIE_BASH)
    add_test(NAME guards.${case}
      COMMAND "${ULIE_BASH}" "${CMAKE_CURRENT_SOURCE_DIR}/guards/guard_case.sh"
              "${PROJECT_SOURCE_DIR}/scripts" ${case})
    set_tests_properties(guards.${case} PROPERTIES LABELS guards)
  else()
    add_test(NAME guards.${case}
      COMMAND "${CMAKE_COMMAND}" -E echo "SKIPPED: guard tests need bash (not run on Windows)")
    set_tests_properties(guards.${case} PROPERTIES LABELS guards SKIP_REGULAR_EXPRESSION "SKIPPED:")
  endif()
endforeach()
