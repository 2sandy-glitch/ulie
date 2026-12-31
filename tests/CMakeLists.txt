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
    unit/core/printable_test.cpp
  LINK ulie::core nlohmann_json::nlohmann_json
  LABELS unit)
# checked_math.h is private to src/core; its unit test reaches it directly. The temp folders
# (TempDir) come from the loader test helpers.
target_include_directories(ulie_core_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/core"
                                                   "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader")

ulie_add_gtest(ulie_loader_tests
  SOURCES
    unit/loader/safetensors_parser_test.cpp
    unit/loader/weight_source_test.cpp
    unit/loader/integrity_test.cpp
    unit/loader/gguf_reader_test.cpp
    unit/loader/gguf_seed_corpus_test.cpp
  LINK ulie::loader ulie::tok_shim
  LABELS unit)
# The parser, SHA-256 and test helpers are private to src/loader; the tests reach them directly.
target_include_directories(ulie_loader_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/loader"
                                                     "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader")
target_compile_definitions(ulie_loader_tests PRIVATE "ULIE_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}\"")
# The safe-Rust GGUF parser's own tests (RFC-0004): cargo test on the parser crate. Same cargo and
# environment as the shim build (cmake/UlieTokShim.cmake), its own target dir.
add_test(NAME ulie_gguf_cargo_test
         COMMAND "${CMAKE_COMMAND}" -E env ${_ulie_cargo_env}
                 "${ULIE_CARGO}" test --locked
                 --manifest-path "${PROJECT_SOURCE_DIR}/src/loader/gguf/rust/Cargo.toml"
                 --target-dir "${CMAKE_BINARY_DIR}/cargo-gguf")
set_tests_properties(ulie_gguf_cargo_test PROPERTIES LABELS unit TIMEOUT 600)

# Loads the real Qwen3-0.6B from the Hugging Face cache or ULIE_TEST_MODEL_DIR; skipped with
# download instructions when the model is not on the machine.
ulie_add_gtest(ulie_loader_integration_tests
  SOURCES
    integration/loader/qwen3_load_test.cpp
    integration/loader/gguf_real_file_test.cpp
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
    unit/models/weight_dtype_test.cpp
    unit/models/quantize_q8_test.cpp
    unit/models/int4_config_test.cpp
    unit/models/int4_weights_test.cpp
    unit/models/pack_q4_test.cpp
    unit/models/memory_plan_test.cpp
    unit/models/memory_plan_int4_test.cpp
    unit/models/memory_fit_test.cpp
    unit/models/model_files_test.cpp
    unit/models/gguf_text_test.cpp
  LINK ulie::models nlohmann_json::nlohmann_json
  LABELS unit)
# Config samples live in tests/data/configs; the safetensors builders come from the loader tests, the
# tiny GGUF model from the CPU model tests.
target_include_directories(ulie_models_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader"
                                                     "${CMAKE_CURRENT_SOURCE_DIR}/unit/models"
                                                     "${CMAKE_CURRENT_SOURCE_DIR}/unit/models_cpu"
                                                     "${CMAKE_CURRENT_SOURCE_DIR}/unit/tokenizer"
                                                     "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(ulie_models_tests PRIVATE "ULIE_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}\"")

# Normalises and validates the real Qwen3-0.6B and the tiny random Qwen3, Qwen2.5 and Llama 3.2
# from the Hugging Face cache; each is skipped with download instructions when absent.
ulie_add_gtest(ulie_models_integration_tests
  SOURCES integration/models/real_model_config_test.cpp
  LINK ulie::models
  LABELS integration)

# Real GPTQ and AWQ INT4 checkpoints (T46), skipped like the models above. The weight comparison
# also needs ULIE_TEST_INT4_REFERENCE (tools/int4/README.md).
ulie_add_gtest(ulie_int4_integration_tests
  SOURCES integration/models/int4_checkpoint_test.cpp
  LINK ulie::models nlohmann_json::nlohmann_json
  LABELS integration)
target_include_directories(ulie_int4_integration_tests PRIVATE "${PROJECT_SOURCE_DIR}/src"
                                                               "${PROJECT_SOURCE_DIR}/src/loader")
target_compile_definitions(ulie_int4_integration_tests
  PRIVATE "ULIE_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}\"")

# CPU forward pieces (T11): FP32 weight store, contiguous KV cache, one decoder layer vs a naive
# double loop, greedy generation on a tiny random model.
ulie_add_gtest(ulie_models_cpu_tests
  SOURCES
    unit/models_cpu/weight_store_test.cpp
    unit/models_cpu/contiguous_kv_cache_test.cpp
    unit/models_cpu/decoder_layer_test.cpp
    unit/models_cpu/greedy_generate_test.cpp
    unit/models_cpu/paged_forward_test.cpp
    unit/models_cpu/sample_generate_test.cpp
    unit/models_cpu/out_of_memory_test.cpp
    unit/models_cpu/gguf_model_test.cpp
    unit/models_cpu/gguf_dims_test.cpp
    unit/models_cpu/int4_model_test.cpp
    unit/models_cpu/gguf_twin_test.cpp
    unit/models_cpu/gguf_recipe_test.cpp
    unit/models_cpu/file_pages_test.cpp
    unit/models_cpu/host_memory_fit_test.cpp
  LINK ulie::models_cpu ulie::engine nlohmann_json::nlohmann_json
  LABELS unit)
# The tiny GGUF model (tiny_gguf_util.h) takes its tokens from the tokenizer tests' helper, and
# CapturedLog lives with the ops tests.
target_include_directories(ulie_models_cpu_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader"
  "${CMAKE_CURRENT_SOURCE_DIR}/unit/tokenizer" "${CMAKE_CURRENT_SOURCE_DIR}/unit/ops")

# Engine loop (T15): continuous batching equals each request alone, preemption, stop ids,
# random cancels give back every block and row, the threaded engine (ThreadSanitizer target).
ulie_add_gtest(ulie_engine_tests
  SOURCES
    unit/engine/engine_test.cpp
  LINK ulie::engine ulie::models_cpu
  LABELS unit)
target_include_directories(ulie_engine_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader"
  "${CMAKE_CURRENT_SOURCE_DIR}/unit/models_cpu")

# CPU FP32 forward pass and greedy generation (T11) against the locked goldens (D27): exact greedy
# ids, top-20 and full logits, per-layer activations within tests/golden/tolerances.json. Weights
# come from the Hugging Face cache at the pinned revision; without them each model is skipped.
ulie_add_gtest(ulie_forward_golden_tests
  SOURCES integration/models/golden_forward_test.cpp
  LINK ulie::engine ulie::models_cpu nlohmann_json::nlohmann_json
  LABELS golden integration)
target_compile_definitions(ulie_forward_golden_tests PRIVATE
  ULIE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")

# Real GGUF models on the CPU (T44): the pinned Qwen3-0.6B Q8_0 and Q4_K_M files map to the
# safetensors config and tokenizer.json vocabulary, and their greedy ids equal llama.cpp's on the
# golden prompts (skipped until that golden is locked). Skipped when the files are not cached.
ulie_add_gtest(ulie_gguf_forward_tests
  SOURCES integration/models/gguf_model_forward_test.cpp
  LINK ulie::engine ulie::models_cpu ulie::tokenizer nlohmann_json::nlohmann_json
  LABELS golden integration)
target_compile_definitions(ulie_gguf_forward_tests PRIVATE
  ULIE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden" ULIE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# Mutation self-test (T33): a planted bug in each of five ops (rms_norm, rope, silu_mul, softmax,
# gemm) must fail the golden check that the correct kernels pass. Same weights and skip rule.
ulie_add_gtest(ulie_mutation_self_tests
  SOURCES integration/models/mutation_self_test.cpp
  LINK ulie::engine ulie::models_cpu nlohmann_json::nlohmann_json
  LABELS golden integration)
target_compile_definitions(ulie_mutation_self_tests PRIVATE
  ULIE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")

# Log-probabilities of the engine (ST4) against log_softmax of the golden logits, within the limit
# derived from the locked FP32 logit rule. Same weights and skip rule as the forward goldens.
ulie_add_gtest(ulie_logprob_golden_tests
  SOURCES integration/models/logprob_golden_test.cpp
  LINK ulie::engine ulie::models_cpu nlohmann_json::nlohmann_json
  LABELS golden integration)
target_compile_definitions(ulie_logprob_golden_tests PRIVATE
  ULIE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")

# Batch invariance of the paged CPU forward (T14, D27): the 8 golden prompts of each model run
# together in mixed prefill/decode batches must give every prompt bit-identical logits to running
# it alone. Same weights and skip rule as the forward goldens.
ulie_add_gtest(ulie_batched_forward_tests
  SOURCES integration/models/batched_forward_test.cpp
  LINK ulie::engine ulie::models_cpu nlohmann_json::nlohmann_json
  LABELS golden integration)
target_compile_definitions(ulie_batched_forward_tests PRIVATE
  ULIE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")

# Tokenizer (T09). The unit tests also call the C shim directly (ulie_tok.h) for its error paths.
ulie_add_gtest(ulie_tokenizer_tests
  SOURCES
    unit/tokenizer/tokenizer_test.cpp
    unit/tokenizer/min_tokens_test.cpp
    unit/tokenizer/chat_template_hostile_test.cpp
    unit/tokenizer/chat_template_test.cpp
  LINK ulie::tokenizer ulie::tok_shim nlohmann_json::nlohmann_json
  LABELS unit)
target_include_directories(ulie_tokenizer_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader")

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
    unit/ops/q4_pick_test.cpp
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
    unit/backend_cpu/gemm_q4_test.cpp
    unit/backend_cpu/attention_test.cpp
    unit/backend_cpu/paged_attention_test.cpp
    unit/backend_cpu/paged_kv_int8_test.cpp
    unit/backend_cpu/dispatch_test.cpp
    unit/backend_cpu/cpu_device_test.cpp
    unit/backend_cpu/usable_memory_test.cpp
    unit/backend_cpu/gguf_dequant_test.cpp
  LINK ulie::backend_cpu nlohmann_json::nlohmann_json
  LABELS unit)
# The device-layer test helpers (FakeDevice, CapturedLog) live with the ops tests, the temp folders
# with the loader tests.
target_include_directories(ulie_backend_cpu_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/ops"
                                                          "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader")

# GGUF dequantisation on the CPU (T42, T43) against llama.cpp's reference values, captured by
# tools/gguf/make_dequant_refs.py into tests/golden/gguf-dequant/ and locked by Santhosh (D27).
ulie_add_gtest(ulie_gguf_dequant_golden_tests
  SOURCES integration/backend_cpu/gguf_dequant_golden_test.cpp
  LINK ulie::backend_cpu ulie::loader
  LABELS golden integration)
target_compile_definitions(ulie_gguf_dequant_golden_tests PRIVATE
  ULIE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden" ULIE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# GPU device layer (T19), only in CUDA or HIP builds: the real probe runs on any machine; with no
# driver or no GPU it reports zero devices and a note, never a crash.
# The .cu tests (T20) are CUDA here and HIP in the hip preset.
if(ULIE_BACKEND_CUDA)
  ulie_add_gtest(ulie_backend_gpu_tests
    SOURCES unit/backend_gpu/gpu_probe_test.cpp unit/backend_gpu/gpu_device_test.cpp
            unit/backend_gpu/gpu_blas_loader_test.cpp unit/backend_gpu/gpu_gemm_test.cpp
            unit/backend_gpu/gpu_gemm_w16_test.cpp unit/backend_gpu/gpu_q8_test.cpp
            unit/backend_gpu/gpu_q4_test.cpp
            unit/backend_gpu/gpu_kernels_test.cpp unit/backend_gpu/gpu_paged_attention_test.cpp
            unit/backend_gpu/gpu_sampler_test.cpp unit/backend_gpu/gpu_graph_test.cpp
            unit/backend_gpu/gpu_errors_test.cu
            unit/backend_gpu/gpu_compat_test.cu
    LINK ulie::backend_cuda ulie::backend_cpu ulie::sampler nlohmann_json::nlohmann_json
    LABELS unit)
elseif(ULIE_BACKEND_HIP)
  set_source_files_properties(unit/backend_gpu/gpu_errors_test.cu unit/backend_gpu/gpu_compat_test.cu
    PROPERTIES LANGUAGE HIP)
  ulie_add_gtest(ulie_backend_gpu_tests
    SOURCES unit/backend_gpu/gpu_probe_test.cpp unit/backend_gpu/gpu_device_test.cpp
            unit/backend_gpu/gpu_blas_loader_test.cpp unit/backend_gpu/gpu_gemm_test.cpp
            unit/backend_gpu/gpu_gemm_w16_test.cpp unit/backend_gpu/gpu_q8_test.cpp
            unit/backend_gpu/gpu_q4_test.cpp
            unit/backend_gpu/gpu_kernels_test.cpp unit/backend_gpu/gpu_paged_attention_test.cpp
            unit/backend_gpu/gpu_sampler_test.cpp unit/backend_gpu/gpu_graph_test.cpp
            unit/backend_gpu/gpu_errors_test.cu
            unit/backend_gpu/gpu_compat_test.cu
    LINK ulie::backend_hip ulie::backend_cpu ulie::sampler nlohmann_json::nlohmann_json
    LABELS unit)
endif()
if(TARGET ulie_backend_gpu_tests)
  target_include_directories(ulie_backend_gpu_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/ops")
endif()

# The T25 done-check: the FP32 GPU forward gives the Hugging Face greedy ids of every golden
# prompt except at recorded near-ties, alone and through the engine with the GPU runner. Skips
# without a GPU or the weights.
if(TARGET ulie_engine_gpu)
  # GpuLlamaModel against the CPU model on tiny random checkpoints with every optional tensor.
  ulie_add_gtest(ulie_models_gpu_tests
    SOURCES unit/models_gpu/gpu_llama_model_test.cpp unit/models_gpu/gpu_windowed_engine_test.cpp
            unit/models_gpu/gpu_engine_kv_test.cpp unit/models_gpu/gpu_int4_model_test.cpp
            unit/models_gpu/gpu_memory_plan_test.cpp
    LINK ulie::engine_gpu ulie::models_gpu nlohmann_json::nlohmann_json
    LABELS unit)
  target_include_directories(ulie_models_gpu_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader" "${CMAKE_CURRENT_SOURCE_DIR}/unit/models_cpu")
  ulie_add_gtest(ulie_gpu_golden_tests
    SOURCES integration/models/gpu_golden_forward_test.cpp
            integration/models/gpu_batch_golden_test.cpp
    LINK ulie::engine_gpu ulie::models_gpu nlohmann_json::nlohmann_json
    LABELS golden integration)
  target_compile_definitions(ulie_gpu_golden_tests PRIVATE
    ULIE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
  # Real INT4 checkpoints (T47) against the CPU model, skipped when they are not on this machine.
  ulie_add_gtest(ulie_gpu_int4_tests
    SOURCES integration/models/gpu_int4_forward_test.cpp
    LINK ulie::testkit ulie::models_gpu
    LABELS integration)
  target_compile_definitions(ulie_gpu_int4_tests PRIVATE
    ULIE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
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

# Token-budget step scheduler (T13): unit rules, StepPlan JSON, the fake executor, a seeded
# random-workload property test, and the trace replay against spike S3's oracle (done-check).
ulie_add_gtest(ulie_scheduler_tests
  SOURCES
    unit/scheduler/scheduler_test.cpp
    unit/scheduler/step_plan_test.cpp
    unit/scheduler/fake_executor_test.cpp
    unit/scheduler/scheduler_property_test.cpp
    unit/scheduler/trace_replay_test.cpp
  LINK ulie::scheduler nlohmann_json::nlohmann_json
  LABELS unit)
target_compile_definitions(ulie_scheduler_tests PRIVATE "ULIE_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}\"")

# Sampler (T16): Philox4x32-10 known-answer vectors, SamplingParams checks, each filter vs a
# brute-force reference, seeded determinism and batch-order independence, chi-square goodness of
# fit (seeded, so deterministic), NaN/Inf errors, and the stop rules (ids, max_tokens, stop
# strings with hold-back, Unicode).
ulie_add_gtest(ulie_sampler_tests
  SOURCES
    unit/sampler/philox_test.cpp
    unit/sampler/sampling_params_test.cpp
    unit/sampler/logit_filters_test.cpp
    unit/sampler/sampler_test.cpp
    unit/sampler/stop_checker_test.cpp
    unit/sampler/token_logprobs_test.cpp
  LINK ulie::sampler ulie::backend_cpu
  LABELS unit)

# Server and API (T17): request parsing and limits, JSON and SSE shapes, auth, the serial engine,
# the whole API through real HTTP on an ephemeral 127.0.0.1 port with the fake engine, and
# disconnect cancels with the real engine loop (T33); cached_tokens in the usage object (#157);
# sampled ids that the tokenizer does not have (#178); streamed answers whose body never runs; text
# that is refused before it is tokenized; requests that do not say they are JSON.
ulie_add_gtest(ulie_server_tests
  SOURCES
    unit/server/request_parser_test.cpp
    unit/server/server_parts_test.cpp
    unit/server/serial_engine_test.cpp
    unit/server/batch_engine_test.cpp
    unit/server/http_api_test.cpp
    unit/server/server_metrics_test.cpp
    unit/server/http_disconnect_test.cpp
    unit/server/cached_tokens_usage_test.cpp
    unit/server/http_load_test.cpp
    unit/server/unknown_token_test.cpp
    unit/server/dropped_response_test.cpp
    unit/server/long_text_test.cpp
    unit/server/content_type_test.cpp
  LINK ulie::server httplib::httplib nlohmann_json::nlohmann_json
  LABELS unit)
target_include_directories(ulie_server_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/observability"
  "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader" "${CMAKE_CURRENT_SOURCE_DIR}/unit/models_cpu"
  "${CMAKE_CURRENT_SOURCE_DIR}/unit/tokenizer")
# T33: client disconnect cancels the request; in GPU builds also with the GPU model runner.
if(TARGET ulie_engine_gpu)
  target_link_libraries(ulie_server_tests PRIVATE ulie::engine_gpu ulie::models_gpu)
  target_compile_definitions(ulie_server_tests PRIVATE ULIE_DISCONNECT_TEST_GPU)
endif()

# Metrics registry (T18): Prometheus text passes a strict format check, histograms stay exact
# under concurrent observes (also under ThreadSanitizer), bad names are refused.
ulie_add_gtest(ulie_observability_tests
  SOURCES
    unit/observability/metrics_test.cpp
  LINK ulie::observability
  LABELS unit)
target_include_directories(ulie_observability_tests PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/unit/observability")

# ulie doctor through run_cli (T19): the --json output parses and holds the documented sections.
ulie_add_gtest(ulie_app_tests
  SOURCES unit/app/doctor_test.cpp unit/app/selftest_test.cpp unit/app/bench_test.cpp
          unit/app/exit_code_test.cpp
  LINK ulie_cli ulie::testkit nlohmann_json::nlohmann_json
  LABELS unit)
target_compile_definitions(ulie_app_tests PRIVATE
  ULIE_RESULTS_SCHEMA="${PROJECT_SOURCE_DIR}/src/testkit/results.schema.json"
  ULIE_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")

# The commands on the tiny GGUF model (RFC-0009); its safetensors twin is the oracle.
ulie_add_gtest(ulie_gguf_command_tests
  SOURCES integration/app/model_start_test.cpp integration/app/generate_gguf_test.cpp
          integration/app/serve_gguf_test.cpp integration/app/check_gguf_test.cpp
  LINK ulie_cli ulie::testkit ulie::engine ulie::models_cpu ulie::tokenizer httplib::httplib
       nlohmann_json::nlohmann_json
  LABELS integration)
target_compile_definitions(ulie_gguf_command_tests PRIVATE
  ULIE_RESULTS_SCHEMA="${PROJECT_SOURCE_DIR}/src/testkit/results.schema.json")
target_include_directories(ulie_gguf_command_tests PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader" "${CMAKE_CURRENT_SOURCE_DIR}/unit/models_cpu"
  "${CMAKE_CURRENT_SOURCE_DIR}/unit/ops" "${CMAKE_CURRENT_SOURCE_DIR}/unit/tokenizer")

# The test kit's parts (T28): results file and schema, CPU kernel grid with planted bugs, the
# golden rules with a scripted model; the bench roofline arithmetic (T29).
ulie_add_gtest(ulie_testkit_tests
  SOURCES unit/testkit/testkit_test.cpp unit/testkit/roofline_test.cpp
  LINK ulie::testkit nlohmann_json::nlohmann_json
  LABELS unit)
target_compile_definitions(ulie_testkit_tests PRIVATE
  ULIE_RESULTS_SCHEMA="${PROJECT_SOURCE_DIR}/src/testkit/results.schema.json")

# The quality report tool (T50, tools/quality/): KL divergence against hand-worked values, reference
# files and their refusals, a tiny model against itself, damaged, and with INT8, INT4 and GGUF
# weights.
ulie_add_gtest(ulie_quality_tests
  SOURCES unit/quality/divergence_test.cpp unit/quality/reference_file_test.cpp
          unit/quality/rounded_weights_test.cpp unit/quality/quality_test.cpp
  LINK ulie::quality
  LABELS unit)
target_include_directories(ulie_quality_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader"
  "${CMAKE_CURRENT_SOURCE_DIR}/unit/models_cpu")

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

ulie_smoke_test(version EXIT 0 OUTPUT "^ulie 0\\.2\\.0\n" ARGS --version)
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
# ulie bench (T29): the golden is required (the correctness gate); a missing one exits 4.
ulie_smoke_test(bench_needs_golden EXIT 2 OUTPUT "--golden DIR is required" ARGS bench)
ulie_smoke_test(bench_missing_golden EXIT 4 OUTPUT "no golden manifest" ARGS
  bench --golden "${CMAKE_CURRENT_BINARY_DIR}/no-such-golden")

# ulie serve (T17): usage errors exit 2 before anything binds; a secret as a flag is refused and
# names the env var and the key file flag (FR-A35); a missing model folder exits 4.
ulie_smoke_test(serve_needs_model EXIT 2 OUTPUT "--model DIR is required" ARGS serve)
ulie_smoke_test(serve_api_key_flag_refused EXIT 2 OUTPUT "ULIE_API_KEY or use --api-key-file"
  ARGS serve --api-key abc)
ulie_smoke_test(serve_missing_key_file EXIT 2 OUTPUT "API key file" ARGS
  serve --fake-engine --api-key-file "${CMAKE_CURRENT_BINARY_DIR}/no-such.key")
ulie_smoke_test(serve_missing_model EXIT 4 OUTPUT "config.json" ARGS
  serve --model "${CMAKE_CURRENT_BINARY_DIR}/no-such-model")
# serve runs the same T19 checks as generate before any file is read.
ulie_smoke_test(serve_unsupported_dtype EXIT 3 OUTPUT "dtype bf16 is not supported on cpu" ARGS
  --device cpu serve --model "${CMAKE_CURRENT_BINARY_DIR}" --dtype bf16)
# T25: a device that is not there, or of a backend this build lacks, fails before any file is read.
ulie_smoke_test(serve_missing_device EXIT 3 OUTPUT "--device cuda:9" ARGS
  --device cuda:9 serve --model "${CMAKE_CURRENT_BINARY_DIR}")
ulie_smoke_test(serve_bad_device_spelling EXIT 2 OUTPUT "must be auto, cpu, cuda:N or hip:N" ARGS
  --device gpu0 serve --model "${CMAKE_CURRENT_BINARY_DIR}")
ulie_smoke_test(serve_bad_force_impl EXIT 2 OUTPUT "unknown op \"matmul\"" ARGS
  --force-impl matmul:x serve --model "${CMAKE_CURRENT_BINARY_DIR}")
ulie_smoke_test(print_config_redacts_api_key EXIT 0 JSON OUTPUT "\"api-key\": {[^}]*<redacted>"
  ENV ULIE_API_KEY=very-secret ARGS --print-config)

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
# T28: selftest runs the kernel grid on every device; bad flags and missing goldens fail clearly.
ulie_smoke_test(selftest_quick EXIT 0 OUTPUT "PASS cpu  kernel\\.gemm.*selftest quick: [0-9]+ passed, 0 failed" ARGS selftest)
ulie_smoke_test(selftest_bad_suite EXIT 2 OUTPUT "--suite must be quick or full" ARGS selftest --suite huge)
ulie_smoke_test(selftest_missing_golden EXIT 4 OUTPUT "no golden manifest" ARGS
  selftest --golden "${CMAKE_CURRENT_BINARY_DIR}/no-such-golden")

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
# #192: generate has the CPU path only. A named GPU is refused before any file is read, whether it comes
# from the flag or the environment; cpu and auto go on (here to the missing model folder).
ulie_smoke_test(generate_refuses_cuda EXIT 3 OUTPUT "--device cuda:0: this command runs on the CPU only" ARGS
  --device cuda:0 generate --model "${CMAKE_CURRENT_BINARY_DIR}" --prompt hi)
ulie_smoke_test(generate_refuses_hip EXIT 3 OUTPUT "--device hip:3: this command runs on the CPU only" ARGS
  --device hip:3 generate --model "${CMAKE_CURRENT_BINARY_DIR}" --prompt hi)
ulie_smoke_test(generate_refuses_device_from_env EXIT 3
  OUTPUT "--device cuda:0: this command runs on the CPU only" ENV ULIE_DEVICE=cuda:0 ARGS
  generate --model "${CMAKE_CURRENT_BINARY_DIR}" --prompt hi)
foreach(ulie_device cpu auto)
  ulie_smoke_test(generate_device_${ulie_device} EXIT 4 OUTPUT "config.json" ARGS
    --device ${ulie_device} generate --model "${CMAKE_CURRENT_BINARY_DIR}/no-such-model" --prompt hi)
endforeach()

# ulie generate sampling flags (T16): range errors exit 2 before any model is read.
ulie_smoke_test(generate_bad_temperature EXIT 2 OUTPUT "temperature = 3\\.0+ is out of range" ARGS
  generate --model "${CMAKE_CURRENT_BINARY_DIR}" --prompt hi --temperature 3)
ulie_smoke_test(generate_bad_top_p EXIT 2 OUTPUT "top_p = 0\\.0+ is out of range" ARGS
  generate --model "${CMAKE_CURRENT_BINARY_DIR}" --prompt hi --top-p 0)
string(REPEAT "x" 300 ulie_long_stop)
ulie_smoke_test(generate_long_stop EXIT 2 OUTPUT "stop = a string of 300 bytes" ARGS
  generate --model "${CMAKE_CURRENT_BINARY_DIR}" --prompt hi --stop ${ulie_long_stop})

# Same seed twice gives the same text; a new seed differs; temperature 0 ignores the seed and the
# filters (greedy). Runs the tiny random Qwen3 from the Hugging Face cache at the pinned golden
# revision (tools/golden/models.json); skipped when it is not downloaded.
file(READ "${PROJECT_SOURCE_DIR}/tools/golden/models.json" ulie_golden_models)
string(JSON ulie_model_count LENGTH "${ulie_golden_models}" models)
math(EXPR ulie_model_last "${ulie_model_count} - 1")
foreach(i RANGE ${ulie_model_last})
  string(JSON slug GET "${ulie_golden_models}" models ${i} slug)
  if(slug STREQUAL "tiny-qwen3")
    string(JSON ulie_tiny_repo GET "${ulie_golden_models}" models ${i} repo)
    string(JSON ulie_tiny_rev GET "${ulie_golden_models}" models ${i} revision)
  endif()
endforeach()
string(REPLACE "/" "--" ulie_tiny_folder "models--${ulie_tiny_repo}")
function(ulie_generate_repeat_test name expect args_a args_b)
  add_test(NAME smoke.${name}
    COMMAND ${CMAKE_COMMAND} -DULIE=$<TARGET_FILE:ulie> -DHUB_FOLDER=${ulie_tiny_folder}
            -DREVISION=${ulie_tiny_rev} "-DARGS_A=${args_a}" "-DARGS_B=${args_b}"
            -DEXPECT=${expect} -P "${CMAKE_CURRENT_SOURCE_DIR}/smoke/generate_repeat.cmake")
  set_tests_properties(smoke.${name} PROPERTIES LABELS "smoke;integration"
    SKIP_REGULAR_EXPRESSION "SKIPPED:")
endfunction()
set(ulie_gen_common "--prompt|The capital of France is|--max-new-tokens|16")
ulie_generate_repeat_test(generate_same_seed_same_text SAME
  "${ulie_gen_common}|--temperature|0.8|--seed|42"
  "${ulie_gen_common}|--temperature|0.8|--seed|42")
ulie_generate_repeat_test(generate_new_seed_new_text DIFFERENT
  "${ulie_gen_common}|--temperature|0.8|--seed|42|--ignore-eos"
  "${ulie_gen_common}|--temperature|0.8|--seed|43|--ignore-eos")
ulie_generate_repeat_test(generate_temperature_zero_is_greedy SAME
  "${ulie_gen_common}"
  "${ulie_gen_common}|--temperature|0|--seed|7|--top-k|3|--top-p|0.5")

# The quality report tool (T50) from the text to the JSON: refusals, a model against itself, INT8.
add_test(NAME smoke.quality_run
  COMMAND ${CMAKE_COMMAND} -DQUALITY=$<TARGET_FILE:ulie-quality> -DHUB_FOLDER=${ulie_tiny_folder}
          -DREVISION=${ulie_tiny_rev} "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/quality_run"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/smoke/quality_run.cmake")
set_tests_properties(smoke.quality_run PROPERTIES LABELS "smoke;integration"
  SKIP_REGULAR_EXPRESSION "SKIPPED:")

# Official openai Python SDK test (T17, FR-A02) against `ulie serve --fake-engine` on a free port.
# Label sdk. Skipped (not passed) when uv or Python 3.12 is missing; see tools/sdk-test/README.md.
add_test(NAME sdk.openai_fake
  COMMAND ${CMAKE_COMMAND} -DULIE=$<TARGET_FILE:ulie> "-DSDK_DIR=${PROJECT_SOURCE_DIR}/tools/sdk-test"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/sdk/run_sdk.cmake")
set_tests_properties(sdk.openai_fake PROPERTIES LABELS sdk SKIP_REGULAR_EXPRESSION "SKIPPED:"
  TIMEOUT 300)
# The same against the real tiny random Qwen3 on the CPU path (the T11 engine behind the server).
if(DEFINED ENV{HF_HUB_CACHE})
  set(ulie_hf_hub "$ENV{HF_HUB_CACHE}")
elseif(DEFINED ENV{HF_HOME})
  set(ulie_hf_hub "$ENV{HF_HOME}/hub")
else()
  set(ulie_hf_hub "$ENV{HOME}/.cache/huggingface/hub")
endif()
add_test(NAME sdk.openai_tiny_qwen3
  COMMAND ${CMAKE_COMMAND} -DULIE=$<TARGET_FILE:ulie> "-DSDK_DIR=${PROJECT_SOURCE_DIR}/tools/sdk-test"
          "-DMODEL_GLOB=${ulie_hf_hub}/models--trl-internal-testing--tiny-Qwen3ForCausalLM/snapshots/*"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/sdk/run_sdk.cmake")
set_tests_properties(sdk.openai_tiny_qwen3 PROPERTIES LABELS sdk SKIP_REGULAR_EXPRESSION "SKIPPED:"
  TIMEOUT 600)
# The same with the tiny GGUF model (RFC-0009), which the test before it writes.
add_executable(ulie_write_tiny_gguf sdk/write_tiny_gguf.cpp)
target_link_libraries(ulie_write_tiny_gguf PRIVATE ulie::core GTest::gtest
  nlohmann_json::nlohmann_json)
target_include_directories(ulie_write_tiny_gguf PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit/loader"
  "${CMAKE_CURRENT_SOURCE_DIR}/unit/models_cpu" "${CMAKE_CURRENT_SOURCE_DIR}/unit/tokenizer")
ulie_set_warnings(ulie_write_tiny_gguf)
ulie_enable_sanitizers(ulie_write_tiny_gguf)
add_test(NAME sdk.write_tiny_gguf
  COMMAND ulie_write_tiny_gguf "${CMAKE_CURRENT_BINARY_DIR}/tiny-gguf")
set_tests_properties(sdk.write_tiny_gguf PROPERTIES LABELS sdk FIXTURES_SETUP tiny_gguf)
add_test(NAME sdk.openai_tiny_gguf
  COMMAND ${CMAKE_COMMAND} -DULIE=$<TARGET_FILE:ulie> "-DSDK_DIR=${PROJECT_SOURCE_DIR}/tools/sdk-test"
          "-DMODEL_GLOB=${CMAKE_CURRENT_BINARY_DIR}/tiny-gguf/tiny.gguf"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/sdk/run_sdk.cmake")
set_tests_properties(sdk.openai_tiny_gguf PROPERTIES LABELS sdk SKIP_REGULAR_EXPRESSION "SKIPPED:"
  TIMEOUT 600 FIXTURES_REQUIRED tiny_gguf ENVIRONMENT "ULIE_KV_CACHE_MIB=64")
# T25: the same with the model on the first GPU (`--device cuda:0` / `hip:0`), GPU builds only.
if(TARGET ulie_engine_gpu)
  if(ULIE_BACKEND_HIP)
    set(ulie_sdk_device hip:0)
  else()
    set(ulie_sdk_device cuda:0)
  endif()
  add_test(NAME sdk.openai_tiny_qwen3_gpu
    COMMAND ${CMAKE_COMMAND} -DULIE=$<TARGET_FILE:ulie> "-DSDK_DIR=${PROJECT_SOURCE_DIR}/tools/sdk-test"
            "-DMODEL_GLOB=${ulie_hf_hub}/models--trl-internal-testing--tiny-Qwen3ForCausalLM/snapshots/*"
            "-DDEVICE=${ulie_sdk_device}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/sdk/run_sdk.cmake")
  set_tests_properties(sdk.openai_tiny_qwen3_gpu PROPERTIES LABELS sdk
    SKIP_REGULAR_EXPRESSION "SKIPPED:" TIMEOUT 600)
endif()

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
# Warp rules for GPU sources (D31, T22): no warpSize, raw shuffles/ballots or 32-lane masks outside
# gpu_compat.h and vendor.h.
if(ULIE_BASH)
  add_test(NAME guards.gpu_kernel_rules
    COMMAND "${ULIE_BASH}" "${PROJECT_SOURCE_DIR}/scripts/check_gpu_kernel_rules.sh"
            "${PROJECT_SOURCE_DIR}")
  set_tests_properties(guards.gpu_kernel_rules PROPERTIES LABELS guards)
endif()

# GPU resource report parser (T26): scripts/gpu_resource_report.py on saved compiler output in
# tests/tools/fixtures/. Needs python3, else it is reported as skipped, not passed.
find_program(ULIE_PYTHON3 NAMES python3 python)
if(ULIE_PYTHON3)
  add_test(NAME tools.gpu_resource_report
    COMMAND "${ULIE_PYTHON3}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/gpu_resource_report_test.py")
  set_tests_properties(tools.gpu_resource_report PROPERTIES LABELS guards)
else()
  add_test(NAME tools.gpu_resource_report
    COMMAND "${CMAKE_COMMAND}" -E echo "SKIPPED: the GPU resource report test needs python3")
  set_tests_properties(tools.gpu_resource_report PROPERTIES LABELS guards
    SKIP_REGULAR_EXPRESSION "SKIPPED:")
endif()

# The task scores of T50 (tools/quality/tasks/): problems and readers, the sandbox for generated code,
# the tool. Without Docker and the pinned image the sandbox test is reported as skipped, not passed.
foreach(name IN ITEMS task_problems task_sandbox task_scores)
  if(ULIE_PYTHON3)
    add_test(NAME tools.${name}
      COMMAND "${ULIE_PYTHON3}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/${name}_test.py")
  else()
    add_test(NAME tools.${name}
      COMMAND "${CMAKE_COMMAND}" -E echo "SKIPPED: the task score tests need python3")
  endif()
  set_tests_properties(tools.${name} PROPERTIES LABELS unit TIMEOUT 600
    SKIP_REGULAR_EXPRESSION "SKIPPED:")
endforeach()
set_tests_properties(tools.task_sandbox PROPERTIES LABELS "integration;slow")
