# libFuzzer targets, built only with -DULIE_BUILD_FUZZERS=ON and Clang (cmake/UlieFuzzing.cmake).
# Run: build/<dir>/tests/fuzz/safetensors_fuzz tests/fuzz/corpus/safetensors -max_total_time=60
# (copy the corpus folder first if new inputs should not be written into the repo).

add_executable(safetensors_fuzz safetensors_fuzz.cpp)
target_link_libraries(safetensors_fuzz PRIVATE ulie::loader)
target_include_directories(safetensors_fuzz PRIVATE "${PROJECT_SOURCE_DIR}/src/loader")
target_link_options(safetensors_fuzz PRIVATE -fsanitize=fuzzer)
ulie_set_warnings(safetensors_fuzz)

# KV cache operations (T12): the same driver as tests/unit/kv_cache/kv_property_test.cpp.
# Run: build/<dir>/tests/fuzz/kv_ops_fuzz -max_total_time=60
add_executable(kv_ops_fuzz kv_ops_fuzz.cpp)
target_link_libraries(kv_ops_fuzz PRIVATE ulie::kv_cache)
target_include_directories(kv_ops_fuzz PRIVATE "${PROJECT_SOURCE_DIR}/tests/unit/kv_cache")
target_link_options(kv_ops_fuzz PRIVATE -fsanitize=fuzzer)
ulie_set_warnings(kv_ops_fuzz)

# Model config readers (config.json, generation_config.json; T32).
# Run: build/<dir>/tests/fuzz/model_config_fuzz tests/fuzz/corpus/model_config -max_total_time=60
add_executable(model_config_fuzz model_config_fuzz.cpp)
target_link_libraries(model_config_fuzz PRIVATE ulie::models)
target_link_options(model_config_fuzz PRIVATE -fsanitize=fuzzer)
ulie_set_warnings(model_config_fuzz)

# Request bodies of /v1/chat/completions and /v1/completions (T32).
# Run: build/<dir>/tests/fuzz/request_json_fuzz tests/fuzz/corpus/request_json -max_total_time=60
add_executable(request_json_fuzz request_json_fuzz.cpp)
target_link_libraries(request_json_fuzz PRIVATE ulie::server nlohmann_json::nlohmann_json)
target_include_directories(request_json_fuzz PRIVATE "${PROJECT_SOURCE_DIR}/src/server")
target_link_options(request_json_fuzz PRIVATE -fsanitize=fuzzer)
ulie_set_warnings(request_json_fuzz)

# Chat templates: request messages against a fixed template, and template sources (T32).
# Run: build/<dir>/tests/fuzz/chat_template_fuzz tests/fuzz/corpus/chat_template -max_total_time=60
add_executable(chat_template_fuzz chat_template_fuzz.cpp)
target_link_libraries(chat_template_fuzz PRIVATE ulie::tokenizer)
target_link_options(chat_template_fuzz PRIVATE -fsanitize=fuzzer)
ulie_set_warnings(chat_template_fuzz)

# GGUF files (T41): header, metadata, tensor index and data-section rules.
# Run: build/<dir>/tests/fuzz/gguf_fuzz tests/fuzz/corpus/gguf -dict=tests/fuzz/gguf.dict
add_executable(gguf_fuzz gguf_fuzz.cpp)
target_link_libraries(gguf_fuzz PRIVATE ulie::loader)
target_include_directories(gguf_fuzz PRIVATE "${PROJECT_SOURCE_DIR}/src/loader")
target_link_options(gguf_fuzz PRIVATE -fsanitize=fuzzer)
ulie_set_warnings(gguf_fuzz)

# Differential: every input to the C++ and the safe-Rust GGUF parsers (RFC-0004); they must agree
# on error code, message and tables. Seed it with the gguf corpus.
# Run: build/<dir>/tests/fuzz/gguf_diff_fuzz tests/fuzz/corpus/gguf -dict=tests/fuzz/gguf.dict
add_executable(gguf_diff_fuzz gguf_diff_fuzz.cpp)
target_link_libraries(gguf_diff_fuzz PRIVATE ulie::loader ulie::tok_shim)
target_include_directories(gguf_diff_fuzz PRIVATE "${PROJECT_SOURCE_DIR}/src/loader"
                                                  "${PROJECT_SOURCE_DIR}/tests/unit/loader")
target_link_options(gguf_diff_fuzz PRIVATE -fsanitize=fuzzer)
ulie_set_warnings(gguf_diff_fuzz)

# GGUF models behind the parser (RFC-0009): config, token list, stop ids, weights and one step of a
# small file that the input changes. The same driver as tests/unit/models_cpu/gguf_recipe_test.cpp.
# Run: build/<dir>/tests/fuzz/gguf_model_fuzz -max_total_time=60
add_executable(gguf_model_fuzz gguf_model_fuzz.cpp)
target_link_libraries(gguf_model_fuzz PRIVATE ulie::models_cpu)
target_include_directories(gguf_model_fuzz PRIVATE "${PROJECT_SOURCE_DIR}/tests/unit/loader"
                                                   "${PROJECT_SOURCE_DIR}/tests/unit/models_cpu")
target_link_options(gguf_model_fuzz PRIVATE -fsanitize=fuzzer)
ulie_set_warnings(gguf_model_fuzz)
