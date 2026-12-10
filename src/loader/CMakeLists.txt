# ulie::loader: strict safetensors reader (mmap, sharded index), strict GGUF reader (T41), pickle refusal, SHA-256 integrity
# and pinned-revision manifests (T07). Design: docs/design/modules/loader.md.
ulie_add_module(loader SOURCES
  mapped_file.cpp
  header_handler.cpp
  safetensors_parser.cpp
  pickle_guard.cpp
  strict_json.cpp
  shard_index.cpp
  safetensors_weights.cpp
  gguf_types.cpp
  gguf_metadata.cpp
  gguf_parser.cpp
  gguf_file.cpp
  weight_source.cpp
  sha256.cpp
  file_integrity.cpp
  model_manifest.cpp
  DEPENDS ulie::core)
# nlohmann/json parses the header (SAX), the shard index and manifests. checked_math.h is
# header-only and private to src/core; the loader needs the same overflow checks (ADR-0020).
target_link_libraries(ulie_loader PRIVATE nlohmann_json::nlohmann_json)
target_include_directories(ulie_loader PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
