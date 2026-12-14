# ulie::loader: strict safetensors reader (mmap, sharded index), strict GGUF reader (T41), pickle refusal, SHA-256 integrity
# and pinned-revision manifests (T07). Design: docs/design/modules/loader.md.
ulie_add_module(loader SOURCES
  common/mapped_file.cpp
  common/header_handler.cpp
  safetensors/safetensors_parser.cpp
  integrity/pickle_guard.cpp
  common/strict_json.cpp
  safetensors/shard_index.cpp
  safetensors/safetensors_weights.cpp
  gguf/gguf_types.cpp
  gguf/gguf_metadata.cpp
  gguf/gguf_parser.cpp
  gguf/gguf_file.cpp
  common/weight_source.cpp
  integrity/sha256.cpp
  integrity/file_integrity.cpp
  integrity/model_manifest.cpp
  DEPENDS ulie::core)
# nlohmann/json parses the header (SAX), the shard index and manifests. checked_math.h is
# header-only and private to src/core; the loader needs the same overflow checks (ADR-0020).
target_link_libraries(ulie_loader PRIVATE nlohmann_json::nlohmann_json)
target_include_directories(ulie_loader PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
