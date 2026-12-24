# ulie::tokenizer: Tokenizer, StreamingDecoder and ChatTemplate (T09) over the Rust shim
# ulie::tok_shim (cmake/UlieTokShim.cmake). Design: docs/design/modules/tokenizer.md.
ulie_add_module(tokenizer
  SOURCES
    shim_bridge.cpp
    tokenizer.cpp
    token_bytes.cpp
    streaming_decoder.cpp
    chat_template.cpp
  DEPENDS ulie::core)
target_link_libraries(ulie_tokenizer PRIVATE ulie::tok_shim nlohmann_json::nlohmann_json)
