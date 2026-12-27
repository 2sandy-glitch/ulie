# ulie::server: the OpenAI-compatible HTTP API (T17). cpp-httplib is used only in
# http/httplib_server.cpp, behind the HttpServer interface. Design: docs/design/modules/server-api.md.
ulie_add_module(server SOURCES
  http/api_error.cpp
  api_server.cpp
  http/auth.cpp
  text/byte_codec.cpp
  runners/cpu_greedy_runner.cpp
  runners/engine_channel.cpp
  runners/fake_runner.cpp
  generation.cpp
  text/hf_text_codec.cpp
  text/logprob_track.cpp
  http/httplib_server.cpp
  openai/openai_json.cpp
  openai/request_parser.cpp
  runners/serial_engine.cpp
  runners/batch_engine.cpp
  server_metrics.cpp
  text/stop_matcher.cpp
  DEPENDS ulie::core ulie::observability ulie::engine ulie::models_cpu ulie::tokenizer nlohmann_json::nlohmann_json)
target_link_libraries(ulie_server PRIVATE httplib::httplib)
find_package(Threads REQUIRED)
target_link_libraries(ulie_server PUBLIC Threads::Threads)
# Other modules include these headers as "server/<name>.h".
target_include_directories(ulie_server PUBLIC "${PROJECT_SOURCE_DIR}/src")
