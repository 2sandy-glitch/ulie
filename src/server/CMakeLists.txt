# ulie::server: the OpenAI-compatible HTTP API (T17). cpp-httplib is used only in
# httplib_server.cpp, behind the HttpServer interface. Design: docs/design/modules/server-api.md.
ulie_add_module(server SOURCES
  api_error.cpp
  api_server.cpp
  auth.cpp
  byte_codec.cpp
  cpu_greedy_runner.cpp
  engine_channel.cpp
  fake_runner.cpp
  generation.cpp
  hf_text_codec.cpp
  httplib_server.cpp
  openai_json.cpp
  request_parser.cpp
  serial_engine.cpp
  batch_engine.cpp
  server_metrics.cpp
  stop_matcher.cpp
  DEPENDS ulie::core ulie::observability ulie::engine ulie::models_cpu ulie::tokenizer nlohmann_json::nlohmann_json)
target_link_libraries(ulie_server PRIVATE httplib::httplib)
find_package(Threads REQUIRED)
target_link_libraries(ulie_server PUBLIC Threads::Threads)
# Other modules include these headers as "server/<name>.h".
target_include_directories(ulie_server PUBLIC "${PROJECT_SOURCE_DIR}/src")
