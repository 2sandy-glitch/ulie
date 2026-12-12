#ulie::engine_gpu : the engine's model runner on one GPU (T25). Built only with a GPU backend.
ulie_add_module(engine_gpu SOURCES gpu_model_runner.cpp DEPENDS ulie::engine ulie::models_gpu)
    target_include_directories(ulie_engine_gpu PUBLIC "${PROJECT_SOURCE_DIR}/src")
