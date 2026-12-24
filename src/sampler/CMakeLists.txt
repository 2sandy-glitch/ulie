# ulie::sampler (T16): per-request sampling settings, the Philox4x32-10 RNG (D29), the CPU
# sampling chain (mask/bias, temperature, top-k, top-p, min-p, draw), the stop rules and
# log-probabilities (ST4).
# Design: docs/design/modules/sampler.md.
ulie_add_module(sampler SOURCES
  philox.cpp
  sampling_params.cpp
  logit_filters.cpp
  sampler.cpp
  stop_checker.cpp
  token_logprobs.cpp
  DEPENDS ulie::core)
# Other modules include these headers as "sampler/<name>.h".
target_include_directories(ulie_sampler PUBLIC "${PROJECT_SOURCE_DIR}/src")
