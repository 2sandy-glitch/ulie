// SPDX-License-Identifier: Apache-2.0
// chat_template_fuzz.cpp: libFuzzer target for chat template rendering (minijinja through the
// tokenizer shim).
//
// The first byte picks the mode:
//   even: the rest is a request's messages JSON, rendered with a fixed template that uses the
//         usual chat-template features (loops, conditions, filters, raise_exception);
//   odd:  the rest is a template source (models come from outside too), compiled and rendered
//         with fixed messages.
// Every render runs under small limits, so a template that loops or grows output must stop with
// ResourceExhausted, never hang or run out of memory.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "ulie/chat_template.h"

namespace {

constexpr std::string_view kTemplate = R"({%- for m in messages -%}
{%- if m.role not in ['system', 'user', 'assistant', 'tool'] -%}
{{ raise_exception('bad role: ' ~ m.role) }}
{%- endif -%}
<|{{ m.role }}|>{% if m.content is string %}{{ m.content | trim }}{% else %}{% for p in m.content %}{{ p.text | default('') }}{% endfor %}{% endif %}
{%- if m.tool_calls is defined %}{% for c in m.tool_calls %}[{{ c.function.name }}({{ c.function.arguments | tojson }})]{% endfor %}{% endif %}
{%- endfor -%}
{%- if add_generation_prompt %}<|assistant|>{% endif %})";

constexpr std::string_view kMessages =
    R"([{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},)"
    R"({"role":"assistant","content":"Hello"},{"role":"user","content":"Again"}])";

ulie::tokenizer::ChatRenderOptions small_limits() {
    ulie::tokenizer::ChatRenderOptions o;
    o.limits.max_steps = 20'000;
    o.limits.max_output_bytes = 1U << 16U;
    o.limits.max_time = std::chrono::milliseconds(200);
    o.fixed_now_unix_seconds = 1'765'000'000;
    return o;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size == 0) {
        return 0;
    }
    const std::string_view rest(reinterpret_cast<const char*>(data) + 1, size - 1);
    const ulie::tokenizer::ChatRenderOptions options = small_limits();
    if ((data[0] & 1U) == 0) {
        static const auto fixed = ulie::tokenizer::ChatTemplate::from_source(kTemplate);
        if (!fixed.ok()) {
            __builtin_trap();  // the fixed template must always compile
        }
        const auto out = fixed->render_json(rest, options);
        if (out.ok() && out->size() > options.limits.max_output_bytes) {
            __builtin_trap();
        }
    } else {
        const auto tmpl = ulie::tokenizer::ChatTemplate::from_source(rest);
        if (tmpl.ok()) {
            const auto out = tmpl->render_json(kMessages, options);
            if (out.ok() && out->size() > options.limits.max_output_bytes) {
                __builtin_trap();
            }
        }
    }
    return 0;
}
