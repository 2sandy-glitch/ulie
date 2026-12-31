// SPDX-License-Identifier: Apache-2.0
//! Chat template functions of the C API, on minijinja (dependency pending RFC-0001).
//!
//! The environment copies what transformers sets up for `apply_chat_template`: trim_blocks and
//! lstrip_blocks on, no auto-escaping, loop controls, Python string and dict methods
//! (minijinja-contrib pycompat), `raise_exception`, `strftime_now` and a `tojson` that matches
//! `json.dumps`. Every render has three limits (ADR-0020): fuel (steps, which in minijinja 3 also
//! bounds allocations), output bytes and wall time (`budget.rs`). The source comes from a model
//! folder and is not trusted: `template_source.rs` refuses one that would overflow the stack of the
//! compiler, `measure.rs` stops values that would overflow it later.

use std::collections::BTreeMap;
use std::ffi::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use std::time::{Duration, Instant};

use minijinja::machinery::{self, CompiledTemplate, Instructions, TemplateConfig};
use minijinja::value::ValueKind;
use minijinja::{AutoEscape, Environment, Error, ErrorKind, Output, State, Value};

use crate::budget::{self, Hit};
use crate::{
    clock, give_string, guard, measure, out_arg, pyjson, template_source, utf8_arg, ShimError,
    ShimResult, Status, UlieTokString, ERR_INVALID_ARGUMENT, ERR_LIMIT_OUTPUT, ERR_LIMIT_STEPS,
    ERR_LIMIT_TIME, ERR_PARSE, ERR_TEMPLATE,
};

const TEMPLATE_NAME: &str = "chat_template";

/// Opaque handle behind `UlieChatTemplate*`: the compiled template with the checks of `measure`,
/// and the environment it runs in. Immutable: each render works on a copy of the environment, so
/// the limits of one render never reach another.
pub struct UlieChatTemplate {
    env: Environment<'static>,
    code: Instructions<'static>,
    blocks: BTreeMap<&'static str, Instructions<'static>>,
    // The fields above borrow from it. Fields drop in this order, so it goes last.
    _source: Source,
}

/// The template text, at an address that stays the same while the handle moves.
struct Source(*mut str);

// SAFETY: a string that is never changed, with one owner.
unsafe impl Send for Source {}
// SAFETY: as above.
unsafe impl Sync for Source {}

impl Source {
    fn new(text: String) -> Self {
        Source(Box::into_raw(text.into_boxed_str()))
    }

    /// SAFETY: the caller drops everything made from the result before `self`.
    unsafe fn text(&self) -> &'static str {
        unsafe { &*self.0 }
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        // SAFETY: made by Box::into_raw in `new`, freed once.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

#[repr(C)]
pub struct UlieChatRenderLimits {
    pub max_steps: u64,
    pub max_output_bytes: u64,
    pub max_millis: u64,
}

/// Prints values the way Python's `str()` does in Jinja: True / False / None and Python float
/// repr ("1.0", "1e-05"). minijinja would print true / false / none / 1.0.
fn python_formatter(out: &mut Output, state: &mut State, value: &Value) -> Result<(), Error> {
    if let Some(text) = value.as_str() {
        budget::count_printed(text.len())?;
        return minijinja::escape_formatter(out, state, value);
    }
    let text = match value.kind() {
        ValueKind::Bool => Some(if value.is_true() { "True" } else { "False" }.to_string()),
        ValueKind::None => Some("None".to_string()),
        ValueKind::Number if !value.is_integer() => f64::try_from(value.clone()).ok().map(|f| {
            if f.is_nan() {
                "nan".to_string()
            } else if f.is_infinite() {
                if f > 0.0 { "inf" } else { "-inf" }.to_string()
            } else {
                pyjson::py_float_repr(f)
            }
        }),
        // Printed into a text of its own first, which stops at the limits.
        _ if value.as_object().is_some() && matches!(state.auto_escape(), AutoEscape::None) => {
            let mut text = budget::Text::new(state);
            text.print(format_args!("{value}"))?;
            Some(text.into_string())
        }
        _ => None,
    };
    match text {
        Some(text) => {
            budget::count_printed(text.len())?;
            std::fmt::Write::write_str(out, &text).map_err(|_| Error::from(ErrorKind::WriteFailure))
        }
        // An integer, or undefined.
        None => {
            budget::count_printed(8)?;
            minijinja::escape_formatter(out, state, value)
        }
    }
}

/// transformers adds a `{% generation %}...{% endgeneration %}` tag (its AssistantTracker
/// extension) that renders its body unchanged and only records where assistant text is. minijinja
/// has no such tag, so it becomes `{% if true %}...{% endif %}`, keeping the `-` / `+`
/// whitespace markers, which renders the same text. Tags inside `{% raw %}` are rewritten too; no
/// known chat template puts them there.
fn rewrite_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("{%") {
        out.push_str(&rest[..start]);
        let tag = &rest[start..];
        let mut i = 2;
        let bytes = tag.as_bytes();
        if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
            i += 1;
        }
        let open_end = i;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let word_start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let word = &tag[word_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let close_start = i;
        if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
            i += 1;
        }
        let replacement = match word {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        match replacement {
            Some(new_word) if tag[i..].starts_with("%}") => {
                out.push_str(&tag[..open_end]);
                out.push(' ');
                out.push_str(new_word);
                out.push(' ');
                out.push_str(&tag[close_start..i + 2]);
                rest = &tag[i + 2..];
            }
            _ => {
                out.push_str("{%");
                rest = &tag[2..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Jinja2's `iterable`: can Python's `iter()` walk it? minijinja also says yes to none.
fn is_iterable(value: &Value) -> bool {
    match value.kind() {
        ValueKind::Undefined | ValueKind::String | ValueKind::Seq | ValueKind::Iterable => true,
        ValueKind::Map => !value.as_object().is_some_and(measure::is_namespace),
        _ => false,
    }
}

fn environment() -> Result<Environment<'static>, Error> {
    let mut env = Environment::new();
    let syntax = env.syntax().to_builder().trim_blocks(true).lstrip_blocks(true).build()?;
    env.set_syntax(syntax);
    env.set_auto_escape_callback(|_| AutoEscape::None);
    env.set_formatter(python_formatter);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter("tojson", pyjson::tojson);
    env.add_test("iterable", is_iterable);
    env.add_function("raise_exception", |message: String| -> Result<Value, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, format!("raise_exception: {message}")))
    });
    // Prints every variable, whatever its size; Jinja2 has it only as an extension.
    env.remove_global("debug");
    measure::add_to(&mut env);
    Ok(env)
}

/// Compiles once, when the model loads: a broken template fails there and not on a request.
fn compile(source: &str) -> ShimResult<UlieChatTemplate> {
    let refuse =
        |why: String| ShimError::new(ERR_PARSE, format!("chat template does not compile: {why}"));
    let env = environment().map_err(|e| refuse(describe(&e)))?;
    if let Some(why) = template_source::check(source, env.syntax()) {
        return Err(refuse(why));
    }
    let config = TemplateConfig {
        syntax_config: env.syntax().clone(),
        default_auto_escape: Arc::new(|_: &str| AutoEscape::None),
    };
    let source = Source::new(rewrite_generation_tags(source));
    // SAFETY: all that borrows from the text is local and made after `source`, so it drops first;
    // in the handle, the order of the fields does the same.
    let text = unsafe { source.text() };
    let compiled =
        CompiledTemplate::new(TEMPLATE_NAME, text, &config).map_err(|e| refuse(describe(&e)))?;
    let code = measure::instrument(&compiled.instructions);
    let blocks = compiled.blocks.iter().map(|(k, v)| (*k, measure::instrument(v))).collect();
    Ok(UlieChatTemplate { env, code, blocks, _source: source })
}

fn describe(err: &Error) -> String {
    let mut text = err.to_string();
    let mut source = std::error::Error::source(err);
    while let Some(inner) = source {
        text.push_str(": ");
        text.push_str(&inner.to_string());
        source = inner.source();
    }
    text
}

#[no_mangle]
pub extern "C" fn ulie_chat_template_create(
    source: *const c_char,
    len: usize,
    out: *mut *mut UlieChatTemplate,
) -> Status {
    guard(|| {
        let out = out_arg(out, "out")?;
        *out = std::ptr::null_mut();
        let source = utf8_arg(source, len, "template source")?;
        *out = Box::into_raw(Box::new(compile(source)?));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ulie_chat_template_free(tmpl: *mut UlieChatTemplate) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !tmpl.is_null() {
            // SAFETY: a handle from ulie_chat_template_create, freed once (C API contract).
            drop(unsafe { Box::from_raw(tmpl) });
        }
    }));
}

fn render(
    tmpl: &UlieChatTemplate,
    context_json: &str,
    limits: &UlieChatRenderLimits,
    now: i64,
) -> ShimResult<String> {
    if limits.max_steps == 0 || limits.max_output_bytes == 0 || limits.max_millis == 0 {
        return Err(ShimError::new(ERR_INVALID_ARGUMENT, "every render limit must be > 0"));
    }
    let context: Value = serde_json::from_str(context_json).map_err(|e| {
        ShimError::new(ERR_INVALID_ARGUMENT, format!("render context is not valid JSON: {e}"))
    })?;
    if context.kind() != minijinja::value::ValueKind::Map {
        return Err(ShimError::new(ERR_INVALID_ARGUMENT, "render context must be a JSON object"));
    }
    let started = Instant::now();
    let deadline = started.checked_add(Duration::from_millis(limits.max_millis));
    // Room for every list a normal template makes from the messages, and a bound for the rest.
    let max_items = measure::MIN_MAX_ITEMS.max(context_json.len() as u64);
    budget::start(deadline, limits.max_output_bytes, max_items);
    let mut env = tmpl.env.clone();
    env.set_fuel(Some(limits.max_steps));
    env.add_function("strftime_now", move |format: String| {
        clock::strftime(clock::now_seconds(now), &format)
    });
    // A panic skips it; then the next render on this thread does it.
    measure::forget();
    let mut text = String::new();
    let result = machinery::eval(
        &env,
        &tmpl.code,
        context,
        &tmpl.blocks,
        &mut machinery::make_string_output(&mut text),
        AutoEscape::None,
    )
    .map(|_| ());
    measure::forget();
    let limit = |code, what: String| Err(ShimError::new(code, format!("chat template {what}")));
    let hit = match &result {
        Err(err) if err.kind() == ErrorKind::OutOfFuel => Some(Hit::Steps),
        Err(_) => budget::hit(),
        Ok(()) if text.len() as u64 > limits.max_output_bytes => Some(Hit::Output),
        Ok(()) if started.elapsed() > Duration::from_millis(limits.max_millis) => Some(Hit::Time),
        Ok(()) => None,
    };
    match hit {
        Some(Hit::Steps) => {
            limit(ERR_LIMIT_STEPS, format!("render passed the step limit of {}", limits.max_steps))
        }
        Some(Hit::Output) => limit(
            ERR_LIMIT_OUTPUT,
            format!("output passed the limit of {} bytes", limits.max_output_bytes),
        ),
        Some(Hit::Time) => limit(
            ERR_LIMIT_TIME,
            format!("render passed the time limit of {} ms", limits.max_millis),
        ),
        Some(Hit::Size) => {
            limit(ERR_LIMIT_STEPS, format!("made a list or dict with more than {max_items} items"))
        }
        Some(Hit::Depth) => limit(
            ERR_LIMIT_STEPS,
            format!("made a list or dict nested more than {} levels deep", measure::MAX_DEPTH),
        ),
        None => match result {
            Ok(()) => Ok(text),
            Err(err) => Err(ShimError::new(
                ERR_TEMPLATE,
                format!("chat template error: {}", describe(&err)),
            )),
        },
    }
}

#[no_mangle]
pub extern "C" fn ulie_chat_template_render(
    tmpl: *const UlieChatTemplate,
    context_json: *const c_char,
    context_len: usize,
    limits: *const UlieChatRenderLimits,
    now_unix_seconds: i64,
    out: *mut UlieTokString,
) -> Status {
    guard(|| {
        let out = out_arg(out, "out")?;
        // SAFETY: NULL or live handles / structs owned by the caller (C API contract).
        let tmpl = unsafe { tmpl.as_ref() }
            .ok_or_else(|| ShimError::new(ERR_INVALID_ARGUMENT, "template is NULL"))?;
        let limits = unsafe { limits.as_ref() }
            .ok_or_else(|| ShimError::new(ERR_INVALID_ARGUMENT, "limits is NULL"))?;
        let context = utf8_arg(context_json, context_len, "context")?;
        let text = render(tmpl, context, limits, now_unix_seconds)?;
        give_string(out, text);
        Ok(())
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{compile, rewrite_generation_tags, UlieChatRenderLimits};
    use crate::{ShimResult, ERR_LIMIT_OUTPUT, ERR_LIMIT_TIME};

    const LIMITS: UlieChatRenderLimits =
        UlieChatRenderLimits { max_steps: 2_000_000, max_output_bytes: 8 << 20, max_millis: 5000 };

    pub fn render_with(source: &str, context: &str) -> ShimResult<String> {
        super::render(&compile(source)?, context, &LIMITS, 0)
    }

    /// For tests that count steps: a minute, so that a busy machine changes nothing.
    pub fn render_slowly(source: &str) -> ShimResult<String> {
        let limits = UlieChatRenderLimits { max_millis: 60_000, ..LIMITS };
        super::render(&compile(source)?, "{}", &limits, 0)
    }

    pub fn render(source: &str) -> ShimResult<String> {
        render_with(source, "{}")
    }

    #[test]
    fn a_handle_serves_many_threads_with_their_own_limits() {
        let tmpl = compile("{{ 'x' * n }}{{ strftime_now('%Y') }}").ok().unwrap();
        std::thread::scope(|scope| {
            for n in 0..8 {
                let tmpl = &tmpl;
                scope.spawn(move || {
                    let limits = UlieChatRenderLimits { max_output_bytes: 8, ..LIMITS };
                    for _ in 0..200 {
                        let out = super::render(tmpl, &format!("{{\"n\": {n}}}"), &limits, 0);
                        match out {
                            Ok(text) => assert_eq!(text, "x".repeat(n) + "1970"),
                            Err(err) => assert!(n > 4 && err.code == ERR_LIMIT_OUTPUT),
                        }
                    }
                });
            }
        });
    }

    /// Text that is captured and never put out counts too, or it could fill the memory.
    #[test]
    fn captured_text_has_a_bound() {
        let limits = UlieChatRenderLimits { max_output_bytes: 1000, max_steps: 1 << 50, ..LIMITS };
        let source =
            "{% set x %}{% for i in range(100000) %}0123456789012345{% endfor %}{% endset %}";
        let err = super::render(&compile(source).ok().unwrap(), "{}", &limits, 0).unwrap_err();
        assert_eq!(err.code, ERR_LIMIT_OUTPUT, "{}", err.message);
    }

    /// A loop that prints nothing, with steps to spare.
    #[test]
    fn the_deadline_holds_without_output() {
        let limits = UlieChatRenderLimits { max_steps: 1 << 50, max_millis: 50, ..LIMITS };
        let started = std::time::Instant::now();
        for body in
            ["{% set y = x|tojson %}", "{% if x == x %}{% endif %}", "{% if 0 in x %}{% endif %}"]
        {
            let source = format!(
                "{{% set x = range(1, 50000)|list %}}{{% for i in range(100000) %}}{body}{{% endfor %}}"
            );
            let err = super::render(&compile(&source).ok().unwrap(), "{}", &limits, 0).unwrap_err();
            assert_eq!(err.code, ERR_LIMIT_TIME, "{body}: {}", err.message);
        }
        assert!(started.elapsed().as_secs() < 5);
    }

    #[test]
    fn generation_tags_become_if_true() {
        assert_eq!(
            rewrite_generation_tags("a{% generation %}b{%- endgeneration -%}c"),
            "a{% if true %}b{%- endif -%}c"
        );
        assert_eq!(rewrite_generation_tags("{%+generation%}"), "{%+ if true %}");
        assert_eq!(
            rewrite_generation_tags("{% if x %}{% generations %}{%"),
            "{% if x %}{% generations %}{%"
        );
        assert_eq!(rewrite_generation_tags("{{ '{%' }}"), "{{ '{%' }}");
    }
}
