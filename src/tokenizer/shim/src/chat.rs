// SPDX-License-Identifier: Apache-2.0
//! Chat template functions of the C API, on minijinja (dependency pending RFC-0001).
//!
//! The environment copies what transformers sets up for `apply_chat_template`: trim_blocks and
//! lstrip_blocks on, no auto-escaping, loop controls, Python string and dict methods
//! (minijinja-contrib pycompat), `raise_exception`, `strftime_now` and a `tojson` that matches
//! `json.dumps`. Every render has three limits (ADR-0020): fuel (steps, which in minijinja 3 also
//! bounds allocations), output bytes and wall time.

use std::cell::Cell;
use std::ffi::c_char;
use std::io::{self, Write};
use std::rc::Rc;
use std::time::{Duration, Instant};

use minijinja::value::ValueKind;
use minijinja::{AutoEscape, Environment, Error, ErrorKind, Output, State, Value};

use crate::{
    clock, give_string, guard, out_arg, pyjson, template_source, utf8_arg, ShimError, ShimResult,
    Status, UlieTokString, ERR_INVALID_ARGUMENT, ERR_LIMIT_OUTPUT, ERR_LIMIT_STEPS, ERR_LIMIT_TIME,
    ERR_PARSE, ERR_TEMPLATE,
};

const TEMPLATE_NAME: &str = "chat_template";

/// Opaque handle behind `UlieChatTemplate*`: the checked template source. Each render builds its
/// own environment, so the handle is immutable and the per-render fuel never leaks across calls.
pub struct UlieChatTemplate {
    source: String,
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
        _ => None,
    };
    match text {
        Some(text) => {
            std::fmt::Write::write_str(out, &text).map_err(|_| Error::from(ErrorKind::WriteFailure))
        }
        None => minijinja::escape_formatter(out, state, value),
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

fn environment(source: &str, fuel: Option<u64>, now: i64) -> Result<Environment<'static>, Error> {
    let mut env = Environment::new();
    let syntax = env.syntax().to_builder().trim_blocks(true).lstrip_blocks(true).build()?;
    env.set_syntax(syntax);
    env.set_auto_escape_callback(|_| AutoEscape::None);
    env.set_formatter(python_formatter);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter("tojson", pyjson::tojson);
    env.add_function("raise_exception", |message: String| -> Result<Value, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, format!("raise_exception: {message}")))
    });
    env.add_function("strftime_now", move |format: String| {
        clock::strftime(clock::now_seconds(now), &format)
    });
    env.set_fuel(fuel);
    env.add_template_owned(TEMPLATE_NAME, rewrite_generation_tags(source))?;
    Ok(env)
}

/// Which limit stopped the output writer, if any.
#[derive(Clone, Copy, PartialEq)]
enum Hit {
    None,
    Output,
    Time,
}

/// Collects the output and enforces the byte and time limits on every write.
struct LimitedWriter {
    buf: Vec<u8>,
    max_bytes: usize,
    deadline: Option<Instant>, // None: so far away that Instant cannot hold it
    hit: Rc<Cell<Hit>>,
}

impl Write for LimitedWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.deadline.is_some_and(|d| Instant::now() > d) {
            self.hit.set(Hit::Time);
            return Err(io::Error::other("chat template render time limit"));
        }
        if self.buf.len().saturating_add(data.len()) > self.max_bytes {
            self.hit.set(Hit::Output);
            return Err(io::Error::other("chat template output limit"));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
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
        let syntax = Environment::new().syntax().clone();
        if let Some(why) = template_source::check(source, &syntax) {
            let why = format!("chat template does not compile: {why}");
            return Err(ShimError::new(ERR_PARSE, why));
        }
        // Compile once now so a broken template fails when the model loads, not on a request.
        environment(source, None, 0).map_err(|e| {
            ShimError::new(ERR_PARSE, format!("chat template does not compile: {}", describe(&e)))
        })?;
        *out = Box::into_raw(Box::new(UlieChatTemplate { source: source.to_string() }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ulie_chat_template_free(tmpl: *mut UlieChatTemplate) {
    let _ = std::panic::catch_unwind(|| {
        if !tmpl.is_null() {
            // SAFETY: a handle from ulie_chat_template_create, freed once (C API contract).
            drop(unsafe { Box::from_raw(tmpl) });
        }
    });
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
    let env = environment(&tmpl.source, Some(limits.max_steps), now)
        .map_err(|e| ShimError::new(ERR_PARSE, describe(&e)))?;
    let template =
        env.get_template(TEMPLATE_NAME).map_err(|e| ShimError::new(ERR_PARSE, describe(&e)))?;
    let hit = Rc::new(Cell::new(Hit::None));
    let mut writer = LimitedWriter {
        buf: Vec::new(),
        max_bytes: usize::try_from(limits.max_output_bytes).unwrap_or(usize::MAX),
        deadline,
        hit: Rc::clone(&hit),
    };
    let result = template.render_captured_to(context, &mut writer);
    let elapsed = started.elapsed();
    let time_error = || {
        ShimError::new(
            ERR_LIMIT_TIME,
            format!("chat template render passed the time limit of {} ms", limits.max_millis),
        )
    };
    match result {
        Ok(_) if elapsed > Duration::from_millis(limits.max_millis) => Err(time_error()),
        Ok(_) => String::from_utf8(writer.buf)
            .map_err(|_| ShimError::new(ERR_TEMPLATE, "chat template produced invalid UTF-8")),
        Err(err) => Err(match (hit.get(), err.kind()) {
            (Hit::Output, _) => ShimError::new(
                ERR_LIMIT_OUTPUT,
                format!(
                    "chat template output passed the limit of {} bytes",
                    limits.max_output_bytes
                ),
            ),
            (Hit::Time, _) => time_error(),
            (_, ErrorKind::OutOfFuel) => ShimError::new(
                ERR_LIMIT_STEPS,
                format!("chat template render passed the step limit of {}", limits.max_steps),
            ),
            _ => ShimError::new(ERR_TEMPLATE, format!("chat template error: {}", describe(&err))),
        }),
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
mod tests {
    use super::rewrite_generation_tags;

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
