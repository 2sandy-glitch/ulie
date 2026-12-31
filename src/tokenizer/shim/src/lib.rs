// SPDX-License-Identifier: Apache-2.0
//! ULIE tokenizer shim: the `extern "C"` API declared in `ulie_tok.h`.
//!
//! This file holds the border rules shared by every exported function: status codes, the
//! thread-local last error, panic catching and the caller-freed buffers. The tokenizer functions
//! are in `tok.rs`, the chat template functions in `chat.rs`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

mod budget;
mod chat;
mod clock;
mod gguf_ffi;
mod measure;
mod min_tokens;
mod pyjson;
mod template_source;
mod tok;

pub type Status = i32;

pub const OK: Status = 0;
pub const ERR_INVALID_ARGUMENT: Status = 1;
pub const ERR_NOT_FOUND: Status = 2;
pub const ERR_IO: Status = 3;
pub const ERR_PARSE: Status = 4;
pub const ERR_ENCODE: Status = 5;
pub const ERR_TEMPLATE: Status = 6;
pub const ERR_LIMIT_STEPS: Status = 7;
pub const ERR_LIMIT_OUTPUT: Status = 8;
pub const ERR_LIMIT_TIME: Status = 9;
pub const ERR_PANIC: Status = 10;
pub const ERR_OUT_OF_RANGE: Status = 11;
pub const ERR_UNSUPPORTED: Status = 12;

/// An error on its way to the C caller: a status code and a message.
pub struct ShimError {
    pub code: Status,
    pub message: String,
}

impl ShimError {
    pub fn new(code: Status, message: impl Into<String>) -> Self {
        ShimError { code, message: message.into() }
    }
}

pub type ShimResult<T> = Result<T, ShimError>;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_last_error(message: &str) {
    // A NUL inside the message would cut it short; replace it so the text stays whole.
    let clean = CString::new(message.replace('\0', "\\0")).unwrap_or_default();
    LAST_ERROR.with(|slot| *slot.borrow_mut() = clean);
}

/// Runs `body`, turns its error into a status plus the thread's last error, and stops any panic
/// at the border (a panic unwinding into C is undefined behaviour). AssertUnwindSafe is sound
/// here: after a panic the only state the caller sees is the error code, and the handles are
/// only read (never left half-written) by the exported functions.
pub fn guard<F>(body: F) -> Status
where
    F: FnOnce() -> ShimResult<()>,
{
    set_last_error("");
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => OK,
        Ok(Err(err)) => {
            set_last_error(&err.message);
            err.code
        }
        Err(payload) => {
            let what = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            set_last_error(&format!("internal error in the tokenizer shim (panic): {what}"));
            ERR_PANIC
        }
    }
}

/// Borrows `len` bytes at `ptr` as UTF-8. A NULL pointer is allowed only when `len` is 0.
pub(crate) fn utf8_arg<'a>(ptr: *const c_char, len: usize, what: &str) -> ShimResult<&'a str> {
    let bytes = bytes_arg(ptr.cast::<u8>(), len, what)?;
    std::str::from_utf8(bytes).map_err(|e| {
        ShimError::new(ERR_INVALID_ARGUMENT, format!("{what} is not valid UTF-8: {e}"))
    })
}

pub(crate) fn bytes_arg<'a>(ptr: *const u8, len: usize, what: &str) -> ShimResult<&'a [u8]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(ShimError::new(ERR_INVALID_ARGUMENT, format!("{what} is NULL")));
    }
    if len > isize::MAX as usize {
        return Err(ShimError::new(ERR_INVALID_ARGUMENT, format!("{what} length is too large")));
    }
    // SAFETY: the caller promises `ptr` points to `len` readable bytes (C API contract).
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

pub(crate) fn out_arg<'a, T>(ptr: *mut T, what: &str) -> ShimResult<&'a mut T> {
    // SAFETY: non-NULL output pointers point to a valid, writable T (C API contract).
    unsafe { ptr.as_mut() }
        .ok_or_else(|| ShimError::new(ERR_INVALID_ARGUMENT, format!("{what} is NULL")))
}

/// Token ids owned by the C caller; see `ulie_tok_ids_free`.
#[repr(C)]
pub struct UlieTokIds {
    pub ids: *mut u32,
    pub len: usize,
}

/// NUL-terminated UTF-8 owned by the C caller; see `ulie_tok_string_free`.
#[repr(C)]
pub struct UlieTokString {
    pub data: *mut c_char,
    pub len: usize,
}

pub fn give_ids(out: &mut UlieTokIds, ids: Vec<u32>) {
    let boxed = ids.into_boxed_slice();
    out.len = boxed.len();
    out.ids = Box::into_raw(boxed).cast::<u32>();
}

pub fn give_string(out: &mut UlieTokString, text: String) {
    let mut bytes = text.into_bytes();
    let len = bytes.len();
    bytes.push(0);
    let boxed = bytes.into_boxed_slice();
    out.len = len;
    out.data = Box::into_raw(boxed).cast::<c_char>();
}

// C API: the pointer is checked for NULL and must come from the shim (ulie_tok.h contract).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[no_mangle]
pub extern "C" fn ulie_tok_ids_free(ids: *mut UlieTokIds) {
    let _ = catch_unwind(|| {
        // SAFETY: NULL or a struct filled by give_ids (or zeroed).
        if let Some(ids) = unsafe { ids.as_mut() } {
            if !ids.ids.is_null() {
                let slice = std::ptr::slice_from_raw_parts_mut(ids.ids, ids.len);
                // SAFETY: built by Box::into_raw of a boxed slice of exactly this length.
                drop(unsafe { Box::from_raw(slice) });
            }
            ids.ids = std::ptr::null_mut();
            ids.len = 0;
        }
    });
}

// C API: the pointer is checked for NULL and must come from the shim (ulie_tok.h contract).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[no_mangle]
pub extern "C" fn ulie_tok_string_free(text: *mut UlieTokString) {
    let _ = catch_unwind(|| {
        // SAFETY: NULL or a struct filled by give_string (or zeroed).
        if let Some(text) = unsafe { text.as_mut() } {
            if !text.data.is_null() {
                let slice =
                    std::ptr::slice_from_raw_parts_mut(text.data.cast::<u8>(), text.len + 1);
                // SAFETY: built by Box::into_raw of a boxed slice of len + 1 bytes (with the NUL).
                drop(unsafe { Box::from_raw(slice) });
            }
            text.data = std::ptr::null_mut();
            text.len = 0;
        }
    });
}

#[no_mangle]
pub extern "C" fn ulie_tok_last_error() -> *const c_char {
    // The CString lives in thread-local storage until the next shim call on this thread.
    catch_unwind(|| LAST_ERROR.with(|slot| slot.borrow().as_ptr())).unwrap_or(c"".as_ptr())
}

#[no_mangle]
pub extern "C" fn ulie_tok_version() -> *const c_char {
    c"ulie_tok_shim 0.1.0; tokenizers 0.23.2; minijinja 3.1.0".as_ptr()
}
