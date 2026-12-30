// SPDX-License-Identifier: Apache-2.0
//! The C ABI of the safe-Rust GGUF header parser (`ulie_gguf`, RFC-0004, D41), declared in
//! `ulie_gguf.h`. The parser crate has no `unsafe`; only this file touches raw pointers, under
//! the shim's border rules (`guard`: status codes, last error, panics caught).

use std::ffi::{c_char, c_void};
use std::ptr;

use crate::{
    bytes_arg, guard, out_arg, ShimError, Status, ERR_OUT_OF_RANGE, ERR_PARSE, ERR_UNSUPPORTED,
};
use ulie_gguf::{caps, ErrorKind, Header, Value};

pub const KIND_UINT: u32 = 0;
pub const KIND_INT: u32 = 1;
pub const KIND_FLOAT: u32 = 2;
pub const KIND_BOOL: u32 = 3;
pub const KIND_STRING: u32 = 4;
pub const KIND_ARRAY_UINT: u32 = 5;
pub const KIND_ARRAY_INT: u32 = 6;
pub const KIND_ARRAY_FLOAT: u32 = 7;
pub const KIND_ARRAY_BOOL: u32 = 8;
pub const KIND_ARRAY_STRING: u32 = 9;

#[repr(C)]
pub struct UlieGgufString {
    pub data: *const c_char,
    pub len: usize,
}

#[repr(C)]
pub struct UlieGgufValue {
    pub kind: u32,
    pub u: u64,
    pub i: i64,
    pub f: f64,
    pub b: u8,
    pub str_data: *const c_char,
    pub str_len: usize,
    pub items: *const c_void,
    pub n_items: usize,
}

#[repr(C)]
pub struct UlieGgufKv {
    pub key: *const c_char,
    pub key_len: usize,
    pub value: UlieGgufValue,
}

#[repr(C)]
pub struct UlieGgufTensor {
    pub name: *const c_char,
    pub name_len: usize,
    pub ggml_type: u32,
    pub n_dims: u32,
    pub dims: [i64; 4],
    pub offset: u64,
    pub nbytes: u64,
}

#[repr(C)]
pub struct UlieGgufHeader {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub kvs: *const UlieGgufKv,
    pub n_kvs: usize,
    pub tensors: *const UlieGgufTensor,
    pub n_tensors: usize,
}

#[repr(C)]
pub struct UlieGgufCaps {
    pub max_header_bytes: u64,
    pub max_tensors: u64,
    pub max_keys: u64,
    pub max_key_bytes: u64,
    pub max_string_bytes: u64,
    pub max_array_items: u64,
    pub max_name_bytes: u64,
    pub max_dims: u32,
    pub default_alignment: u64,
    pub max_alignment: u64,
}

/// What `ulie_gguf_parse` hands out: the C view first (so a pointer to this struct is a pointer
/// to the header), then the Rust data the view points into. Moving a Vec does not move its heap
/// buffer, so the pointers stay valid until `ulie_gguf_header_free`.
#[repr(C)]
struct Owned {
    view: UlieGgufHeader,
    parsed: Header,
    kvs: Vec<UlieGgufKv>,
    tensors: Vec<UlieGgufTensor>,
    string_lists: Vec<Vec<UlieGgufString>>,
}

fn empty_value(kind: u32) -> UlieGgufValue {
    UlieGgufValue {
        kind,
        u: 0,
        i: 0,
        f: 0.0,
        b: 0,
        str_data: ptr::null(),
        str_len: 0,
        items: ptr::null(),
        n_items: 0,
    }
}

fn cstr(bytes: &[u8]) -> *const c_char {
    bytes.as_ptr().cast::<c_char>()
}

fn view_value(v: &Value, string_lists: &mut Vec<Vec<UlieGgufString>>) -> UlieGgufValue {
    match v {
        Value::Uint(x) => UlieGgufValue { u: *x, ..empty_value(KIND_UINT) },
        Value::Int(x) => UlieGgufValue { i: *x, ..empty_value(KIND_INT) },
        Value::Float(x) => UlieGgufValue { f: *x, ..empty_value(KIND_FLOAT) },
        Value::Bool(x) => UlieGgufValue { b: u8::from(*x), ..empty_value(KIND_BOOL) },
        Value::Str(s) => {
            UlieGgufValue { str_data: cstr(s), str_len: s.len(), ..empty_value(KIND_STRING) }
        }
        Value::Uints(a) => UlieGgufValue {
            items: a.as_ptr().cast::<c_void>(),
            n_items: a.len(),
            ..empty_value(KIND_ARRAY_UINT)
        },
        Value::Ints(a) => UlieGgufValue {
            items: a.as_ptr().cast::<c_void>(),
            n_items: a.len(),
            ..empty_value(KIND_ARRAY_INT)
        },
        Value::Floats(a) => UlieGgufValue {
            items: a.as_ptr().cast::<c_void>(),
            n_items: a.len(),
            ..empty_value(KIND_ARRAY_FLOAT)
        },
        // bool is one byte holding 0 or 1, so the Vec<bool> buffer reads as uint8_t items.
        Value::Bools(a) => UlieGgufValue {
            items: a.as_ptr().cast::<c_void>(),
            n_items: a.len(),
            ..empty_value(KIND_ARRAY_BOOL)
        },
        Value::Strs(a) => {
            let list: Vec<UlieGgufString> =
                a.iter().map(|s| UlieGgufString { data: cstr(s), len: s.len() }).collect();
            let view = UlieGgufValue {
                items: list.as_ptr().cast::<c_void>(),
                n_items: list.len(),
                ..empty_value(KIND_ARRAY_STRING)
            };
            string_lists.push(list);
            view
        }
    }
}

fn into_owned(parsed: Header) -> Box<Owned> {
    let mut string_lists = Vec::new();
    let kvs: Vec<UlieGgufKv> = parsed
        .metadata
        .iter()
        .map(|kv| UlieGgufKv {
            key: cstr(&kv.key),
            key_len: kv.key.len(),
            value: view_value(&kv.value, &mut string_lists),
        })
        .collect();
    let tensors: Vec<UlieGgufTensor> = parsed
        .tensors
        .iter()
        .map(|t| {
            let mut dims = [0i64; 4];
            for (slot, d) in dims.iter_mut().zip(t.shape.iter()) {
                *slot = *d;
            }
            UlieGgufTensor {
                name: cstr(&t.name),
                name_len: t.name.len(),
                ggml_type: t.ggml_type,
                n_dims: u32::try_from(t.shape.len()).unwrap_or(0),
                dims,
                offset: t.offset,
                nbytes: t.nbytes,
            }
        })
        .collect();
    let view = UlieGgufHeader {
        version: parsed.version,
        alignment: parsed.alignment,
        data_offset: parsed.data_offset,
        kvs: kvs.as_ptr(),
        n_kvs: kvs.len(),
        tensors: tensors.as_ptr(),
        n_tensors: tensors.len(),
    };
    Box::new(Owned { view, parsed, kvs, tensors, string_lists })
}

fn status_of(kind: ErrorKind) -> Status {
    match kind {
        ErrorKind::Parse => ERR_PARSE,
        ErrorKind::OutOfRange => ERR_OUT_OF_RANGE,
        ErrorKind::Unsupported => ERR_UNSUPPORTED,
    }
}

/// Parses and checks a whole GGUF file held in memory. On success `*out` owns the result; free
/// it with `ulie_gguf_header_free`. `data` is only read during the call.
#[no_mangle]
pub extern "C" fn ulie_gguf_parse(
    data: *const u8,
    len: usize,
    out: *mut *mut UlieGgufHeader,
) -> Status {
    guard(|| {
        let out = out_arg(out, "out")?;
        *out = ptr::null_mut();
        let file = bytes_arg(data, len, "data")?;
        let parsed =
            ulie_gguf::parse(file).map_err(|e| ShimError::new(status_of(e.kind), e.message))?;
        *out = Box::into_raw(into_owned(parsed)).cast::<UlieGgufHeader>();
        Ok(())
    })
}

/// Frees a header from `ulie_gguf_parse`; NULL is a no-op.
// C API: the pointer is checked for NULL and must come from ulie_gguf_parse (ulie_gguf.h).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[no_mangle]
pub extern "C" fn ulie_gguf_header_free(header: *mut UlieGgufHeader) {
    if header.is_null() {
        return;
    }
    let _ = guard(|| {
        // SAFETY: `header` came from Box::into_raw of an Owned in ulie_gguf_parse, and Owned is
        // repr(C) with the view as its first field.
        drop(unsafe { Box::from_raw(header.cast::<Owned>()) });
        Ok(())
    });
}

/// The parser's caps, so the C++ side can check they match its own while both parsers exist.
#[no_mangle]
pub extern "C" fn ulie_gguf_caps(out: *mut UlieGgufCaps) -> Status {
    guard(|| {
        let out = out_arg(out, "out")?;
        *out = UlieGgufCaps {
            max_header_bytes: caps::MAX_HEADER_BYTES,
            max_tensors: caps::MAX_TENSORS,
            max_keys: caps::MAX_KEYS,
            max_key_bytes: caps::MAX_KEY_BYTES,
            max_string_bytes: caps::MAX_STRING_BYTES,
            max_array_items: caps::MAX_ARRAY_ITEMS,
            max_name_bytes: caps::MAX_NAME_BYTES,
            max_dims: caps::MAX_DIMS,
            default_alignment: caps::DEFAULT_ALIGNMENT,
            max_alignment: caps::MAX_ALIGNMENT,
        };
        Ok(())
    })
}
