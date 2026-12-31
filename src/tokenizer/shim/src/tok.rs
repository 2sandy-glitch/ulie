// SPDX-License-Identifier: Apache-2.0
//! Tokenizer functions of the C API: a thin layer over `tokenizers::Tokenizer`.

use std::ffi::c_char;
use std::io::Read;

use tokenizers::Tokenizer;

use crate::min_tokens::MinTokens;
use crate::{
    bytes_arg, give_ids, give_string, guard, out_arg, utf8_arg, ShimError, ShimResult, Status,
    UlieTokIds, UlieTokString, ERR_ENCODE, ERR_INVALID_ARGUMENT, ERR_IO, ERR_NOT_FOUND, ERR_PARSE,
};

/// A model folder is untrusted input, so the file is not read without a limit. The largest one we
/// know has 33 MB (Gemma 3).
const MAX_FILE_BYTES: u64 = 128 << 20;

/// Opaque handle behind `UlieTok*`. Immutable after creation, so it is shared across threads.
pub struct UlieTok {
    inner: Tokenizer,
    vocab_size: usize,
    special_ids: Vec<u32>,
    min_tokens: Option<MinTokens>,
}

fn build(inner: Tokenizer) -> Box<UlieTok> {
    let vocab_size = inner.get_vocab_size(true);
    let mut special_ids: Vec<u32> = inner
        .get_added_tokens_decoder()
        .iter()
        .filter(|(_, token)| token.special)
        .map(|(id, _)| *id)
        .collect();
    special_ids.sort_unstable();
    let min_tokens = MinTokens::new(&inner);
    Box::new(UlieTok { inner, vocab_size, special_ids, min_tokens })
}

fn tok_arg<'a>(tok: *const UlieTok) -> ShimResult<&'a UlieTok> {
    // SAFETY: NULL or a handle from ulie_tok_create_* that has not been freed (C API contract).
    unsafe { tok.as_ref() }.ok_or_else(|| ShimError::new(ERR_INVALID_ARGUMENT, "tokenizer is NULL"))
}

#[no_mangle]
pub extern "C" fn ulie_tok_create_from_file(
    path: *const c_char,
    path_len: usize,
    out: *mut *mut UlieTok,
) -> Status {
    guard(|| {
        let out = out_arg(out, "out")?;
        *out = std::ptr::null_mut();
        let path = utf8_arg(path, path_len, "path")?;
        // A directory is an I/O error on every OS: Windows reports reading one (with a trailing
        // separator) as "not found", Linux as "is a directory".
        if std::path::Path::new(path).is_dir() {
            return Err(ShimError::new(
                ERR_IO,
                format!("cannot read tokenizer file '{path}': it is a directory"),
            ));
        }
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|file| file.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|e| {
                let code =
                    if e.kind() == std::io::ErrorKind::NotFound { ERR_NOT_FOUND } else { ERR_IO };
                ShimError::new(code, format!("cannot read tokenizer file '{path}': {e}"))
            })?;
        if bytes.len() as u64 > MAX_FILE_BYTES {
            return Err(ShimError::new(
                ERR_PARSE,
                format!("'{path}' is larger than {MAX_FILE_BYTES} bytes"),
            ));
        }
        let inner = Tokenizer::from_bytes(&bytes).map_err(|e| {
            ShimError::new(ERR_PARSE, format!("'{path}' is not a valid tokenizer.json: {e}"))
        })?;
        *out = Box::into_raw(build(inner));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ulie_tok_create_from_bytes(
    data: *const u8,
    len: usize,
    out: *mut *mut UlieTok,
) -> Status {
    guard(|| {
        let out = out_arg(out, "out")?;
        *out = std::ptr::null_mut();
        let bytes = bytes_arg(data, len, "data")?;
        let inner = Tokenizer::from_bytes(bytes)
            .map_err(|e| ShimError::new(ERR_PARSE, format!("not a valid tokenizer.json: {e}")))?;
        *out = Box::into_raw(build(inner));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ulie_tok_free(tok: *mut UlieTok) {
    let _ = std::panic::catch_unwind(|| {
        if !tok.is_null() {
            // SAFETY: a handle from ulie_tok_create_*, freed once (C API contract).
            drop(unsafe { Box::from_raw(tok) });
        }
    });
}

#[no_mangle]
pub extern "C" fn ulie_tok_encode(
    tok: *const UlieTok,
    text: *const c_char,
    len: usize,
    add_special: i32,
    out: *mut UlieTokIds,
) -> Status {
    guard(|| {
        let out = out_arg(out, "out")?;
        let tok = tok_arg(tok)?;
        let text = utf8_arg(text, len, "text")?;
        let encoding = tok
            .inner
            .encode(text, add_special != 0)
            .map_err(|e| ShimError::new(ERR_ENCODE, format!("encode failed: {e}")))?;
        give_ids(out, encoding.get_ids().to_vec());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ulie_tok_min_tokens(
    tok: *const UlieTok,
    text: *const c_char,
    len: usize,
    out: *mut usize,
) -> Status {
    guard(|| {
        let out = out_arg(out, "out")?;
        *out = 0;
        let tok = tok_arg(tok)?;
        let text = utf8_arg(text, len, "text")?;
        if let Some(bound) = &tok.min_tokens {
            *out = bound.count(&tok.inner, text);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ulie_tok_decode(
    tok: *const UlieTok,
    ids: *const u32,
    n: usize,
    skip_special: i32,
    out: *mut UlieTokString,
) -> Status {
    guard(|| {
        let out = out_arg(out, "out")?;
        let tok = tok_arg(tok)?;
        let ids: &[u32] = if n == 0 {
            &[]
        } else if ids.is_null() {
            return Err(ShimError::new(ERR_INVALID_ARGUMENT, "ids is NULL"));
        } else {
            // SAFETY: `ids` points to `n` readable u32 values (C API contract).
            unsafe { std::slice::from_raw_parts(ids, n) }
        };
        // Hugging Face silently drops unknown ids; ULIE refuses them (ADR-0020: id < vocab_size).
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= tok.vocab_size) {
            return Err(ShimError::new(
                ERR_INVALID_ARGUMENT,
                format!("token id {bad} is out of range (vocabulary size {})", tok.vocab_size),
            ));
        }
        let text = tok
            .inner
            .decode(ids, skip_special != 0)
            .map_err(|e| ShimError::new(ERR_ENCODE, format!("decode failed: {e}")))?;
        give_string(out, text);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ulie_tok_token_to_id(
    tok: *const UlieTok,
    token: *const c_char,
    len: usize,
    out_id: *mut u32,
) -> Status {
    let mut missing = false;
    let status = guard(|| {
        let out_id = out_arg(out_id, "out_id")?;
        let tok = tok_arg(tok)?;
        let token = utf8_arg(token, len, "token")?;
        match tok.inner.token_to_id(token) {
            Some(id) => *out_id = id,
            None => missing = true,
        }
        Ok(())
    });
    if status == crate::OK && missing {
        ERR_NOT_FOUND
    } else {
        status
    }
}

#[no_mangle]
pub extern "C" fn ulie_tok_id_to_token(
    tok: *const UlieTok,
    id: u32,
    out: *mut UlieTokString,
) -> Status {
    guard(|| {
        let out = out_arg(out, "out")?;
        let tok = tok_arg(tok)?;
        let token = tok.inner.id_to_token(id).ok_or_else(|| {
            ShimError::new(ERR_NOT_FOUND, format!("token id {id} is not in the vocabulary"))
        })?;
        give_string(out, token);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn ulie_tok_vocab_size(tok: *const UlieTok) -> usize {
    std::panic::catch_unwind(|| tok_arg(tok).map(|t| t.vocab_size).unwrap_or(0)).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn ulie_tok_special_ids(tok: *const UlieTok, out: *mut UlieTokIds) -> Status {
    guard(|| {
        let out = out_arg(out, "out")?;
        let tok = tok_arg(tok)?;
        give_ids(out, tok.special_ids.clone());
        Ok(())
    })
}
