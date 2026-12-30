// SPDX-License-Identifier: Apache-2.0
//! ulie_gguf: the strict GGUF v2/v3 header parser (RFC-0004, D41, issue #92).
//!
//! Layout (little-endian): magic "GGUF", u32 version, u64 tensor_count, u64 kv_count,
//! kv_count x (string key, u32 value_type, value),
//! tensor_count x (string name, u32 n_dims, n_dims x u64 ne, u32 ggml_type, u64 offset),
//! padding to the alignment, then the data section (offsets are relative to its start).
//! A string is a u64 length and that many bytes. An array is a u32 item type, a u64 count and
//! the items. ne[0] is the innermost (contiguous) dimension.
//!
//! The file is hostile input. Every read is bounds-checked, every size sum or product is
//! checked, and every rule of the C++ parser (`src/loader/gguf/gguf_parser.cpp`) is kept with
//! the same error class and message, so both parsers give the same answer while both exist.

#![forbid(unsafe_code)]
#![deny(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation
)]

use std::collections::HashSet;

/// Caps (ADR-0020); the same values as `src/loader/gguf/gguf_parser.h`.
pub mod caps {
    /// Everything before the data section.
    pub const MAX_HEADER_BYTES: u64 = 104_857_600; // 100 MB
    pub const MAX_TENSORS: u64 = 1_048_576; // 2^20
    pub const MAX_KEYS: u64 = 1_048_576; // 2^20
    pub const MAX_KEY_BYTES: u64 = 65_535;
    pub const MAX_STRING_BYTES: u64 = 16_777_216; // 16 MiB
    pub const MAX_ARRAY_ITEMS: u64 = 16_777_216; // 2^24
    /// ggml's GGML_MAX_NAME is 64 including the NUL.
    pub const MAX_NAME_BYTES: u64 = 63;
    pub const MAX_DIMS: u32 = 4;
    pub const DEFAULT_ALIGNMENT: u64 = 32;
    pub const MAX_ALIGNMENT: u64 = 1_048_576; // 1 MiB
}

/// The error classes, matching ULIE's `kParseError`, `kOutOfRange` and `kUnsupported`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    Parse,
    OutOfRange,
    Unsupported,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub kind: ErrorKind,
    pub message: String,
}

impl ParseError {
    fn parse(message: impl Into<String>) -> Self {
        ParseError { kind: ErrorKind::Parse, message: message.into() }
    }
    fn out_of_range(message: impl Into<String>) -> Self {
        ParseError { kind: ErrorKind::OutOfRange, message: message.into() }
    }
    fn unsupported(message: impl Into<String>) -> Self {
        ParseError { kind: ErrorKind::Unsupported, message: message.into() }
    }
    fn prefixed(self, prefix: &str) -> Self {
        ParseError { kind: self.kind, message: format!("{prefix}{}", self.message) }
    }
}

type Res<T> = Result<T, ParseError>;

/// One metadata value. Integers keep their sign class, floats widen to f64, arrays hold one kind
/// of item. Strings are raw bytes, as in the file.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(Vec<u8>),
    Uints(Vec<u64>),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
    Bools(Vec<bool>),
    Strs(StrList),
}

/// The strings of one array in one buffer. A vocabulary has hundreds of thousands of strings of a
/// few bytes, and an allocation for each would cost more than reading them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrList {
    bytes: Vec<u8>,
    /// Where each string ends in `bytes`; it starts where the previous one ends.
    ends: Vec<usize>,
}

impl StrList {
    fn with_capacity(n: usize) -> Self {
        StrList { bytes: Vec::new(), ends: Vec::with_capacity(n) }
    }

    fn push(&mut self, s: &[u8]) {
        self.bytes.extend_from_slice(s);
        self.ends.push(self.bytes.len());
    }

    /// The strings in file order.
    pub fn iter(&self) -> impl Iterator<Item = &[u8]> {
        let mut start = 0;
        self.ends.iter().map(move |&end| {
            let s = self.bytes.get(start..end).unwrap_or_default();
            start = end;
            s
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Kv {
    pub key: Vec<u8>,
    pub value: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: Vec<u8>,
    pub ggml_type: u32,
    /// Row-major, outermost dimension first (GGUF stores innermost first). Outer dims of 1 are left
    /// out, down to one dim.
    pub shape: Vec<i64>,
    /// Absolute byte position in the file.
    pub offset: u64,
    pub nbytes: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Header {
    pub version: u32,
    pub alignment: u64,
    /// First byte of the data section.
    pub data_offset: u64,
    /// File order.
    pub metadata: Vec<Kv>,
    /// File order.
    pub tensors: Vec<TensorInfo>,
}

/// A ggml tensor type ULIE knows: name, elements per block, bytes per block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlType {
    pub name: &'static str,
    pub block_elements: u32,
    pub block_bytes: u32,
}

/// Block layouts from ggml (ggml-common.h), the same table as `gguf_types.cpp`.
pub fn ggml_type(id: u32) -> Option<GgmlType> {
    let (name, block_elements, block_bytes) = match id {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        30 => ("BF16", 1, 2),
        _ => return None,
    };
    Some(GgmlType { name, block_elements, block_bytes })
}

// GGUF metadata value types.
const T_U8: u32 = 0;
const T_I8: u32 = 1;
const T_U16: u32 = 2;
const T_I16: u32 = 3;
const T_U32: u32 = 4;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;
const T_U64: u32 = 10;
const T_I64: u32 = 11;
const T_F64: u32 = 12;

/// A bounds-checked little-endian reader. Every read fails cleanly at the end of the file, and at
/// the header cap, so a header without an end is refused there instead of being read into memory.
struct Cursor<'a> {
    /// The file, cut at the header cap.
    file: &'a [u8],
    /// The file goes on after the cap.
    capped: bool,
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(file: &'a [u8]) -> Self {
        let cap = usize::try_from(caps::MAX_HEADER_BYTES).unwrap_or(usize::MAX);
        Cursor { file: file.get(..cap).unwrap_or(file), capped: file.len() > cap, pos: 0 }
    }

    fn pos(&self) -> u64 {
        to_u64(self.pos)
    }

    fn left(&self) -> u64 {
        to_u64(self.file.len().saturating_sub(self.pos))
    }

    /// The error of a read past the last byte the cursor may touch.
    fn truncated(&self, what: &str) -> ParseError {
        let place = format!("at byte {} while reading {what}", self.pos);
        if self.capped {
            ParseError::out_of_range(format!("header goes over the 100 MB cap {place}"))
        } else {
            ParseError::parse(format!("truncated {place}"))
        }
    }

    fn take<const N: usize>(&mut self, what: &str) -> Res<[u8; N]> {
        let end = self.pos.checked_add(N).ok_or_else(|| self.truncated(what))?;
        let bytes = self.file.get(self.pos..end).ok_or_else(|| self.truncated(what))?;
        let arr: [u8; N] = bytes.try_into().map_err(|_| self.truncated(what))?;
        self.pos = end;
        Ok(arr)
    }

    fn u8(&mut self, what: &str) -> Res<u8> {
        Ok(u8::from_le_bytes(self.take::<1>(what)?))
    }
    fn i8(&mut self, what: &str) -> Res<i8> {
        Ok(i8::from_le_bytes(self.take::<1>(what)?))
    }
    fn u16(&mut self, what: &str) -> Res<u16> {
        Ok(u16::from_le_bytes(self.take::<2>(what)?))
    }
    fn i16(&mut self, what: &str) -> Res<i16> {
        Ok(i16::from_le_bytes(self.take::<2>(what)?))
    }
    fn u32(&mut self, what: &str) -> Res<u32> {
        Ok(u32::from_le_bytes(self.take::<4>(what)?))
    }
    fn i32(&mut self, what: &str) -> Res<i32> {
        Ok(i32::from_le_bytes(self.take::<4>(what)?))
    }
    fn u64(&mut self, what: &str) -> Res<u64> {
        Ok(u64::from_le_bytes(self.take::<8>(what)?))
    }
    fn i64(&mut self, what: &str) -> Res<i64> {
        Ok(i64::from_le_bytes(self.take::<8>(what)?))
    }
    fn f32(&mut self, what: &str) -> Res<f32> {
        Ok(f32::from_le_bytes(self.take::<4>(what)?))
    }
    fn f64(&mut self, what: &str) -> Res<f64> {
        Ok(f64::from_le_bytes(self.take::<8>(what)?))
    }

    /// A u64 length and that many bytes; over the cap is OutOfRange before any byte is read.
    fn string(&mut self, what: &str, max_bytes: u64) -> Res<&'a [u8]> {
        let len = self.u64(what)?;
        if len > max_bytes {
            return Err(ParseError::out_of_range(format!(
                "{what}: length {len} is over the cap of {max_bytes}"
            )));
        }
        if self.left() < len {
            return Err(self.truncated(what));
        }
        let n = usize::try_from(len).map_err(|_| self.truncated(what))?;
        let end = self.pos.checked_add(n).ok_or_else(|| self.truncated(what))?;
        let bytes = self.file.get(self.pos..end).ok_or_else(|| self.truncated(what))?;
        self.pos = end;
        Ok(bytes)
    }
}

fn to_u64(v: usize) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn align_up(v: u64, alignment: u64) -> Option<u64> {
    let padded = v.checked_add(alignment.checked_sub(1)?)?;
    padded.checked_div(alignment)?.checked_mul(alignment)
}

/// Bytes of one scalar item; 0 for string, array and unknown types.
fn scalar_bytes(t: u32) -> u64 {
    match t {
        T_U8 | T_I8 | T_BOOL => 1,
        T_U16 | T_I16 => 2,
        T_U32 | T_I32 | T_F32 => 4,
        T_U64 | T_I64 | T_F64 => 8,
        _ => 0,
    }
}

fn read_scalar(c: &mut Cursor<'_>, t: u32) -> Res<Value> {
    Ok(match t {
        T_U8 => Value::Uint(u64::from(c.u8("u8")?)),
        T_U16 => Value::Uint(u64::from(c.u16("u16")?)),
        T_U32 => Value::Uint(u64::from(c.u32("u32")?)),
        T_U64 => Value::Uint(c.u64("u64")?),
        T_I8 => Value::Int(i64::from(c.i8("i8")?)),
        T_I16 => Value::Int(i64::from(c.i16("i16")?)),
        T_I32 => Value::Int(i64::from(c.i32("i32")?)),
        T_I64 => Value::Int(c.i64("i64")?),
        T_F32 => Value::Float(f64::from(c.f32("f32")?)),
        T_F64 => Value::Float(c.f64("f64")?),
        T_BOOL => {
            let v = c.u8("bool")?;
            if v > 1 {
                return Err(ParseError::parse(format!("bool value {v} is not 0 or 1")));
            }
            Value::Bool(v == 1)
        }
        T_STRING => Value::Str(c.string("string", caps::MAX_STRING_BYTES)?.to_vec()),
        _ => return Err(ParseError::unsupported(format!("unknown metadata value type {t}"))),
    })
}

fn read_array(c: &mut Cursor<'_>) -> Res<Value> {
    let item_type = c.u32("array item type")?;
    let count = c.u64("array count")?;
    if item_type == T_ARRAY {
        return Err(ParseError::unsupported("nested arrays are not supported"));
    }
    if count > caps::MAX_ARRAY_ITEMS {
        return Err(ParseError::out_of_range(format!(
            "array of {count} items is over the cap of {}",
            caps::MAX_ARRAY_ITEMS
        )));
    }
    // The smallest encoding of each item (a string is at least its 8-byte length), so a lying
    // count fails here instead of reserving memory for items the file cannot hold.
    let min_item = if item_type == T_STRING { 8 } else { scalar_bytes(item_type) };
    if min_item == 0 {
        return Err(ParseError::unsupported(format!("unknown array item type {item_type}")));
    }
    if count > c.left().checked_div(min_item).unwrap_or(0) {
        return Err(c.truncated("array items"));
    }
    let n = usize::try_from(count).map_err(|_| c.truncated("array items"))?;
    if item_type == T_STRING {
        let mut strings = StrList::with_capacity(n);
        for _ in 0..n {
            strings.push(c.string("string", caps::MAX_STRING_BYTES)?);
        }
        return Ok(Value::Strs(strings));
    }
    let mut out = match item_type {
        T_U8 | T_U16 | T_U32 | T_U64 => Value::Uints(Vec::with_capacity(n)),
        T_I8 | T_I16 | T_I32 | T_I64 => Value::Ints(Vec::with_capacity(n)),
        T_F32 | T_F64 => Value::Floats(Vec::with_capacity(n)),
        _ => Value::Bools(Vec::with_capacity(n)),
    };
    for _ in 0..n {
        match (&mut out, read_scalar(c, item_type)?) {
            (Value::Uints(v), Value::Uint(x)) => v.push(x),
            (Value::Ints(v), Value::Int(x)) => v.push(x),
            (Value::Floats(v), Value::Float(x)) => v.push(x),
            (Value::Bools(v), Value::Bool(x)) => v.push(x),
            _ => {
                return Err(ParseError::unsupported(format!("unknown array item type {item_type}")))
            }
        }
    }
    Ok(out)
}

/// Printable ASCII, as the GGUF spec asks of keys.
fn valid_key(key: &[u8]) -> bool {
    !key.is_empty() && key.iter().all(|&b| (0x20..=0x7E).contains(&b))
}

fn read_metadata<'a>(c: &mut Cursor<'a>, count: u64, h: &mut Header) -> Res<()> {
    let mut seen: HashSet<&'a [u8]> = HashSet::new();
    let mut i: u64 = 0;
    while i < count {
        let key = c.string("metadata key", caps::MAX_KEY_BYTES)?;
        if !valid_key(key) {
            return Err(ParseError::parse(format!(
                "metadata key {i} is empty or not printable ASCII"
            )));
        }
        if !seen.insert(key) {
            return Err(ParseError::parse(format!("duplicate metadata key '{}'", lossy(key))));
        }
        let t = c.u32("metadata value type")?;
        let value = if t == T_ARRAY { read_array(c) } else { read_scalar(c, t) }
            .map_err(|e| e.prefixed(&format!("metadata '{}': ", lossy(key))))?;
        if key == b"general.alignment" {
            if t != T_U32 {
                return Err(ParseError::parse("general.alignment must be a u32"));
            }
            let a = match value {
                Value::Uint(a) => a,
                _ => return Err(ParseError::parse("general.alignment must be a u32")),
            };
            if a == 0 || !a.is_power_of_two() || a > caps::MAX_ALIGNMENT {
                return Err(ParseError::out_of_range(format!(
                    "general.alignment {a} is not a power of two up to 1 MiB"
                )));
            }
            h.alignment = a;
        }
        h.metadata.push(Kv { key: key.to_vec(), value });
        i = i.saturating_add(1);
    }
    Ok(())
}

fn read_tensor_index<'a>(c: &mut Cursor<'a>, count: u64, h: &mut Header) -> Res<()> {
    let mut seen: HashSet<&'a [u8]> = HashSet::new();
    let mut i: u64 = 0;
    while i < count {
        let name = c.string("tensor name", caps::MAX_NAME_BYTES)?;
        if name.is_empty() {
            return Err(ParseError::parse(format!("tensor {i} has an empty name")));
        }
        if !seen.insert(name) {
            return Err(ParseError::parse(format!("duplicate tensor '{}'", lossy(name))));
        }
        let prefix = format!("tensor '{}': ", lossy(name));
        let n_dims = c.u32("tensor rank")?;
        if n_dims == 0 || n_dims > caps::MAX_DIMS {
            return Err(
                ParseError::out_of_range(format!("rank {n_dims} is not 1..4")).prefixed(&prefix)
            );
        }
        let mut ne: Vec<u64> = Vec::with_capacity(4);
        let mut numel: u64 = 1;
        for _ in 0..n_dims {
            let d = c.u64("tensor dim")?;
            let product = numel.checked_mul(d);
            match product {
                Some(p) if d != 0 && i64::try_from(d).is_ok() => numel = p,
                _ => {
                    return Err(ParseError::out_of_range(format!(
                        "dim {d} is 0 or makes the size overflow"
                    ))
                    .prefixed(&prefix))
                }
            }
            ne.push(d);
        }
        let type_id = c.u32("tensor type")?;
        let ty = ggml_type(type_id).ok_or_else(|| {
            ParseError::unsupported(format!("unknown ggml type id {type_id}")).prefixed(&prefix)
        })?;
        let elements = u64::from(ty.block_elements);
        let inner = ne.first().copied().unwrap_or(0);
        if inner.checked_rem(elements) != Some(0) {
            return Err(ParseError::out_of_range(format!(
                "innermost dim {inner} is not a multiple of the {} block of {elements}",
                ty.name
            ))
            .prefixed(&prefix));
        }
        let nbytes = numel
            .checked_div(elements)
            .and_then(|blocks| blocks.checked_mul(u64::from(ty.block_bytes)))
            .ok_or_else(|| ParseError::out_of_range("byte size overflows").prefixed(&prefix))?;
        let offset = c.u64("tensor offset")?;
        // GGUF has no rank: in ggml every tensor has four dims, and a file leaves out none, some or
        // all of the outer ones of 1. Without them, a shape has one form.
        while ne.len() > 1 && ne.last() == Some(&1) {
            ne.pop();
        }
        let mut shape: Vec<i64> = Vec::with_capacity(ne.len());
        for &d in ne.iter().rev() {
            // Checked above: every dim fits in i64.
            shape.push(i64::try_from(d).unwrap_or(i64::MAX));
        }
        h.tensors.push(TensorInfo {
            name: name.to_vec(),
            ggml_type: type_id,
            shape,
            offset,
            nbytes,
        });
        i = i.saturating_add(1);
    }
    Ok(())
}

/// Offsets: aligned, inside the data section, in order with only alignment padding between
/// tensors and after the last one. Turns the offsets absolute.
fn check_data_section(file_size: u64, h: &mut Header) -> Res<()> {
    for t in &h.tensors {
        if t.offset.checked_rem(h.alignment) != Some(0) {
            return Err(ParseError::out_of_range(format!(
                "tensor '{}': offset {} is not a multiple of {}",
                lossy(&t.name),
                t.offset,
                h.alignment
            )));
        }
    }
    let mut order: Vec<usize> = (0..h.tensors.len()).collect();
    order.sort_by_key(|&k| h.tensors.get(k).map_or(u64::MAX, |t| t.offset));
    let data_size = file_size.saturating_sub(h.data_offset);
    let mut expect: u64 = 0; // where the next tensor must start: the previous end, aligned
    for k in order {
        let alignment = h.alignment;
        let data_offset = h.data_offset;
        let Some(t) = h.tensors.get_mut(k) else { continue };
        if t.offset != expect {
            let how =
                if t.offset < expect { " overlaps the previous tensor" } else { " leaves a gap" };
            return Err(ParseError::out_of_range(format!(
                "tensor '{}': offset {}{how} (expected {expect})",
                lossy(&t.name),
                t.offset
            )));
        }
        let end = match t.offset.checked_add(t.nbytes) {
            Some(end) if end <= data_size => end,
            _ => {
                return Err(ParseError::out_of_range(format!(
                    "tensor '{}' ends past the end of the file",
                    lossy(&t.name)
                )))
            }
        };
        expect = align_up(end, alignment).ok_or_else(|| {
            ParseError::out_of_range(format!("tensor '{}': offset overflows", lossy(&t.name)))
        })?;
        t.offset = t.offset.checked_add(data_offset).ok_or_else(|| {
            ParseError::out_of_range(format!("tensor '{}': offset overflows", lossy(&t.name)))
        })?;
    }
    if data_size > expect {
        return Err(ParseError::out_of_range(format!(
            "{} bytes after the last tensor",
            data_size.saturating_sub(expect)
        )));
    }
    Ok(())
}

/// Checks `file` (the header, metadata, tensor index and data section) against GGUF v2/v3 and
/// the caps. Messages name the key or tensor; the caller adds the file name. Never reads
/// outside `file` and never panics.
pub fn parse(file: &[u8]) -> Result<Header, ParseError> {
    if cfg!(target_endian = "big") {
        return Err(ParseError::unsupported("GGUF needs a little-endian host"));
    }
    let mut c = Cursor::new(file);
    let magic = c.u32("magic")?;
    if magic != 0x4655_4747 {
        // "GGUF"
        return Err(ParseError::parse("bad magic: not a GGUF file"));
    }
    let version = c.u32("version")?;
    if version == 1 {
        return Err(ParseError::unsupported(
            "GGUF version 1 (32-bit counts) is not supported; convert it",
        ));
    }
    if version != 2 && version != 3 {
        return Err(ParseError::unsupported(format!(
            "GGUF version {version} is not supported (2 and 3 are; a big-endian file also shows up here)"
        )));
    }
    let n_tensors = c.u64("tensor count")?;
    let n_keys = c.u64("metadata count")?;
    if n_tensors > caps::MAX_TENSORS {
        return Err(ParseError::out_of_range(format!(
            "tensor count {n_tensors} is over the cap of {}",
            caps::MAX_TENSORS
        )));
    }
    if n_keys > caps::MAX_KEYS {
        return Err(ParseError::out_of_range(format!(
            "metadata count {n_keys} is over the cap of {}",
            caps::MAX_KEYS
        )));
    }
    let mut h = Header {
        version,
        alignment: caps::DEFAULT_ALIGNMENT,
        data_offset: 0,
        metadata: Vec::new(),
        tensors: Vec::new(),
    };
    read_metadata(&mut c, n_keys, &mut h)?;
    read_tensor_index(&mut c, n_tensors, &mut h)?;
    let file_size = to_u64(file.len());
    h.data_offset = match align_up(c.pos(), h.alignment) {
        Some(d) if d <= file_size => d,
        _ => {
            return Err(ParseError::parse(
                "truncated: the data section starts past the end of the file",
            ))
        }
    };
    check_data_section(file_size, &mut h)?;
    Ok(h)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;

    /// A small GGUF writer for tests: metadata entries and tensors with their data sizes.
    struct Builder {
        version: u32,
        kvs: Vec<u8>,
        n_kvs: u64,
        tensors: Vec<(String, Vec<u64>, u32, u64)>, // name, ne (innermost first), type, nbytes
        alignment: u64,
    }

    impl Builder {
        fn new() -> Self {
            Builder { version: 3, kvs: Vec::new(), n_kvs: 0, tensors: Vec::new(), alignment: 32 }
        }
        fn key(&mut self, k: &str, t: u32) {
            self.kvs.extend((k.len() as u64).to_le_bytes());
            self.kvs.extend(k.as_bytes());
            self.kvs.extend(t.to_le_bytes());
            self.n_kvs += 1;
        }
        fn kv_u32(&mut self, k: &str, v: u32) -> &mut Self {
            self.key(k, T_U32);
            self.kvs.extend(v.to_le_bytes());
            self
        }
        fn kv_str(&mut self, k: &str, v: &str) -> &mut Self {
            self.key(k, T_STRING);
            self.kvs.extend((v.len() as u64).to_le_bytes());
            self.kvs.extend(v.as_bytes());
            self
        }
        fn tensor(&mut self, name: &str, ne: &[u64], t: u32, nbytes: u64) -> &mut Self {
            self.tensors.push((name.to_string(), ne.to_vec(), t, nbytes));
            self
        }
        fn build(&self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend(0x4655_4747u32.to_le_bytes());
            out.extend(self.version.to_le_bytes());
            out.extend((self.tensors.len() as u64).to_le_bytes());
            out.extend(self.n_kvs.to_le_bytes());
            out.extend(&self.kvs);
            let mut offset = 0u64;
            for (name, ne, t, nbytes) in &self.tensors {
                out.extend((name.len() as u64).to_le_bytes());
                out.extend(name.as_bytes());
                out.extend((ne.len() as u32).to_le_bytes());
                for d in ne {
                    out.extend(d.to_le_bytes());
                }
                out.extend(t.to_le_bytes());
                out.extend(offset.to_le_bytes());
                offset = align_up(offset + nbytes, self.alignment).unwrap();
            }
            while out.len() as u64 % self.alignment != 0 {
                out.push(0);
            }
            for (_, _, _, nbytes) in &self.tensors {
                let start = out.len();
                out.resize(start + *nbytes as usize, 0xAB);
                while out.len() as u64 % self.alignment != 0 {
                    out.push(0);
                }
            }
            out
        }
    }

    fn valid() -> Builder {
        let mut b = Builder::new();
        b.kv_str("general.architecture", "qwen3").kv_u32("qwen3.block_count", 28);
        b.tensor("w.f32", &[3, 2], 0, 24).tensor("w.q8", &[64, 2], 8, 4 * 34);
        b
    }

    #[test]
    fn valid_file_reads_back() {
        let h = parse(&valid().build()).unwrap();
        assert_eq!(h.version, 3);
        assert_eq!(h.alignment, 32);
        assert_eq!(h.data_offset % 32, 0);
        assert_eq!(h.metadata.len(), 2);
        assert_eq!(h.metadata[0].value, Value::Str(b"qwen3".to_vec()));
        assert_eq!(h.metadata[1].value, Value::Uint(28));
        assert_eq!(h.tensors.len(), 2);
        assert_eq!(h.tensors[0].shape, vec![2, 3]);
        assert_eq!(h.tensors[1].nbytes, 136);
        assert_eq!(h.tensors[0].offset, h.data_offset);
    }

    #[test]
    fn outer_dims_of_one_are_dropped() {
        // llama.cpp writes four dims for every tensor since its pull request 31845.
        for (ne, shape) in [
            (&[256, 3, 1, 1][..], &[3, 256][..]),
            (&[256, 1, 1, 1], &[256]),
            (&[256, 1], &[256]),
            (&[1, 1, 1, 1], &[1]),
            (&[1, 256, 1, 1], &[256, 1]),
            (&[256, 1, 3, 1], &[3, 1, 256]),
        ] {
            let nbytes = ne.iter().product::<u64>() * 4;
            let mut b = Builder::new();
            b.tensor("w", ne, 0, nbytes);
            let h = parse(&b.build()).unwrap();
            assert_eq!(h.tensors[0].shape, shape, "{ne:?}");
            assert_eq!(h.tensors[0].nbytes, nbytes);
        }
        for ne in [[64, 0, 1, 1], [64, 1, 1, 0]] {
            let mut b = Builder::new();
            b.tensor("w", &ne, 0, 0);
            let e = parse(&b.build()).unwrap_err();
            assert_eq!(e.message, "tensor 'w': dim 0 is 0 or makes the size overflow", "{ne:?}");
        }
    }

    #[test]
    fn every_truncation_is_refused() {
        let bytes = valid().build();
        let h = parse(&bytes).unwrap();
        let last = h.tensors.last().unwrap();
        let data_end = (last.offset + last.nbytes) as usize;
        assert!(parse(&bytes[..data_end]).is_ok());
        for n in 0..data_end {
            assert!(parse(&bytes[..n]).is_err(), "prefix of {n} bytes was accepted");
        }
    }

    #[test]
    fn bad_magic_and_versions() {
        let mut bytes = valid().build();
        bytes[0] = b'X';
        assert_eq!(parse(&bytes).unwrap_err().kind, ErrorKind::Parse);
        for v in [0u32, 1, 4, 0x0300_0000] {
            let mut b = valid();
            b.version = v;
            assert_eq!(parse(&b.build()).unwrap_err().kind, ErrorKind::Unsupported, "version {v}");
        }
    }

    #[test]
    fn caps_and_overflow() {
        let mut bytes = valid().build();
        bytes[8..16].copy_from_slice(&(1u64 << 40).to_le_bytes()); // tensor count
        assert_eq!(parse(&bytes).unwrap_err().kind, ErrorKind::OutOfRange);
        let mut b = valid();
        b.tensor("huge", &[u64::MAX / 2, 4], 0, 0);
        assert_eq!(parse(&b.build()).unwrap_err().kind, ErrorKind::OutOfRange);
        let mut b = valid();
        b.tensor("rank5", &[1, 1, 1, 1, 1], 0, 4);
        let e = parse(&b.build()).unwrap_err();
        assert_eq!(e.kind, ErrorKind::OutOfRange);
        assert_eq!(e.message, "tensor 'rank5': rank 5 is not 1..4");
    }

    #[test]
    fn bad_alignment_and_types() {
        let mut b = valid();
        b.kv_u32("general.alignment", 48);
        assert_eq!(parse(&b.build()).unwrap_err().kind, ErrorKind::OutOfRange);
        let mut b = valid();
        b.tensor("w.unknown", &[32], 99, 32);
        let e = parse(&b.build()).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Unsupported);
        assert_eq!(e.message, "tensor 'w.unknown': unknown ggml type id 99");
        let mut b = valid();
        b.tensor("w.q8bad", &[33], 8, 34);
        assert_eq!(parse(&b.build()).unwrap_err().kind, ErrorKind::OutOfRange);
    }

    #[test]
    fn duplicate_and_bad_keys() {
        let mut b = valid();
        b.kv_u32("qwen3.block_count", 1);
        let e = parse(&b.build()).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Parse);
        assert_eq!(e.message, "duplicate metadata key 'qwen3.block_count'");
        let mut b = valid();
        b.kv_u32("bad\u{1}key", 1);
        assert_eq!(parse(&b.build()).unwrap_err().kind, ErrorKind::Parse);
    }

    #[test]
    fn string_array_reads_back() {
        let items: [&[u8]; 5] = [b"", b"ab", b"", b"\xFFc", b""];
        let mut b = Builder::new();
        b.key("tokenizer.ggml.tokens", T_ARRAY);
        b.kvs.extend(T_STRING.to_le_bytes());
        b.kvs.extend((items.len() as u64).to_le_bytes());
        for s in items {
            b.kvs.extend((s.len() as u64).to_le_bytes());
            b.kvs.extend(s);
        }
        let h = parse(&b.build()).unwrap();
        let Value::Strs(list) = &h.metadata[0].value else { panic!("not a string array") };
        assert!(list.iter().eq(items));
    }

    #[test]
    fn lying_array_count_fails_without_allocating() {
        let mut b = Builder::new();
        b.key("tokenizer.ggml.tokens", T_ARRAY);
        b.kvs.extend(T_STRING.to_le_bytes());
        b.kvs.extend((caps::MAX_ARRAY_ITEMS).to_le_bytes());
        let e = parse(&b.build()).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Parse);
        assert!(e.message.starts_with("metadata 'tokenizer.ggml.tokens': truncated at byte"));
    }

    #[test]
    fn stops_reading_at_the_header_cap() {
        // Entries of 16 MiB: the seventh crosses the cap, the bad key of the eighth is not seen.
        let mut b = Builder::new();
        let text = "\0".repeat(caps::MAX_STRING_BYTES as usize);
        for key in ["1", "2", "3", "4", "5", "6", "7", "\u{1}"] {
            b.kv_str(key, &text);
        }
        let e = parse(&b.build()).unwrap_err();
        assert_eq!(e.kind, ErrorKind::OutOfRange);
        assert!(e.message.starts_with("metadata '7': header goes over the 100 MB cap at byte"));
    }

    #[test]
    fn garbage_never_panics() {
        // A cheap deterministic sweep: every single-byte change of a valid file.
        let bytes = valid().build();
        for i in 0..bytes.len().min(400) {
            for v in [0u8, 1, 0x7F, 0x80, 0xFF] {
                let mut m = bytes.clone();
                m[i] = v;
                let _ = parse(&m);
            }
        }
    }
}
