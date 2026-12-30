// SPDX-License-Identifier: Apache-2.0
//! libFuzzer target for `ulie_gguf::parse` alone (RFC-0004, issue #151). Here libFuzzer sees the
//! coverage inside the Rust parser, which the C++ target `gguf_diff_fuzz` does not.
//!
//! Any input gives a header or an error: no panic, no hang (`-timeout`), and never more memory
//! than a fixed multiple of the file. The promises for an accepted file are checked as well.

#![no_main]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use libfuzzer_sys::fuzz_target;
use ulie_gguf::{caps, ggml_type, parse, Header, Value};

/// The system allocator, counting the bytes in use and their peak.
struct Counting;

static USED: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to the system allocator unchanged; the counters do not touch memory.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let used = USED.fetch_add(layout.size(), Relaxed) + layout.size();
        PEAK.fetch_max(used, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The parser may use this many bytes per byte of the file, plus a constant. The dearest input is
/// a run of tiny metadata entries: an entry of 14 bytes becomes a 56-byte `Kv`, a copy of its key
/// in the set of seen keys, and both containers double as they grow.
const BYTES_PER_FILE_BYTE: usize = 32;
const CONSTANT_BYTES: usize = 4096;

fuzz_target!(|file: &[u8]| {
    let before = USED.load(Relaxed);
    PEAK.store(before, Relaxed);
    let result = parse(file);
    let peak = PEAK.load(Relaxed) - before;
    let limit = file.len() * BYTES_PER_FILE_BYTE + CONSTANT_BYTES;
    assert!(peak <= limit, "{peak} bytes in use for a file of {} bytes", file.len());
    if let Ok(header) = result {
        check(file, &header);
    }
});

fn check(file: &[u8], h: &Header) {
    let file_size = file.len() as u64;
    assert!(h.version == 2 || h.version == 3);
    assert!(h.alignment.is_power_of_two() && h.alignment <= caps::MAX_ALIGNMENT);
    assert!(h.data_offset <= file_size && h.data_offset <= caps::MAX_HEADER_BYTES + h.alignment);
    assert_eq!(h.data_offset % h.alignment, 0);

    for (i, kv) in h.metadata.iter().enumerate() {
        assert!(!kv.key.is_empty() && kv.key.iter().all(|b| (0x20..=0x7E).contains(b)));
        assert!(h.metadata[..i].iter().all(|other| other.key != kv.key), "a key twice");
        if let Value::Strs(items) = &kv.value {
            assert!(items.iter().map(<[u8]>::len).sum::<usize>() <= file.len());
        }
    }

    // The tensors fill the data section: in offset order each one starts where the previous one
    // ends, rounded up to the alignment, and nothing but padding follows the last.
    let mut tensors: Vec<_> = h.tensors.iter().collect();
    tensors.sort_by_key(|t| t.offset);
    let mut next = h.data_offset;
    for t in tensors {
        assert!(!t.name.is_empty() && t.name.len() as u64 <= caps::MAX_NAME_BYTES);
        assert_eq!(t.offset, next);
        let ty = ggml_type(t.ggml_type).expect("an unknown type was accepted");
        let (elements, bytes) = (u64::from(ty.block_elements), u64::from(ty.block_bytes));
        assert!((1..=4).contains(&t.shape.len()) && t.shape.iter().all(|&d| d >= 1));
        assert!(t.shape.len() == 1 || t.shape[0] != 1, "an outer dim of 1 is left");
        assert_eq!(t.shape[t.shape.len() - 1] as u64 % elements, 0);
        let count = t.shape.iter().map(|&d| d as u64).product::<u64>();
        assert_eq!(t.nbytes, count / elements * bytes);
        assert!(t.nbytes <= file_size - t.offset);
        next = (t.offset + t.nbytes).next_multiple_of(h.alignment);
    }
    assert!(file_size <= next);
}
