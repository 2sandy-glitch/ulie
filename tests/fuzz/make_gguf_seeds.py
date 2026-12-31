#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the GGUF seed corpus, tests/fuzz/corpus/gguf/ (issues #92, #151).

Each seed is one small file with one property. valid_* seeds are accepted: the fuzzers start from
them. bad_* seeds are refused: the patterns of 13 published vulnerabilities in other GGUF readers (the
CVE stands above each), and the other rules of the format, one by one.
tests/unit/loader/gguf_seed_corpus_test.cpp holds the expected error class of every seed and runs
both header parsers on it. The files have no extension, because .gitignore hides *.gguf.

Usage: python3 tests/fuzz/make_gguf_seeds.py [OUTPUT_DIR]   (Python 3.10+, standard library only)
"""

import pathlib
import struct
import sys

U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
SCALAR = {U8: "B", I8: "b", U16: "H", I16: "h", U32: "I", I32: "i", F32: "f", BOOL: "B",
          U64: "Q", I64: "q", F64: "d"}
# ggml type id: (elements per block, bytes per block), the types ULIE knows (gguf_types.cpp).
TYPES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
         9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
         14: (256, 210), 15: (256, 292), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8),
         28: (1, 8), 30: (1, 2)}
T_F32, T_Q4_K, T_I8, T_I64 = 0, 12, 24, 27
U64_MAX = 2**64 - 1


def string(s, length=None):
    raw = s if isinstance(s, bytes) else s.encode()
    return struct.pack("<Q", len(raw) if length is None else length) + raw


def scalar(t, v):
    return string(v) if t == STRING else struct.pack("<" + SCALAR[t], v)


def array(t, items, count=None):
    head = struct.pack("<IQ", t, len(items) if count is None else count)
    return head + b"".join(scalar(t, v) for v in items)


def kv(key, t, value):
    return string(key) + struct.pack("<I", t) + (value if t == ARRAY else scalar(t, value))


def tensor(name, ne, t, offset, rank=None):
    dims = b"".join(struct.pack("<Q", d) for d in ne)
    return string(name) + struct.pack("<I", len(ne) if rank is None else rank) + dims + \
        struct.pack("<IQ", t, offset)


def pad(n, alignment):
    return (n + alignment - 1) // alignment * alignment


def file(kvs=(), tensors=(), data=0, alignment=32, version=3, magic=b"GGUF", n_kv=None,
         n_tensors=None):
    """The header from ready-made entries, padding, then `data` bytes of data section."""
    out = magic + struct.pack("<IQQ", version, len(tensors) if n_tensors is None else n_tensors,
                              len(kvs) if n_kv is None else n_kv)
    out += b"".join(kvs) + b"".join(tensors)
    out += bytes(pad(len(out), alignment) - len(out))
    return out + bytes(i & 0xFF for i in range(data))


def one(ne, t=T_F32, offset=0, data=32, name="w", rank=None):
    """A file with one tensor; the defaults of the callers make exactly one thing wrong."""
    return file(tensors=[tensor(name, ne, t, offset, rank)], data=data)


def with_kv(*entries):
    """A valid one-tensor file with these metadata entries."""
    return file(kvs=list(entries), tensors=[tensor("w", [8], T_F32, 0)], data=32)


def all_values():
    nan = float("nan")
    signalling = string("v.f32.nan.signalling") + struct.pack("<II", F32, 0x7F800001)
    kvs = [kv("v.u8", U8, 255), kv("v.i8", I8, -128), kv("v.u16", U16, 65535),
           kv("v.i16", I16, -32768), kv("v.u32", U32, 2**32 - 1), kv("v.i32", I32, -(2**31)),
           kv("v.f32", F32, 1.5), kv("v.f32.nan", F32, nan), signalling, kv("v.bool", BOOL, 1),
           kv("v.string", STRING, "text"), kv("v.string.empty", STRING, ""),
           kv("v.string.bytes", STRING, b"\x00\xff\xfe\n"), kv("v.u64", U64, U64_MAX),
           kv("v.i64", I64, -(2**63)), kv("v.f64", F64, -0.0), kv("v.f64.nan", F64, nan)]
    values = {U8: [0, 255], I8: [-128, 127], U16: [1], I16: [-1], U32: [2], I32: [-2],
              F32: [0.5, nan], BOOL: [0, 1, 1], STRING: ["a", "", "bc"], U64: [U64_MAX],
              I64: [-1], F64: [1e300, nan]}
    kvs += [kv(f"a.{t}", ARRAY, array(t, items)) for t, items in values.items()]
    kvs.append(kv("a.empty", ARRAY, array(STRING, [])))
    return file(kvs=kvs)


def all_tensor_types():
    offset, infos = 0, []
    for t, (elements, size) in TYPES.items():
        infos.append(tensor(f"t{t}", [elements], t, offset))
        offset += pad(size, 8)
    return file(kvs=[kv("general.alignment", U32, 8)], tensors=infos, data=offset, alignment=8)


def model(dims=1):
    """The shape of a real model file: architecture keys, a vocabulary, two weights. Weights with
    fewer than `dims` dims get outer dims of 1."""
    kvs = [kv("general.architecture", STRING, "qwen3"), kv("qwen3.block_count", U32, 1),
           kv("qwen3.rope.freq_base", F32, 1e6),
           kv("tokenizer.ggml.tokens", ARRAY, array(STRING, ["a", "b", "<|im_end|>"])),
           kv("tokenizer.ggml.token_type", ARRAY, array(I32, [1, 1, 3]))]
    weights = [("token_embd.weight", [256, 3], T_Q4_K, 0),
               ("output_norm.weight", [256], T_F32, 448)]
    return file(kvs=kvs, data=448 + 1024,
                tensors=[tensor(n, ne + [1] * (dims - len(ne)), t, at) for n, ne, t, at in weights])


def seeds():
    ok = [tensor("w", [8], T_F32, 0)]
    out = {
        # --- accepted
        "valid_empty": file(),
        "valid_model": model(),
        "valid_all_values": all_values(),
        "valid_all_tensor_types": all_tensor_types(),
        "valid_version_2": file(tensors=ok, data=32, version=2),
        "valid_rank_4": one([2, 1, 2, 2]),
        # Four dims for every weight: llama.cpp since its pull request 31845 (December 2026)
        "valid_model_four_dims": model(dims=4),
        "valid_dims_all_one": one([1, 1, 1, 1]),
        "valid_outer_dim_one": one([8, 1]),
        "valid_inner_dim_one": one([1, 8, 1, 1]),
        "valid_alignment_1": file(kvs=[kv("general.alignment", U32, 1)], data=5 + 4, alignment=1,
                                  tensors=[tensor("a", [5], T_I8, 0), tensor("b", [1], T_F32, 5)]),
        "valid_alignment_64": file(kvs=[kv("general.alignment", U32, 64)], data=128, alignment=64,
                                   tensors=[tensor("a", [1], T_F32, 0), tensor("b", [1], T_F32, 64)]),
        "valid_offsets_out_of_order": file(tensors=[tensor("second", [8], T_F32, 32),
                                                    tensor("first", [8], T_F32, 0)], data=64),
        "valid_no_final_padding": one([3], data=12),
        "valid_name_63_bytes": one([8], name="n" * 63),
        # A reader that keeps names as C strings takes these two for one tensor (llama.cpp's pull
        # request 33355). ULIE compares whole names; the model check refuses the second one.
        "valid_name_nul": file(tensors=[tensor("w", [8], T_F32, 0),
                                        tensor("w\0x", [8], T_F32, 32)], data=64),
        "valid_key_characters": with_kv(kv(bytes(range(0x20, 0x7F)), U8, 0)),
        "valid_string_ends_the_file": file(kvs=[kv("k", STRING, "x" * 19)]),
        "valid_empty_strings_end_the_file": file(kvs=[kv("8 bytes.", ARRAY,
                                                         array(STRING, [""] * 9))]),
        # --- counts and lengths whose size in memory wraps around 2^64
        # CVE-2024-25664 (its published count), CVE-2024-23605: n_kv * sizeof(entry)
        "bad_kv_count_wraps": file(tensors=ok, data=32, n_kv=0x55555555555555A),
        "bad_kv_count_over_cap": file(tensors=ok, data=32, n_kv=2**20 + 1),
        "bad_kv_count_at_cap": file(tensors=ok, data=32, n_kv=2**20),
        # CVE-2024-25666, CVE-2024-21836: n_tensors * sizeof(entry)
        "bad_tensor_count_wraps": file(tensors=ok, data=32, n_tensors=2**60 + 1),
        "bad_tensor_count_over_cap": file(tensors=ok, data=32, n_tensors=2**20 + 1),
        "bad_tensor_count_at_cap": file(tensors=ok, data=32, n_tensors=2**20),
        # CVE-2024-25665, CVE-2024-23496: a string of 2^64 - 1 bytes, length + 1 is 0
        "bad_key_length_wraps": with_kv(string("k", U64_MAX) + struct.pack("<IB", U8, 0)),
        "bad_string_length_wraps": with_kv(string("k") + struct.pack("<I", STRING) +
                                           string("v", U64_MAX)),
        "bad_string_length_over_cap": with_kv(string("k") + struct.pack("<I", STRING) +
                                              string("v", 2**24 + 1)),
        "bad_string_length_at_cap": with_kv(string("k") + struct.pack("<I", STRING) +
                                            string("v", 2**24)),
        "bad_name_length_wraps": file(tensors=[string("w", U64_MAX) + ok[0][9:]], data=32),
        # CVE-2024-25667, CVE-2024-21825: count * item size, with 8-byte items
        "bad_array_count_wraps": with_kv(kv("k", ARRAY, array(U64, [1, 2], 2**61 + 2))),
        # CVE-2024-25668: count * sizeof(string)
        "bad_string_array_count_wraps": with_kv(kv("k", ARRAY, array(STRING, ["a"], 2**60 + 1))),
        "bad_array_count_over_cap": with_kv(kv("k", ARRAY, array(U8, [1], 2**24 + 1))),
        "bad_array_count_lies": with_kv(kv("k", ARRAY, array(U8, [1], 2**24))),
        "bad_string_array_count_lies": file(kvs=[kv("8 bytes.", ARRAY,
                                                    array(STRING, [""] * 9, 10))]),
        "bad_array_string_over_cap": with_kv(kv("k", ARRAY, struct.pack("<IQ", STRING, 1) +
                                                string("v", 2**24 + 1))),
        "bad_array_string_at_cap": with_kv(kv("k", ARRAY, struct.pack("<IQ", STRING, 1) +
                                              string("v", 2**24))),
        # The item type indexes a table of sizes (no CVE id; reported with CVE-2024-25664).
        "bad_array_item_type": with_kv(kv("k", ARRAY, struct.pack("<IQ", 13, 1) + b"\1")),
        "bad_array_item_type_max": with_kv(kv("k", ARRAY, struct.pack("<IQ", 2**32 - 1, 1))),
        "bad_array_nested": with_kv(kv("k", ARRAY, struct.pack("<IQ", ARRAY, 1) + array(U8, [1]))),
        # --- tensor shapes
        # CVE-2024-21802: more dims than the fixed array holds
        "bad_rank_5": one([1, 1, 1, 1, 8]),
        "bad_rank_max": one([8], rank=2**32 - 1),
        "bad_rank_0": one([]),
        "bad_dim_0": one([8, 0]),
        "bad_dim_0_of_four": one([64, 0, 1, 1]),
        "bad_outer_dim_0": one([8, 1, 1, 0]),
        "bad_outer_dims_of_one": one([8, 1, 1, 1, 1]),  # rank 5, though four of the dims are 1
        "bad_dim_over_int64": one([2**63]),
        "bad_dims_product_wraps": one([2**32, 2**32], T_I8),
        "bad_byte_size_wraps": one([2**62]),
        # CVE-2025-53630 (the two published tensors): the sum of the padded sizes wraps
        "bad_sizes_sum_wraps": file(tensors=[
            tensor("tensor_A", [14987979559889010688 // 4], T_F32, 0),
            tensor("tensor_B", [3458764513820541952 // 4], T_F32, 14987979559889010688)], data=1024),
        # CVE-2026-27940: the sum stays just below 2^64 and wraps when more is added
        "bad_sizes_sum_near_max": file(tensors=[tensor("a", [2**63 - 2], T_I8, 0),
                                                tensor("b", [2**63 - 34], T_I8, 2**63)], data=2048),
        # CVE-2026-116840: 2^64 - 16 bytes, padding to the alignment wraps to 0
        "bad_size_padding_wraps": one([4, 2**30 - 1, 2**30 + 1, 1], data=0),
        # --- offsets
        # The second tensor's offset plus its size, 32 + (2^64 - 32), wraps to 0.
        "bad_offset_plus_size_wraps": file(tensors=[ok[0], tensor("b", [2**61 - 4], T_I64, 32)],
                                           data=64),
        "bad_offset_past_end": one([8], offset=2**40),
        "bad_offset_near_max": one([8], offset=2**64 - 32),
        "bad_offset_misaligned": file(tensors=[ok[0], tensor("b", [8], T_F32, 36)], data=68),
        "bad_offsets_overlap": file(tensors=[tensor("a", [16], T_F32, 0),
                                             tensor("b", [8], T_F32, 32)], data=64),
        "bad_offsets_equal": file(tensors=[ok[0], tensor("b", [8], T_F32, 0)], data=32),
        "bad_offsets_gap": file(tensors=[ok[0], tensor("b", [8], T_F32, 64)], data=96),
        "bad_data_truncated": one([8], data=31),
        "bad_trailing_bytes": one([8], data=64),
        "bad_alignment_0": with_kv(kv("general.alignment", U32, 0)),
        "bad_alignment_3": with_kv(kv("general.alignment", U32, 3)),
        "bad_alignment_top_bit": with_kv(kv("general.alignment", U32, 2**31)),
        "bad_alignment_over_cap": with_kv(kv("general.alignment", U32, 2**21)),
        "bad_alignment_at_cap": with_kv(kv("general.alignment", U32, 2**20)),
        "bad_alignment_type": with_kv(kv("general.alignment", U64, 32)),
        # --- the rest of the format's rules
        "bad_magic": file(magic=b"GGML"),
        "bad_version_1": file(version=1),
        "bad_version_4": file(version=4),
        "bad_version_big_endian": file(version=3 << 24),
        "bad_value_type": with_kv(string("k") + struct.pack("<IB", 13, 0)),
        "bad_bool": with_kv(kv("k", BOOL, 2)),
        "bad_key_empty": with_kv(kv("", U8, 0)),
        "bad_key_not_ascii": with_kv(kv("k\xe9", U8, 0)),
        "bad_key_control": with_kv(kv("k\x1f", U8, 0)),
        "bad_key_delete": with_kv(kv("k\x7f", U8, 0)),
        "bad_key_nul": with_kv(kv("k", U8, 0), kv("k\0x", U8, 0)),
        "bad_key_over_cap": with_kv(string("k", 65536) + struct.pack("<IB", U8, 0)),
        "bad_key_at_cap": with_kv(string("k", 65535) + struct.pack("<IB", U8, 0)),
        "bad_key_duplicate": with_kv(kv("k", U8, 0), kv("k", U8, 1)),
        "bad_name_empty": one([8], name=""),
        "bad_name_64_bytes": one([8], name="n" * 64),
        "bad_name_duplicate": file(tensors=[ok[0], tensor("w", [8], T_F32, 32)], data=64),
        "bad_tensor_type_removed": one([8], t=4),
        "bad_tensor_type_unknown": one([8], t=2**32 - 1),
        "bad_block_multiple": one([100], t=T_Q4_K, data=160),
        "bad_index_truncated": file(tensors=ok)[:60],
    }
    return out


def main():
    default = pathlib.Path(__file__).resolve().parent / "corpus" / "gguf"
    folder = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else default
    folder.mkdir(parents=True, exist_ok=True)
    made = seeds()
    for name, data in made.items():
        (folder / name).write_bytes(data)
    print(f"{len(made)} seeds, {sum(map(len, made.values()))} bytes in {folder}")


if __name__ == "__main__":
    main()
