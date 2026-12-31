/* SPDX-License-Identifier: Apache-2.0 */
/*
 * ulie_gguf.h: C API of the safe-Rust GGUF header parser (RFC-0004, D41, issue #92).
 *
 * The parser lives in the crate src/loader/gguf/rust (safe Rust, no unsafe, std only); the
 * functions below are exported by the Rust shim's static library, under the rules of
 * ulie_tok.h: plain C types, a ulie_tok_status from every function (0 is success), the message
 * of a failed call in ulie_tok_last_error(), and no Rust panic crossing the border.
 *
 * The result has the same content as the C++ parser's GgufHeader: metadata and tensors in file
 * order, tensor shapes row-major (outermost first), tensor offsets absolute in the file.
 * Strings are bytes with a length; they are not NUL-terminated.
 */
#ifndef ULIE_GGUF_H
#define ULIE_GGUF_H

#include <stddef.h>
#include <stdint.h>

#include "ulie_tok.h"

#ifdef __cplusplus
extern "C" {
#endif

/* UlieGgufValue.kind */
#define ULIE_GGUF_UINT 0
#define ULIE_GGUF_INT 1
#define ULIE_GGUF_FLOAT 2
#define ULIE_GGUF_BOOL 3
#define ULIE_GGUF_STRING 4
#define ULIE_GGUF_ARRAY_UINT 5   /* items: uint64_t[n_items] */
#define ULIE_GGUF_ARRAY_INT 6    /* items: int64_t[n_items] */
#define ULIE_GGUF_ARRAY_FLOAT 7  /* items: double[n_items] */
#define ULIE_GGUF_ARRAY_BOOL 8   /* items: uint8_t[n_items], each 0 or 1 */
#define ULIE_GGUF_ARRAY_STRING 9 /* items: UlieGgufString[n_items] */

typedef struct UlieGgufString {
    const char* data;
    size_t len;
} UlieGgufString;

/* One metadata value; which fields are set depends on kind. */
typedef struct UlieGgufValue {
    uint32_t kind;
    uint64_t u;           /* ULIE_GGUF_UINT */
    int64_t i;            /* ULIE_GGUF_INT */
    double f;             /* ULIE_GGUF_FLOAT (f32 values widened) */
    uint8_t b;            /* ULIE_GGUF_BOOL, 0 or 1 */
    const char* str_data; /* ULIE_GGUF_STRING */
    size_t str_len;
    const void* items; /* ULIE_GGUF_ARRAY_* */
    size_t n_items;
} UlieGgufValue;

typedef struct UlieGgufKv {
    const char* key;
    size_t key_len;
    UlieGgufValue value;
} UlieGgufKv;

typedef struct UlieGgufTensor {
    const char* name;
    size_t name_len;
    uint32_t ggml_type;
    uint32_t n_dims; /* 1..4 */
    int64_t dims[4]; /* row-major, outermost first, no outer dim of 1 unless n_dims is 1;
                        dims[n_dims..] are 0 */
    uint64_t offset; /* absolute byte position in the file */
    uint64_t nbytes;
} UlieGgufTensor;

typedef struct UlieGgufHeader {
    uint32_t version;
    uint64_t alignment;
    uint64_t data_offset; /* first byte of the data section */
    const UlieGgufKv* kvs;
    size_t n_kvs;
    const UlieGgufTensor* tensors;
    size_t n_tensors;
} UlieGgufHeader;

/* The parser's caps (ADR-0020), for checking against the C++ constants. */
typedef struct UlieGgufCaps {
    uint64_t max_header_bytes;
    uint64_t max_tensors;
    uint64_t max_keys;
    uint64_t max_key_bytes;
    uint64_t max_string_bytes;
    uint64_t max_array_items;
    uint64_t max_name_bytes;
    uint32_t max_dims;
    uint64_t default_alignment;
    uint64_t max_alignment;
} UlieGgufCaps;

/*
 * Parses and checks a whole GGUF file held in memory (len bytes at data; only read during the
 * call). On success *out owns the result: free it with ulie_gguf_header_free. On failure *out is
 * NULL and the status is ULIE_TOK_ERR_PARSE (malformed, truncated, duplicates),
 * ULIE_TOK_ERR_OUT_OF_RANGE (caps, overflow, bad offsets), ULIE_TOK_ERR_UNSUPPORTED (version,
 * unknown type id or value type) or ULIE_TOK_ERR_INVALID_ARGUMENT (NULL arguments).
 */
ulie_tok_status ulie_gguf_parse(const uint8_t* data, size_t len, UlieGgufHeader** out);

/* Frees a header from ulie_gguf_parse. NULL is a no-op. */
void ulie_gguf_header_free(UlieGgufHeader* header);

ulie_tok_status ulie_gguf_caps(UlieGgufCaps* out);

#ifdef __cplusplus
}
#endif

#endif /* ULIE_GGUF_H */
