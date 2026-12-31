/* SPDX-License-Identifier: Apache-2.0 */
/* ulie_tok.h: C API of the ULIE tokenizer shim, a small Rust crate over Hugging Face tokenizers
 * (pinned in Cargo.lock) and, pending RFC-0001, the minijinja chat template engine.
 *
 * Rules (docs/design/modules/tokenizer.md, ADR-0006):
 * - Plain C types only. Every function returns a ulie_tok_status; 0 is success.
 * - No Rust panic crosses this border: each function catches it and returns ULIE_TOK_ERR_PANIC.
 * - Every pointer argument is checked; NULL where a value is needed is
 * ULIE_TOK_ERR_INVALID_ARGUMENT.
 * - Buffers returned through UlieTokIds / UlieTokString belong to the caller, who frees them with
 *   ulie_tok_ids_free / ulie_tok_string_free (never with free()). Freeing a zeroed struct is a
 * no-op.
 * - After an error, ulie_tok_last_error() returns a message for the calling thread. It stays valid
 *   until the next shim call on the same thread.
 * - Handles are immutable after creation and may be used from several threads at once.
 */
#ifndef ULIE_TOK_H
#define ULIE_TOK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t ulie_tok_status;

#define ULIE_TOK_OK 0
#define ULIE_TOK_ERR_INVALID_ARGUMENT 1 /* NULL pointer, bad UTF-8, id out of range, bad limits */
#define ULIE_TOK_ERR_NOT_FOUND 2        /* file or token does not exist */
#define ULIE_TOK_ERR_IO 3               /* file could not be read */
#define ULIE_TOK_ERR_PARSE 4            /* tokenizer.json or template source is malformed */
#define ULIE_TOK_ERR_ENCODE 5           /* the tokenizer failed to encode or decode */
#define ULIE_TOK_ERR_TEMPLATE 6         /* template render error, including raise_exception() */
#define ULIE_TOK_ERR_LIMIT_STEPS 7      /* template render used up its step budget (fuel) */
#define ULIE_TOK_ERR_LIMIT_OUTPUT 8     /* template output passed max_output_bytes */
#define ULIE_TOK_ERR_LIMIT_TIME 9       /* template render passed max_millis */
#define ULIE_TOK_ERR_PANIC 10           /* a Rust panic was caught; a shim bug */
#define ULIE_TOK_ERR_OUT_OF_RANGE 11    /* a size or count is over a cap or overflows (GGUF) */
#define ULIE_TOK_ERR_UNSUPPORTED 12     /* valid but unsupported input (GGUF version, type id) */

typedef struct UlieTok UlieTok;
typedef struct UlieChatTemplate UlieChatTemplate;

/* Token ids owned by the caller. */
typedef struct UlieTokIds {
    uint32_t* ids;
    size_t len;
} UlieTokIds;

/* UTF-8 text owned by the caller, NUL-terminated (len excludes the NUL). */
typedef struct UlieTokString {
    char* data;
    size_t len;
} UlieTokString;

/* Limits for one template render (ADR-0020). Each value must be greater than 0. */
typedef struct UlieChatRenderLimits {
    uint64_t max_steps;        /* minijinja fuel: instructions the render may run */
    uint64_t max_output_bytes; /* bytes of rendered text */
    uint64_t max_millis;       /* wall time; checked while values are printed, serialized or
                                  measured, after every call and at the end */
} UlieChatRenderLimits;

/* Message for the last failed call on this thread; "" if none. Never NULL. */
const char* ulie_tok_last_error(void);

/* Shim and library versions, for logs: "ulie_tok_shim 0.1.0; tokenizers 0.23.2; minijinja ...". */
const char* ulie_tok_version(void);

void ulie_tok_ids_free(UlieTokIds* ids);
void ulie_tok_string_free(UlieTokString* str);

/* ---- Tokenizer ------------------------------------------------------------------------------ */

/* Loads a tokenizer.json file. path is UTF-8, path_len bytes (no NUL needed). */
ulie_tok_status ulie_tok_create_from_file(const char* path, size_t path_len, UlieTok** out);
/* Parses tokenizer.json content from memory. */
ulie_tok_status ulie_tok_create_from_bytes(const uint8_t* data, size_t len, UlieTok** out);
void ulie_tok_free(UlieTok* tok);

/* Encodes UTF-8 text. add_special != 0 adds the post-processor tokens (BOS for Llama 3). */
ulie_tok_status ulie_tok_encode(const UlieTok* tok, const char* text, size_t len, int add_special,
                                UlieTokIds* out);
/* A lower bound for the number of ids that encoding `text` gives, found without tokenizing it: *out
 * is never above the real number. 0 for a tokenizer that has no such bound (see min_tokens.rs). */
ulie_tok_status ulie_tok_min_tokens(const UlieTok* tok, const char* text, size_t len, size_t* out);

/* Decodes ids to text. Every id must be < ulie_tok_vocab_size(tok). Incomplete UTF-8 at the end
 * becomes U+FFFD, exactly as Hugging Face decode does. */
ulie_tok_status ulie_tok_decode(const UlieTok* tok, const uint32_t* ids, size_t n, int skip_special,
                                UlieTokString* out);
/* ULIE_TOK_ERR_NOT_FOUND when the token is not in the vocabulary (no message is set). */
ulie_tok_status ulie_tok_token_to_id(const UlieTok* tok, const char* token, size_t len,
                                     uint32_t* out_id);
ulie_tok_status ulie_tok_id_to_token(const UlieTok* tok, uint32_t id, UlieTokString* out);
/* Vocabulary size including added tokens; 0 when tok is NULL. */
size_t ulie_tok_vocab_size(const UlieTok* tok);
/* Ids of all added tokens marked special, ascending. */
ulie_tok_status ulie_tok_special_ids(const UlieTok* tok, UlieTokIds* out);

/* ---- Chat template (minijinja; dependency pending RFC-0001) ---------------------------------- */

/* Compiles a template source. The source must come from the model's files, never a request. It is
 * not trusted: over 64 KiB, or with an expression or elif chain of more than 500 parts, it is
 * ULIE_TOK_ERR_PARSE. A handle may be used by many threads at once. */
ulie_tok_status ulie_chat_template_create(const char* source, size_t len, UlieChatTemplate** out);
void ulie_chat_template_free(UlieChatTemplate* tmpl);

/* Renders with a JSON object as the context (messages, add_generation_prompt, bos_token, ...).
 * now_unix_seconds >= 0 fixes the clock used by strftime_now(); < 0 uses the system clock (UTC). */
ulie_tok_status ulie_chat_template_render(const UlieChatTemplate* tmpl, const char* context_json,
                                          size_t context_len, const UlieChatRenderLimits* limits,
                                          int64_t now_unix_seconds, UlieTokString* out);

#ifdef __cplusplus
}
#endif

#endif /* ULIE_TOK_H */
