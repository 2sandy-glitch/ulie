# RFCs: how design changes are proposed

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

An RFC (request for comments) is a short design proposal written **before** the code. It says
what should change, why, what else was considered and how it will be tested. This process follows
D35 in [../decisions.md](../decisions.md). It is a reduced form of the processes used by
[Rust](https://github.com/rust-lang/rfcs), [Kubernetes KEPs](https://github.com/kubernetes/enhancements/tree/master/keps)
and [PyTorch](https://github.com/pytorch/rfcs), adapted to a project with one maintainer.

## When an RFC is needed

| Needs an RFC | Does not need an RFC |
|---|---|
| A change to an interface others build on: the C API (`include/ulie/`), the HTTP API, config keys, the ops registry or backend interface, `StepPlan`, the KV layout or block hash, the results JSON schema | Bug fixes with a failing test first |
| A new dependency: a library, a `third_party/` entry, a build or CI tool, a new language in the build | A new kernel behind an existing registry entry that passes the kernel twin tests |
| A change to a recorded decision (any Dxx or ADR), including scope moves between releases | A new model in an already supported architecture family |
| A new backend, a new architecture family, a new API family | Refactors with no interface change; docs; tests |
| A change to the test oracle rules (D27) or the release policy | Performance work that keeps all interfaces and passes all gates |

If unsure, open an issue and ask. A missing RFC is a review comment, not a reason to throw work away.

## States

| State | Meaning | Who moves it |
|---|---|---|
| Draft | Being written; not ready for review | Author |
| Review | Complete; open for comments | Author |
| Accepted | Santhosh agreed; work may start | Santhosh |
| Rejected | Turned down, with the reason written in the RFC | Santhosh |
| Postponed | Good idea, wrong time; revisit at a named release | Santhosh |
| Withdrawn | Author dropped it | Author |
| Implemented | Code merged; the RFC links the PRs | Santhosh |
| Superseded by RFC-NNNN | Replaced by a later RFC; file kept | Santhosh |

Rejected, postponed and withdrawn RFCs stay in the folder. The reasoning is worth keeping.

## Steps
1. **Copy** [0000-template.md](0000-template.md) to `NNNN-short-kebab-title.md`, using the next free
   number. Numbers are never reused. Set the state to Draft.
2. **Write** the RFC. Keep it short: most RFCs should fit in 60-150 lines. Link evidence
   (research notes, upstream docs, measurements) instead of copying it.
3. **Open a pull request** that adds only the RFC file, titled `RFC-NNNN: <title>`, with the
   `rfc` label. When the repo is public, also open a tracking issue that links the PR.
4. **Review.** Set the state to Review. While the repo is private, Santhosh may decide the same
   day. Once public, an RFC stays in Review for at least 48 hours so others can comment.
5. **Decide.** Santhosh sets Accepted, Rejected or Postponed and writes the outcome and date in
   the Decision section. Then the PR is merged, whatever the outcome.
6. **Record.** For an accepted RFC, Santhosh adds a Dxx entry to [../decisions.md](../decisions.md).
   If it changes the architecture, he also writes a new ADR or a dated amendment
   ([../adr/README.md](../adr/README.md)). The RFC holds the discussion; the ADR holds the result.
7. **Build.** Implementation PRs link the RFC. Tests from the RFC's test plan land first (D27).
   When the work is merged, the state becomes Implemented.

## Rules for a one-maintainer project
- Santhosh is the only one who accepts, rejects or postpones an RFC ([../../GOVERNANCE.md](../../GOVERNANCE.md)).
- Santhosh writes RFCs for his own changes too. Writing it down is the point, not the approval.
- AI coding agents may draft an RFC when asked. They never set a state other than Draft or Review,
  and never edit the Decision section.
- An accepted RFC can be changed only by a new RFC or by a small dated note that Santhosh adds.
- Urgent fixes (security, broken build) may land first; the RFC follows within a week.

## Index

| RFC | Title | State | Decision |
|---|---|---|---|
| [0000](0000-template.md) | Template | - | - |
| [0001](0001-chat-template-engine.md) | Chat template engine: minijinja inside the Rust tokenizer shim | Accepted | Santhosh, 2026-12-15 (D40) |
| [0002](0002-device-api-copies-pinned-memory.md) | Device API v2: copies, pinned host memory, stream waits | Implemented | Santhosh |
| [0003](0003-load-gpu-blas-at-run-time.md) | Load cuBLAS and hipBLAS at run time | Accepted | Santhosh |
| [0004](0004-gguf-reader-in-safe-rust.md) | GGUF reader in safe Rust | Accepted | Santhosh, 2026-12-15 (D41) |
| [0005](0005-choices-as-sequences.md) | `n` > 1 as separate sequences over shared prompt blocks | Review | - |
| [0006](0006-release-read-tensors.md) | Let a weight source drop tensors that were read | Review | - |
| [0007](0007-int8-weights-at-load-time.md) | INT8 weights made at load time | Review | - |

## Related
- [../decisions.md](../decisions.md): the short decision log (D1-D37)
- [../adr/README.md](../adr/README.md): architecture decision records
- [../../CONTRIBUTING.md](../../CONTRIBUTING.md): how to contribute
