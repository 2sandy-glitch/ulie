# RFC-0006: let a weight source drop tensors that were read

| Field | Value |
|---|---|
| State | Review |
| Author | Santhosh (drafted with an AI coding agent) |
| Created | 2026-12-24 |
| Last updated | 2026-12-24 |
| Target release | v0.2.0 |
| Affects | loader (`include/ulie/loader.h`), models/gpu |
| Changes decisions | none |
| Pull request / tracking issue | #169 (task ST9) |

## Summary
`WeightSource` gets one method, `release(info)`: a hint that the caller has read a tensor and does
not need it in memory now. Mapped file pages then leave the process's resident set.

## Motivation
ST9 uploads 16-bit weights to the GPU without an FP32 host copy. The checkpoint is memory-mapped, so
every page that was read stays in the resident set until the system needs memory. Without the hint
the process still shows the whole file (6 GB for Qwen2.5-3B) as resident memory, which hides the
saving and can count against a container's memory limit.

### Goals
- Keep the resident set small while a large checkpoint goes to a device.

### Non-goals
- Freeing the OS page cache; a later reader still finds the file there.

## Proposal
```cpp
virtual void release(const TensorInfo& info) const noexcept;  // default: does nothing
```
`bytes(info)` stays valid. Reading it again maps the pages back in.

## Design details
`SafetensorsWeights` calls `MappedFile::drop_pages`, which is `madvise(MADV_DONTNEED)` on the
read-only private file mapping, so no data can be lost. The files that were read into memory (the
fallback when mapping fails) are never touched: there the call would erase the data.

### Portability (D23, D31)
| Question | Answer |
|---|---|
| Which backends and devices does it support? | Host code only |
| What is the fallback on a device without that capability? | Does nothing: Windows, and files read into memory |
| Any vendor calls? Only in `src/backends/`? | None |
| Any warp-size or lane-mask assumptions? | None |
| Windows, macOS, arm64 concerns? | Page size is read at run time. macOS has the same call |

## Test plan
| Test | Level | Oracle | Runs in |
|---|---|---|---|
| `WeightSourceModes.ReleasedTensorsStayReadable` (mapped and read modes, foreign tensors) | unit | the file's bytes | CPU CI |
| Peak resident memory of `ulie serve` with Qwen2.5-3B | measurement | target in #169 | owner machine |

- Golden fixtures or tolerance changes needed? No.

## Rollout and compatibility
Additive, with a default that does nothing, so other sources keep compiling. To turn the effect off,
open the file with `MapMode::kRead`.

## Drawbacks and risks
| Risk | Effect | Mitigation |
|---|---|---|
| A caller releases a tensor and reads it again | Page faults, a little slower | It is a hint for one-pass readers; the FP32 loader does not use it |

## Alternatives considered
| Option | Pros | Cons |
|---|---|---|
| Do nothing | No interface change | Resident memory still grows by the file size |
| Read tensors with `pread` into a buffer | No mapped pages | A second read path beside the mapping |
| **`release(info)`** | One small method | One more thing in a public interface |

## Unresolved questions
- None.

## Decision
<Filled in by Santhosh only.>

| Field | Value |
|---|---|
| Outcome | |
| Date | |
| Reason | |
| Recorded as | |

## History
| Date | Change |
|---|---|
| 2026-12-24 | Opened for review with the ST9 pull request |
