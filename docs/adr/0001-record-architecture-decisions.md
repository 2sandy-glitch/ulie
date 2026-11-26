# ADR-0001: Record architecture decisions

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | Process for all of D8-D21 in [../decisions.md](../decisions.md) |
| Supersedes / Amends | None |

## Context
- [../decisions.md](../decisions.md) holds short records (D1-D21). Each one is a few lines.
- That is enough to say *what* was chosen. It is not enough to keep the options, the trade-offs
  and the way we will check the choice.
- Phase 0 research settled R1-R13 ([../research/README.md](../research/README.md)). The
  reasoning is spread over 20 notes. Without a summary per decision, it gets lost.
- One developer works on this. A reviewer or interviewer should be able to read one page per
  decision.

## Decision drivers
- Short and plain. One page per decision, readable in five minutes.
- Every claim traceable to a research note.
- Every decision checkable: say how we will know it still holds.
- Low upkeep for one person.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Keep only `decisions.md` | One file; already exists | No room for options, risks or checks |
| Long design docs per area | Full detail | Slow to write and to read; go stale |
| MADR-style ADRs, one file each, linked from `decisions.md` | Industry standard; small; options and checks in one place | Two places to keep in sync |

## Decision
- Write one ADR per significant architecture decision in `docs/adr/`.
- File name: `NNNN-short-kebab-title.md`, numbers never reused.
- `decisions.md` stays the short index. Each Dxx that needs reasoning links to its ADR, and each
  ADR names its Dxx.
- **Template** (MADR-style), in this order:
  1. Title `# ADR-NNNN: Title`
  2. Header table: Status, Date, Decision record (Dxx), Supersedes / Amends
  3. Context
  4. Decision drivers
  5. Options considered (table with pros and cons)
  6. Decision
  7. Consequences: good, bad, risks
  8. How we check it (confirmation)
  9. Links (research notes, relative paths)
- Length: 40-90 lines. Plain English, short sentences, tables.
- **Statuses:**

| Status | Meaning |
|---|---|
| Proposed | Written, not yet agreed |
| Accepted, pending owner review | Followed for planning; owner may overturn at review |
| Accepted | Owner has approved |
| Superseded by ADR-NNNN | Replaced; file kept, never deleted |
| Rejected | Considered and turned down; file kept |

- A change of mind is a **new** ADR that supersedes the old one. Old ADRs are not rewritten,
  except to update their status line. A small, additive change the owner approves may instead go
  into a dated "Amendment YYYY-MM-DD" section at the end of the ADR, with its own D-number
  (used once, on 2026-11-26, for ADR-0016 and ADR-0017; D22).

## Consequences
- **Good:** reasoning survives; reviewers see options and evidence; each decision has a check.
- **Bad:** some text is duplicated between `decisions.md` and the ADR.
- **Risk:** ADRs drift from the code. Mitigation: the "How we check it" section names a test,
  CI job or review step.

## How we check it
- Every Dxx from D8 onward that changes architecture has an ADR, and the link works.
- Each ADR has all nine template parts and at least one research link.
- At each milestone review, the ADR list is read and stale ones are superseded.

## Links
- [../decisions.md](../decisions.md)
- [../research/README.md](../research/README.md) (R1-R13 and the note template)
- [../research/recommended-stack.md](../research/recommended-stack.md)
