# ADR-0002: Project name ULIE

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | D8 in [../decisions.md](../decisions.md) (settles R12) |
| Supersedes / Amends | Replaces the working name "tinyserve" in docs and code |

## Context
- The project started as "tinyserve" (23 Nov 2026).
- The owner's brief names it **Universal LLM Inference Engine (ULIE)**
  ([../research/brief.md](../research/brief.md)).
- Research found that "TinyServe" is already the name of an ICML 2025 workshop paper and arXiv
  preprint on LLM serving (KV-cache selection). There may also be other GitHub projects with the
  name (unverified). This is a search and confusion problem, not a legal one
  ([licensing-and-maintainability](../research/domains/licensing-and-maintainability.md)).
- "ULIE" itself was not checked for collisions (unverified).

## Decision drivers
- The owner's stated choice in the brief.
- Discoverability for a portfolio project: a search should find this project, not a paper.
- Low cost to change now; cost rises once there are releases, images and links.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Keep "tinyserve" | No renames; repo already named | Collides with a published LLM-serving paper; "tiny" undersells the goals |
| ULIE (brief's name) | Owner's choice; names the goal (universal); no known collision | Not checked for collisions; the repo name differs for a while |
| A third new name | Could be checked for collisions first | Not asked for; delays everything |

## Decision
- The project is **ULIE (Universal LLM Inference Engine)**.
- The binary is `ulie`. New code, docs, image names, metric prefixes and CLI help use "ULIE" /
  `ulie`.
- The GitHub repo stays `tinyserve` until the owner renames it. Renaming is the owner's action.

## Consequences
- **Good:** matches the brief; avoids the paper collision; one name for the binary, images and
  docs from the first line of code.
- **Bad:** for a time the repo name and the product name differ. Older docs and research notes
  still say "tinyserve" (for example `tinyserve info`, `tinyserve-bench` in
  [recommended-stack](../research/recommended-stack.md)); they read as `ulie info`,
  `ulie-bench`.
- **Risk:** a later check finds "ULIE" taken. Mitigation: change before the first public
  release, while only docs use it.

## How we check it
- Before the first public release: a quick search (GitHub, PyPI, Docker Hub, arXiv) for "ULIE"
  is done and the result written into this ADR.
- CI or review: no new code or user-facing string uses "tinyserve" (a grep in review).
- The built binary is named `ulie`.

## Links
- [../research/brief.md](../research/brief.md)
- [../research/domains/licensing-and-maintainability.md](../research/domains/licensing-and-maintainability.md)
- [../research/README.md](../research/README.md) (R12)
