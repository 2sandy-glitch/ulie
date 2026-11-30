# Governance

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

ULIE uses a simple model that suits a one-maintainer project. It is decided in
[D34](docs/decisions.md) and will grow when more people join.

## Roles

| Role | Who | Can |
|---|---|---|
| Lead maintainer (BDFL) | Santhosh | Final say on scope, design, releases, merges, moderation |
| Maintainer | Listed in [MAINTAINERS.md](MAINTAINERS.md) | Review and merge PRs in their area; triage issues |
| Contributor | Anyone with a merged PR | Open issues, PRs and RFCs |
| User | Anyone | Open issues and join discussions |

## How decisions are made

| Kind of change | Process | Record |
|---|---|---|
| Bug fix, test, docs, internal refactor | PR, review by a maintainer | Commit and PR |
| Interface, dependency or decision change | RFC in [docs/rfcs/](docs/rfcs/README.md) ([D35](docs/decisions.md)) | ADR in [docs/adr/](docs/adr/) and a line in [docs/decisions.md](docs/decisions.md) |
| Locked goldens and tolerances ([D27](docs/decisions.md)) | Separate PR, Santhosh only | Commit with reason |
| Release go/no-go | Santhosh, using the checklist in [releasing.md](docs/developer-guide/releasing.md) | [CHANGELOG.md](CHANGELOG.md), tag |
| Open questions | Listed as OPEN-n with a default that applies until decided | [docs/decisions.md](docs/decisions.md) |

Discussion happens in public issues and RFC PRs once the repository is public. Santhosh aims for rough
consensus but decides when there is none, and writes down why.

## Becoming a maintainer

A contributor can be invited when they have:

1. several merged, non-trivial PRs in one area over at least two months;
2. reviewed others' PRs in that area well;
3. followed [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

Santhosh invites new maintainers and adds them to [MAINTAINERS.md](MAINTAINERS.md) and
[.github/CODEOWNERS](.github/CODEOWNERS). A maintainer who is inactive for six months moves to an
emeritus list and can return on request.

## Changes to this document

Changes to governance go through an RFC.
