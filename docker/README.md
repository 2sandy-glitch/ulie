# docker/

**Owner:** Santhosh · **Status:** planned (v0.2, December) · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

Container images for ULIE: one Dockerfile per variant.

| File (planned) | Image |
|---|---|
| `Dockerfile.cpu` | CPU build, any x86-64 or arm64 host |
| `Dockerfile.cuda` | NVIDIA build (CUDA runtime) |
| `Dockerfile.rocm` | AMD build (ROCm runtime) |

Rules: multi-stage builds, non-root user, no model weights inside the image (mount them
read-only), base images pinned by digest, health and readiness probes on `/health` and `/ready`.

Plan: part of v0.2 in [scope.md](../docs/plan/scope.md) (D37).
