# cmake/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

CMake helper modules. The top-level `CMakeLists.txt` and `CMakePresets.json` arrive with T01.

| Item | Plan |
|---|---|
| Goes here | Compiler and toolchain checks, warning flags, GPU target lists (NVIDIA sm_75 to sm_120 + PTX; AMD gfx90a, gfx942, gfx1030, gfx1100, gfx1151), SIMD variant flags, dependency pins (`FetchContent_Declare` with `URL_HASH`), sanitizer options |
| Never here | Hard-coded paths of one machine, one GPU's settings as a default |
| Presets (T01) | `cpu`, `cuda`, `hip` for Linux, Windows and macOS |
| Planned build day | Day 1, 2026-11-30 (T01, T02) |

Building: [building.md](../docs/developer-guide/building.md) · Layout: [repository-layout.md](../docs/developer-guide/repository-layout.md)
