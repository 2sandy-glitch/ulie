#!/usr/bin/env python3
"""GPU kernel resource report (task T26). Owner: Santhosh. Last updated: 2026-12-11.

Reads what the compilers say about each GPU kernel of a CUDA or HIP build and writes one JSON
file and one markdown table: registers, spill bytes, shared memory and theoretical occupancy per
kernel and target. Exits 1 and names the kernel when a kernel spills more than the limit in
cmake/gpu_resource_limits.json allows. Python 3 standard library only.

CUDA: `cuobjdump --dump-resource-usage` on the backend library gives registers, stack, shared,
local and constant memory per kernel and SASS arch. Spill bytes come from ptxas itself, so pass
the build log of a build configured with -DULIE_GPU_RESOURCE_REMARKS=ON (adds -Xptxas=-v). With
no log, LOCAL (local memory per thread, which holds spills but also local arrays) is checked
instead, which can only be stricter.

HIP: ROCm clang prints the resources as remarks with -Rpass-analysis=kernel-resource-usage (the
same CMake option). AMD prints occupancy itself (waves per SIMD). The remarks do not name the
target; clang compiles the offload targets one after another in sorted order, so the n-th remark
block of a kernel in one source file belongs to the n-th target of --hip-archs, sorted.

Usage:
  gpu_resource_report.py cuda --build-dir build/cuda [--log build.log] --json r.json --markdown r.md
  gpu_resource_report.py hip --log build.log --hip-archs "gfx90a;gfx1100" --json r.json --markdown r.md
Tests use --cuobjdump-text FILE in place of running cuobjdump (tests/tools/).
"""

import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Per-SM limits by CUDA compute capability, from the CUDA C++ Programming Guide, appendix
# "Compute Capabilities", Table 33 (resident blocks and warps per SM) and Table 34/35 (registers
# and shared memory per SM and per block, opt-in). 64 K registers per SM on every listed arch.
# The register allocation unit (256 per warp), the shared-memory allocation unit (128 bytes) and
# the 1 KB shared memory CUDA reserves per block on 8.0 and newer are the CUDA Occupancy
# Calculator's values (cudaDevAttrReservedSharedMemoryPerBlock). An arch missing here gets
# occupancy null with a reason, never a guess.
CUDA_LIMITS = {
    # sm: (max warps/SM, max blocks/SM, smem/SM KB, smem/block KB opt-in, reserved/block bytes)
    75: (32, 16, 64, 64, 0),
    80: (64, 32, 164, 163, 1024),
    86: (48, 16, 100, 99, 1024),
    87: (48, 16, 164, 163, 1024),
    89: (48, 24, 100, 99, 1024),
    90: (64, 32, 228, 227, 1024),
    100: (64, 32, 228, 227, 1024),
    103: (64, 32, 228, 227, 1024),
    110: (48, 24, 228, 227, 1024),
    120: (48, 24, 100, 99, 1024),
    121: (48, 24, 100, 99, 1024),
}
REGS_PER_SM = 65536
REG_UNIT_PER_WARP = 256
SMEM_UNIT = 128
WARP = 32


def short_name(mangled):
    """The kernel's own identifier from an Itanium-mangled name (ulie::gpu::{anon}::add_kernel)."""
    m = re.match(r"_Z(N)?", mangled)
    if not m:
        return mangled
    i, nested, last = m.end(), bool(m.group(1)), None
    while i < len(mangled):
        while i < len(mangled) and mangled[i] in "KVrL":
            i += 1
        n = re.match(r"\d+", mangled[i:])
        if not n:
            break
        length = int(n.group(0))
        i += len(n.group(0))
        last = mangled[i:i + length]
        i += length
        if not nested:
            break
    return last or mangled


def parse_cuobjdump(text):
    """{(mangled, 'sm_86'): {regs, stack, shared, local, const0}} from --dump-resource-usage."""
    out, arch = {}, None
    func = None
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"arch = (sm_\w+)", s)
        if m:
            arch = m.group(1)
            continue
        m = re.match(r"Function (\S+?):?$", s)
        if m:
            func = m.group(1)
            continue
        if func and s.startswith("REG:"):
            fields = dict(re.findall(r"([A-Z]+(?:\[\d+\])?):(\d+)", s))
            out[(func, arch)] = {
                "registers": int(fields.get("REG", 0)),
                "stack_bytes": int(fields.get("STACK", 0)),
                "shared_bytes": int(fields.get("SHARED", 0)),
                "local_bytes": int(fields.get("LOCAL", 0)),
                "constant_bytes": int(fields.get("CONSTANT[0]", 0)),
            }
            func = None
    return out


def parse_ptxas_log(text):
    """{(mangled, 'sm_86'): {spill_stores, spill_loads, smem}} from nvcc -Xptxas=-v output."""
    out, entry, arch, props = {}, None, None, None
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)' for '(sm_\w+)'", line)
        if m:
            entry, arch, props = m.group(1), m.group(2), None
            continue
        m = re.search(r"Function properties for (\S+)", line)
        if m:
            props = m.group(1)
            continue
        m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and props is not None and props == entry:
            out[(entry, arch)] = {"spill_stores": int(m.group(1)), "spill_loads": int(m.group(2)),
                                  "smem": 0}
            props = None
            continue
        m = re.search(r"Used \d+ registers.*?(\d+) bytes smem", line)
        if m and (entry, arch) in out:
            out[(entry, arch)]["smem"] = int(m.group(1))
    return out


HIP_FIELDS = {
    "SGPRs": "sgprs", "TotalSGPRs": "sgprs", "VGPRs": "vgprs", "AGPRs": "agprs",
    "ScratchSize [bytes/lane]": "scratch_bytes", "Occupancy [waves/SIMD]": "waves_per_simd",
    "SGPRs Spill": "sgpr_spill", "VGPRs Spill": "vgpr_spill", "LDS Size [bytes/block]": "lds_bytes",
}


# clang prints "file:line:col: remark: Field: value [-Rpass...]"; llc puts the place after
# "remark:". Both are accepted.
REMARK = re.compile(r"(?:(\S+?):\d+:\d+: )?remark: (?:(\S+?):\d+:\d+: )?\s*"
                    r"([A-Za-z][A-Za-z /\[\]]*?): (\S+)")


def parse_hip_remarks(text, archs):
    """List of HIP kernel records from -Rpass-analysis=kernel-resource-usage remarks."""
    blocks, current = [], None
    for line in text.splitlines():
        m = REMARK.search(line)
        if not m:
            continue
        where, field, value = m.group(1) or m.group(2) or "", m.group(3), m.group(4)
        if field == "Function Name":
            current = {"file": where, "mangled": value}
            blocks.append(current)
        elif current is not None and field in HIP_FIELDS:
            current[HIP_FIELDS[field]] = int(value) if value.isdigit() else value
    targets = sorted(archs)
    seen = {}
    for b in blocks:
        key = (b["file"], b["mangled"])
        n = seen.get(key, 0)
        seen[key] = n + 1
        b["arch"] = targets[n] if n < len(targets) else "unknown-%d" % n
    return blocks


def cuda_occupancy(arch, regs, smem, threads, reason=None, reserved_included=False):
    """(fraction, blocks per SM, limiter) or (None, None, reason)."""
    if threads is None:
        return None, None, reason or "block size unknown (none in gpu_block_sizes.json)"
    sm = arch_number(arch)
    if sm not in CUDA_LIMITS:
        return None, None, "no limits entry for %s" % arch
    max_warps, max_blocks, smem_sm_kb, smem_block_kb, reserved = CUDA_LIMITS[sm]
    if reserved_included:
        reserved = 0
    warps = -(-threads // WARP)
    regs_per_warp = -(-max(regs, 1) * WARP // REG_UNIT_PER_WARP) * REG_UNIT_PER_WARP
    smem_per_block = -(-(smem + reserved) // SMEM_UNIT) * SMEM_UNIT
    if smem > smem_block_kb * 1024 or regs > 255:
        return 0.0, 0, "does not fit"
    limits = {
        "blocks": max_blocks,
        "warps": max_warps // warps,
        "registers": (REGS_PER_SM // regs_per_warp) // warps,
        "shared memory": (smem_sm_kb * 1024) // smem_per_block if smem_per_block else max_blocks,
    }
    limiter = min(limits, key=lambda k: limits[k])
    blocks = limits[limiter]
    return round(blocks * warps / max_warps, 3), blocks, limiter


def arch_number(arch):
    return int(re.sub(r"\D", "", arch) or 0)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def lookup(patterns, name, default):
    for pattern, value in patterns.items():
        if fnmatch.fnmatchcase(name, pattern):
            return value
    return default


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def cuda_records(args, block_sizes, report):
    if args.cuobjdump_text:
        with open(args.cuobjdump_text, encoding="utf-8") as f:
            dump = f.read()
        ptx = []
    else:
        tool = args.cuobjdump or shutil.which("cuobjdump") or os.path.join(
            os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "cuobjdump")
        objects = args.objects or [os.path.join(d, f) for d, _, files in os.walk(args.build_dir)
                                   for f in files if f.startswith("libulie_backend_cuda")]
        if not objects:
            sys.exit("gpu_resource_report: no libulie_backend_cuda library under %s" % args.build_dir)
        report["inputs"] = sorted(objects)
        dump = "".join(run([tool, "--dump-resource-usage", o]) for o in objects)
        listing = "".join(run([tool, "--list-ptx", o]) for o in objects)
        ptx = sorted(set(re.findall(r"\.(sm_\w+?)\.ptx", listing)))
    spills = parse_ptxas_log(read(args.log)) if args.log else {}
    resources = parse_cuobjdump(dump)
    report["sass_archs"] = sorted({a for _, a in resources}, key=arch_number)
    report["ptx_archs"] = ptx
    report["spill_source"] = "ptxas -v log" if spills else "cuobjdump LOCAL (no ptxas log given)"
    records = []
    for (mangled, arch), r in sorted(resources.items(),
                                     key=lambda kv: (short_name(kv[0][0]), arch_number(kv[0][1]))):
        name = short_name(mangled)
        entry = lookup(block_sizes, name, None)
        threads = entry and entry.get("threads")
        s = spills.get((mangled, arch))
        # Static shared memory: ptxas's own number when the log has it. cuobjdump's SHARED on
        # sm_90 and newer already holds the 1 KB CUDA reserves per block (CUDA 13.5: ptxas
        # 256 bytes, cuobjdump 1280 for rms_norm_kernel), so it is not added twice.
        smem = s["smem"] if s else r["shared_bytes"]
        reserved_included = not s and int(re.sub(r"\D", "", arch)) >= 90
        # A kernel missing from the log is checked on LOCAL bytes, never skipped.
        spill = s["spill_stores"] + s["spill_loads"] if s else r["local_bytes"]
        occ, blocks, note = cuda_occupancy(arch, r["registers"], smem, threads,
                                           entry and "never launched: " + entry.get("source", ""),
                                           reserved_included)
        rec = {"kernel": name, "mangled": mangled, "arch": arch, "threads_per_block": threads}
        rec.update(r)
        rec["cuobjdump_shared_bytes"], rec["shared_bytes"] = r["shared_bytes"], smem
        rec.update({"spill_bytes": spill, "spill_stores": s and s["spill_stores"],
                    "spill_loads": s and s["spill_loads"],
                    "spill_from": "ptxas" if s else "cuobjdump LOCAL", "occupancy": occ,
                    "blocks_per_sm": blocks, "occupancy_note": note})
        records.append(rec)
    return records


def hip_records(args, report):
    archs = [a for a in (args.hip_archs or "").replace(",", ";").split(";") if a]
    if not archs:
        sys.exit("gpu_resource_report: hip needs --hip-archs")
    report["hip_archs"] = sorted(archs)
    records = []
    for b in parse_hip_remarks(read(args.log), archs):
        spill = b.get("sgpr_spill", 0) * 4 + b.get("vgpr_spill", 0) * 4
        records.append({"kernel": short_name(b["mangled"]), "mangled": b["mangled"], "arch": b["arch"],
                        "registers": b.get("vgprs"), "sgprs": b.get("sgprs"), "agprs": b.get("agprs"),
                        "scratch_bytes": b.get("scratch_bytes"), "sgpr_spill": b.get("sgpr_spill"),
                        "vgpr_spill": b.get("vgpr_spill"), "spill_bytes": spill,
                        "shared_bytes": b.get("lds_bytes"), "occupancy_waves_per_simd":
                        b.get("waves_per_simd"), "occupancy_note": "printed by the compiler"})
    records.sort(key=lambda r: (r["kernel"], r["arch"]))
    return records


def read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def markdown(report):
    rows = ["# GPU kernel resources (%s)" % report["backend"], ""]
    for key in ("sass_archs", "ptx_archs", "hip_archs"):
        if key in report:
            rows.append("- %s: %s" % (key, ", ".join(report[key]) or "none"))
    if "spill_source" in report:
        rows.append("- spill bytes from: %s" % report["spill_source"])
    rows += ["", "| Kernel | Arch | Registers | Spill bytes | Shared memory (bytes) | Occupancy |",
             "|---|---|---|---|---|---|"]
    for r in report["kernels"]:
        if "occupancy_waves_per_simd" in r:
            occ = "%s waves/SIMD" % r["occupancy_waves_per_simd"]
        elif r["occupancy"] is None:
            occ = "n/a (%s)" % r["occupancy_note"]
        else:
            occ = "%d%% (%d blocks/SM, %s)" % (round(r["occupancy"] * 100), r["blocks_per_sm"],
                                               r["occupancy_note"])
        rows.append("| %s | %s | %s | %s | %s | %s |" % (r["kernel"], r["arch"], r["registers"],
                                                        r["spill_bytes"], r["shared_bytes"], occ))
    if report["over_limit"]:
        rows += ["", "Over the spill limit:"] + ["- %s" % m for m in report["over_limit"]]
    return "\n".join(rows) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("backend", choices=["cuda", "hip"])
    p.add_argument("--build-dir", default="build/cuda")
    p.add_argument("--objects", nargs="*", help="files to pass to cuobjdump (default: the backend library)")
    p.add_argument("--cuobjdump", help="path to cuobjdump (default: PATH, then $CUDA_HOME/bin)")
    p.add_argument("--cuobjdump-text", help="read saved cuobjdump output instead of running it")
    p.add_argument("--log", help="build log with ptxas -v output (cuda) or remarks (hip)")
    p.add_argument("--hip-archs", help="the HIP targets of the build, ; or , separated")
    p.add_argument("--block-sizes", default=os.path.join(HERE, "gpu_block_sizes.json"))
    p.add_argument("--limits", default=os.path.join(ROOT, "cmake", "gpu_resource_limits.json"))
    p.add_argument("--json", help="write the JSON report here")
    p.add_argument("--markdown", help="write the markdown table here")
    args = p.parse_args(argv)
    if args.backend == "hip" and not args.log:
        p.error("hip needs --log with the remarks")

    block_sizes = load_json(args.block_sizes)["kernels"]
    limits = load_json(args.limits)
    report = {"backend": args.backend}
    if args.backend == "cuda":
        records = cuda_records(args, block_sizes, report)
    else:
        records = hip_records(args, report)
    if not records:
        sys.exit("gpu_resource_report: found no kernels")
    over = []
    for r in records:
        allowed = lookup(limits.get("kernels", {}), r["kernel"], limits["default_spill_bytes"])
        r["spill_limit"] = allowed
        if r["spill_bytes"] is not None and r["spill_bytes"] > allowed:
            over.append("%s on %s spills %d bytes (limit %d)" % (r["kernel"], r["arch"],
                                                                 r["spill_bytes"], allowed))
    report["kernels"], report["over_limit"] = records, over
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    text = markdown(report)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    print("gpu_resource_report: %d kernel records, %d over the spill limit" % (len(records), len(over)),
          file=sys.stderr)
    for m in over:
        print("SPILL LIMIT: " + m, file=sys.stderr)
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
