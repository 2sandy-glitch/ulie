#!/usr/bin/env python3
"""Parser tests for scripts/gpu_resource_report.py (T26), on saved compiler output in fixtures/.

The CUDA fixtures follow real cuobjdump 13.5 and ptxas -v output from the A4000 machine (the big
spilling kernel is made up). The HIP fixture is written by hand in the documented remark format
of -Rpass-analysis=kernel-resource-usage: no AMD toolchain ran to make it.
Run: python3 tests/tools/gpu_resource_report_test.py
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gpu_resource_report as g  # noqa: E402

FIX = os.path.join(HERE, "fixtures")


def fixture(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return f.read()


class Parsers(unittest.TestCase):
    def test_short_name(self):
        self.assertEqual(g.short_name(
            "_ZN4ulie3gpu45_GLOBAL__N__6ea9fa9e_12_basic_ops_cu_b3d62bd211rope_kernelEPfmmPKiPKf"),
            "rope_kernel")
        self.assertEqual(g.short_name("_Z10big_kernelPf"), "big_kernel")
        self.assertEqual(g.short_name("plain"), "plain")

    def test_cuobjdump(self):
        r = g.parse_cuobjdump(fixture("cuobjdump_resource_usage.txt"))
        self.assertEqual(len(r), 6)
        rope = [v for (k, a), v in r.items() if "rope" in k and a == "sm_86"][0]
        self.assertEqual((rope["registers"], rope["stack_bytes"], rope["local_bytes"]), (36, 40, 40))
        rms = [v for (k, a), v in r.items() if "rms_norm" in k and a == "sm_75"][0]
        self.assertEqual((rms["shared_bytes"], rms["constant_bytes"]), (256, 388))

    def test_ptxas_log_ignores_device_functions(self):
        r = g.parse_ptxas_log(fixture("ptxas_verbose.log"))
        self.assertEqual(r[("_Z10big_kernelPf", "sm_86")], {"spill_stores": 12, "spill_loads": 4,
                                                             "smem": 40960})
        # The slow-path helper's spills are not an entry's own line.
        self.assertTrue(all(v["spill_stores"] == 0 for k, v in r.items() if "big" not in k[0]))
        self.assertEqual(len(r), 6)

    def test_hip_remarks(self):
        b = g.parse_hip_remarks(fixture("hip_remarks.log"), ["gfx1100", "gfx90a"])
        self.assertEqual([x["arch"] for x in b], ["gfx1100", "gfx90a"])  # sorted target order
        self.assertEqual((b[0]["sgprs"], b[0]["vgprs"], b[0]["waves_per_simd"], b[0]["lds_bytes"]),
                         (18, 12, 8, 256))
        self.assertEqual((b[1]["sgprs"], b[1]["vgpr_spill"]), (20, 3))
        llc = g.parse_hip_remarks("remark: k.cl:3:0: Function Name: k\nremark: k.cl:3:0:     VGPRs: 5\n",
                                  ["gfx942"])
        self.assertEqual((llc[0]["mangled"], llc[0]["vgprs"], llc[0]["arch"]), ("k", 5, "gfx942"))

    def test_occupancy_sm86(self):
        # 18 regs -> 576 per warp; 256 threads = 8 warps; 48 warps/SM -> 6 blocks, warp-limited.
        self.assertEqual(g.cuda_occupancy("sm_86", 18, 256, 256), (1.0, 6, "warps"))
        # 128 regs x 32 = 4096 per warp -> 16 warps/SM -> 2 blocks of 8 warps.
        self.assertEqual(g.cuda_occupancy("sm_86", 128, 0, 256), (0.333, 2, "registers"))
        # 40 KB + 1 KB reserved -> 2 blocks in 100 KB.
        self.assertEqual(g.cuda_occupancy("sm_86", 16, 40960, 128)[1:], (2, "shared memory"))
        self.assertIsNone(g.cuda_occupancy("sm_86", 16, 0, None)[0])
        # cuobjdump's SHARED on sm_90+ already holds the reserved 1 KB: 57 KB -> 4 blocks in
        # 228 KB; counted again it would be 58 KB -> 3.
        self.assertEqual(g.cuda_occupancy("sm_90", 16, 58368, 128, None, True)[1], 4)
        self.assertEqual(g.cuda_occupancy("sm_90", 16, 58368, 128)[1], 3)
        self.assertIsNone(g.cuda_occupancy("sm_61", 16, 0, 128)[0])


class Report(unittest.TestCase):
    def run_report(self, *extra):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.json")
            md = os.path.join(d, "r.md")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = g.main(list(extra) + ["--json", out, "--markdown", md])
            with open(out, encoding="utf-8") as f:
                report = json.load(f)
            with open(md, encoding="utf-8") as f:
                text = f.read()
            return rc, report, text, err.getvalue()

    def test_cuda_spill_over_limit_fails_and_names_kernel(self):
        rc, report, text, err = self.run_report(
            "cuda", "--cuobjdump-text", os.path.join(FIX, "cuobjdump_resource_usage.txt"),
            "--log", os.path.join(FIX, "ptxas_verbose.log"))
        self.assertEqual(rc, 1)
        self.assertIn("big_kernel on sm_86 spills 16 bytes", err)
        self.assertEqual(report["sass_archs"], ["sm_75", "sm_86"])
        rope86 = [k for k in report["kernels"] if k["kernel"] == "rope_kernel" and k["arch"] == "sm_86"]
        self.assertEqual(rope86[0]["spill_bytes"], 0)  # stack is not a spill
        self.assertIn("| rms_norm_kernel | sm_86 | 18 | 0 | 256 | 100% (6 blocks/SM, warps) |", text)
        self.assertIn("| probe_kernel | sm_86 | 4 | 0 | 0 | n/a (never launched", text)

    def test_cuda_limit_override_passes(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"default_spill_bytes": 0, "kernels": {"big_*": 16}}, f)
        try:
            rc, _, _, _ = self.run_report(
                "cuda", "--cuobjdump-text", os.path.join(FIX, "cuobjdump_resource_usage.txt"),
                "--log", os.path.join(FIX, "ptxas_verbose.log"), "--limits", f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual(rc, 0)

    def test_cuda_without_log_checks_local_memory(self):
        rc, report, _, err = self.run_report(
            "cuda", "--cuobjdump-text", os.path.join(FIX, "cuobjdump_resource_usage.txt"))
        self.assertEqual(rc, 1)
        self.assertIn("rope_kernel on sm_75 spills 40 bytes", err)
        self.assertIn("LOCAL", report["spill_source"])

    def test_hip_spill_fails(self):
        rc, report, text, err = self.run_report(
            "hip", "--log", os.path.join(FIX, "hip_remarks.log"), "--hip-archs", "gfx90a;gfx1100")
        self.assertEqual(rc, 1)
        self.assertIn("rms_norm_kernel on gfx90a spills 12 bytes", err)
        self.assertIn("| rms_norm_kernel | gfx1100 | 12 | 0 | 256 | 8 waves/SIMD |", text)


if __name__ == "__main__":
    unittest.main()
