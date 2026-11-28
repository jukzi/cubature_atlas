"""Temporary external end-to-end benchmark for PR #447."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest


def blob_sha(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class ExternalCubeBenchmark(unittest.TestCase):
    def test_degree_10_full_cli(self):
        src = Path(__file__).resolve().parents[1] / "code" / "cubature_generic.py"
        after = src.read_bytes()
        before = after.replace(b"from functools import cached_property\n", b"", 1)
        before = before.replace(
            b"            # Evaluation bypasses the projection for the identity group. Do not\n"
            b"            # allocate an M-by-M identity unless a caller explicitly requests it.\n",
            b"            self.projection_matrix = np.eye(base_basis.num_basis, dtype=float)\n",
            1,
        )
        start = before.index(b"    @cached_property\n    def projection_matrix(self):")
        end = before.index(b"    def _init_cube_combinatorial(", start)
        before = before[:start] + before[end:]
        self.assertEqual(blob_sha(before), "0ac4ad8ff6c448d3ce4df8c90274cc052913759f")
        self.assertEqual(blob_sha(after), "0f78fbd03c29e150439ded5c5742c2ce86e5794b")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        print("BENCH_ENV", sys.version, flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in (("before", before), ("after", after)):
                folder = root / name
                folder.mkdir()
                (folder / "cubature_generic.py").write_bytes(data)
            results = {"before": [], "after": []}
            rules = {"before": [], "after": []}
            for repeat in range(3):
                for name in (("before", "after") if repeat % 2 == 0 else ("after", "before")):
                    folder = root / name
                    out = folder / f"rule-{repeat}.json"
                    metrics = folder / f"time-{repeat}.txt"
                    cmd = [
                        "/usr/bin/time", "-f", "%e %U %S %M", "-o", str(metrics),
                        sys.executable, str(folder / "cubature_generic.py"),
                        "--domain", "cube", "--dim", "3", "--degree", "10",
                        "--symmetry", "none", "--points", "80",
                        "--out", str(out), "--starts-out", str(folder / f"starts-{repeat}.json"),
                    ]
                    run = subprocess.run(cmd, cwd=folder, env=env, capture_output=True, text=True, timeout=180)
                    elapsed, user, system, rss = map(float, metrics.read_text().split())
                    record = dict(version=name, repeat=repeat, elapsed_s=elapsed, user_s=user,
                                  system_s=system, peak_rss_kib=int(rss), returncode=run.returncode)
                    if out.exists():
                        rule = json.loads(out.read_text())
                        record.update(quality=rule["quality"], points=rule["points"],
                                      residual=rule["residual_reported"])
                        rules[name].append((rule["nodes"], rule["weights"]))
                    print("BENCH_RESULT", json.dumps(record), flush=True)
                    print("BENCH_SOLVER", name, repeat, "\n", "\n".join(run.stdout.splitlines()[-8:]), flush=True)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertTrue(out.exists(), run.stdout)
                    results[name].append(record)
            self.assertEqual(rules["before"], rules["after"])
            for name, records in results.items():
                print("BENCH_MEDIAN", name, json.dumps({
                    key: statistics.median(r[key] for r in records)
                    for key in ("elapsed_s", "user_s", "system_s", "peak_rss_kib")
                }), flush=True)
            print("BENCH_RULES_IDENTICAL", True, flush=True)
