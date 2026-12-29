"""Import the author's own Pinkse 4D Legendre rules from the published binary64 file."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from atlas_symmetry import rule_symmetry_key
from rule_io import unpack_rule

SOURCE_COMMIT = "2b5203a3945553c3b6d5d2e2f17546862d296d46"
SOURCE_SHA256 = "887a93c7c75087bdb93f419e12f38bb76ddca1d9a8aa269e553612ef64703eec"


def import_rules(path, out, degrees=None):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("unrecognized publication data; expected pinned rules.bin")
    header, _, payload = raw.partition(b"\n")
    tokens = header.split()
    if tokens[0] != b"QUADRICEPS1":
        raise ValueError("unexpected binary format")
    meta = dict(t.split(b"=", 1) for t in tokens[1:])
    if [meta[k] for k in (b"fmt", b"endian", b"index_fields", b"float")] != [b"1", b"little", b"8", b"binary64"]:
        raise ValueError("unsupported format")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(int(meta[b"cells"])):
        fam, d, p, q, n, off, nb, sid = struct.unpack_from("<8q", payload, i * 64)
        if fam != 1 or d != 4 or sid != 0 or (degrees is not None and p not in degrees):
            continue
        if nb != n * 40:
            raise ValueError("invalid block length")
        a = np.frombuffer(raw[off:off+nb], dtype="<f8").reshape(n, 5).copy()
        a[:, :4] = 2 * a[:, :4] - 1
        a[:, 4] *= 16
        if not (np.all(np.isfinite(a)) and np.all(a[:, 4] > 0) and np.all(np.abs(a[:, :4]) < 1)):
            raise ValueError("non-PI rule")
        rid = f"CA-C4-{p:02}-{n}-PI-PK"
        rule = dict(id=rid, family="pinkse_2026", domain="tesseract", dimension=4,
                    degree=p, points=n, quality="PI", origin="literature",
                    status="numerical", author="Pinkse",
                    source=f"J. Pinkse: Positive weight Hermite and Legendre quadrature rules, arXiv:2609.26840 (2026), data doi:10.5281/zenodo.22881864 (CC BY 4.0); author package quadriceps-py, rules.bin, family Le,d=4,source_id=0, sha256 {SOURCE_SHA256}.",
                    method="Published binary64 values transformed from [0,1]^4 to [-1,1]^4; weights multiplied by 16, no refit.",
                    nodes=a.tolist())
        rule["symmetry"] = rule_symmetry_key(unpack_rule(rule))
        path_out = out / (rid + ".json")
        if path_out.exists():
            raise FileExistsError(path_out)
        path_out.write_text(json.dumps(rule, indent=1) + "\n", encoding="utf-8")
        yield path_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+")
    args = parser.parse_args()
    for path in import_rules(args.file, args.out, args.degrees):
        print(path)
