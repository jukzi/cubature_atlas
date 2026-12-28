"""Import cube (hexahedron) cubature rules from Jaśkowiec and Sukumar (2021) Addendum.

Reference:
    J. Jaśkowiec, N. Sukumar: Addendum to the paper "High-order symmetric cubature
    rules for tetrahedra and pyramids". Int. J. Numer. Methods Eng. 122(7) (2021),
    1875-1883, https://doi.org/10.1002/nme.6600.

Source archive (128-digit supplementary tables on [-1, 1]^3 with weights summing to 1):
    supplement_cubatures_symm_nsymm_prismcubepyr.tar.gz
    containing:
      - cubatures_symm_repository_addendum.tar.gz ->
        cubatures_hex_sym_repository/cubature_hex_sym_p<p>_n<n>_expand.txt
      - cubatures_nsymm_repository_addendum.tar.gz ->
        cubatures_hex_nsym_repository/cubature_hex_nsym_p<p>_n<n>.txt

Mapping to the Cubature Atlas reference cube [-1, 1]^3 (volume 8):
    Coordinates are kept on [-1, 1]^3 and rounded from 128 digits to IEEE 754 binary64.
    Weights are multiplied by 8 in decimal arithmetic before rounding to binary64.
    No nodes or weights are tuned, dropped, or recomputed.

Excluded degrees (fail strict interval proof in tools/verify_rigorous.py --strict):
    - sym degree 3 (n = 6): all 6 nodes lie on the boundary faces (+-1, 0, 0), etc.;
      fixing boundary coordinates leaves 1 unknown for 2 symmetric moment equations.
    - nonsym degree 5 (n = 15): five collinear nodes through the origin produce a
      rank-deficient Jacobian (cond ~ 1.9e+18).
    - nonsym degree 7 (n = 31): one node has vanishing weight (~1.4e-198 before
      scaling), making the Jacobian singular (cond ~ 6.0e+208).
    - nonsym degree 9 (n = 57): three nodes have vanishing weights (~1.5e-193 to
      3.6e-193 before scaling), making the Jacobian singular (cond ~ 4.3e+208).

Usage:
    python code/import_jaskowiec_2021_cube.py --archive supplement_cubatures_symm_nsymm_prismcubepyr.tar.gz
    python code/import_jaskowiec_2021_cube.py --dir extracted_dir --variant sym
"""
import argparse
from decimal import Decimal
import io
import json
import os
import re
import sys
import tarfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DEFAULT = os.path.dirname(HERE)
TOOLS = os.path.join(ROOT_DEFAULT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import build_atlas
from rule_paths import domain_directory, family_directory
from rule_io import dumps_rule

PAPER_CITATION = (
    "J. Jaśkowiec, N. Sukumar: Addendum to the paper "
    "“High-order symmetric cubature rules for tetrahedra and pyramids”. "
    "Int. J. Numer. Methods Eng. 122(7) (2021), 1875–1883, "
    "doi:10.1002/nme.6600"
)
ARCHIVE_URL = (
    "http://dilbert.engr.ucdavis.edu/~suku/quadrature/"
    "supplement_cubatures_symm_nsymm_prismcubepyr.tar.gz"
)
DEFAULT_RETRIEVED = "2026-12-22"

SYM_FILE_RE = re.compile(r"^cubature_hex_sym_p(\d+)_n(\d+)_expand\.txt$")
NSYM_FILE_RE = re.compile(r"^cubature_hex_nsym_p(\d+)_n(\d+)\.txt$")

EXCLUDED_DEGREES = {
    "sym": {
        3: "all 6 nodes lie on the boundary faces, leaving 1 unknown for 2 symmetric moment equations in verify_rigorous.py",
    },
    "nonsym": {
        5: "five collinear nodes through the origin yield an ill-conditioned Jacobian (cond ~ 1.9e+18)",
        7: "contains a node with vanishing weight (~1.4e-198 before scaling), yielding a singular Jacobian",
        9: "contains three nodes with vanishing weights (~1.5e-193 to 3.6e-193 before scaling), yielding a singular Jacobian",
    },
}

VARIANTS = {
    "sym": {
        "family": "jaskowiec_sukumar_2021",
        "tag": "JS21",
        "inner_archive": "cubatures_symm_repository_addendum.tar.gz",
        "subdir": "cubatures_hex_sym_repository",
        "pattern": SYM_FILE_RE,
        "method": (
            "taken from the literature (128-digit supplementary table on [-1,1]^3 "
            "rounded to double precision, weights multiplied by 8), "
            "moment equations re-checked by the build"
        ),
        "family_meta": {
            "id": "jaskowiec_sukumar_2021",
            "tag": "JS21",
            "role": "literature",
            "quality": "PI",
            "name": {
                "en": "Jaśkowiec–Sukumar 2021 (cube, fully symmetric, literature)",
                "de": "Jaśkowiec–Sukumar 2021 (Würfel, voll symmetrisch, Literatur)",
            },
            "short": {
                "en": "Jaśkowiec–Sukumar 2021",
                "de": "Jaśkowiec–Sukumar 2021",
            },
            "description": {
                "en": (
                    "Fully symmetric PI rules on the cube from the literature, reproduced "
                    "for comparison (only those with a successful interval proof): "
                    "J. Jaśkowiec, N. Sukumar: Addendum to the paper "
                    "“High-order symmetric cubature rules for tetrahedra and pyramids”. "
                    "Int. J. Numer. Methods Eng. 122(7) (2021), 1875–1883. "
                    "Odd degrees 5 to 21 (degree 3 with 6 face-centre boundary nodes is "
                    "left out because its interval proof does not succeed). "
                    "Data: the published 128-digit supplementary tables on [-1,1]^3 "
                    "(weights normalized to sum 1), rounded to double precision with "
                    "weights multiplied by 8; made by code/import_jaskowiec_2021_cube.py; "
                    "the build re-checks the moment equations."
                ),
                "de": (
                    "Voll symmetrische PI-Regeln auf dem Würfel aus der Literatur, zum "
                    "Vergleich übernommen (nur solche mit gelungenem Intervallbeweis): "
                    "J. Jaśkowiec, N. Sukumar: Addendum to the paper "
                    "“High-order symmetric cubature rules for tetrahedra and pyramids”. "
                    "Int. J. Numer. Methods Eng. 122(7) (2021), 1875–1883. "
                    "Ungerade Grade 5 bis 21 (Grad 3 mit 6 Flächenmittelpunkten auf dem "
                    "Rand fehlt, da sein Intervallbeweis nicht gelingt). "
                    "Daten: die veröffentlichten 128-stelligen Zusatztabellen auf [-1,1]^3 "
                    "(Gewichte auf Summe 1 normiert), auf doppelte Genauigkeit gerundet "
                    "und Gewichte mit 8 multipliziert; erzeugt mit "
                    "code/import_jaskowiec_2021_cube.py; der Build rechnet die "
                    "Momentengleichungen nach."
                ),
            },
            "references": [24],
            "author": "Jaśkowiec–Sukumar",
        },
    },
    "nonsym": {
        "family": "jaskowiec_sukumar_2021_nonsym",
        "tag": "JN21",
        "inner_archive": "cubatures_nsymm_repository_addendum.tar.gz",
        "subdir": "cubatures_hex_nsym_repository",
        "pattern": NSYM_FILE_RE,
        "method": (
            "taken from the literature (128-digit supplementary table on [-1,1]^3 "
            "rounded to double precision, weights multiplied by 8), "
            "moment equations re-checked by the build"
        ),
        "family_meta": {
            "id": "jaskowiec_sukumar_2021_nonsym",
            "tag": "JN21",
            "role": "literature",
            "quality": "PI",
            "name": {
                "en": "Jaśkowiec–Sukumar 2021 (cube, non-symmetric, literature)",
                "de": "Jaśkowiec–Sukumar 2021 (Würfel, nicht symmetrisch, Literatur)",
            },
            "short": {
                "en": "Jaśkowiec–Sukumar 2021 (non-sym)",
                "de": "Jaśkowiec–Sukumar 2021 (nicht sym.)",
            },
            "description": {
                "en": (
                    "Non-symmetric PI rules on the cube from the literature, reproduced "
                    "for comparison (only those with a successful interval proof): "
                    "J. Jaśkowiec, N. Sukumar: Addendum to the paper "
                    "“High-order symmetric cubature rules for tetrahedra and pyramids”. "
                    "Int. J. Numer. Methods Eng. 122(7) (2021), 1875–1883. "
                    "Degrees 1 to 4, 6, 8 and 10 to 20 (degrees 5, 7 and 9 are left out: "
                    "degree 5 has five collinear nodes with an ill-conditioned Jacobian, "
                    "and degrees 7 and 9 contain nodes with weights around 10^-197 and "
                    "10^-192, so their interval proofs do not succeed). "
                    "Data: the published 128-digit supplementary tables on [-1,1]^3 "
                    "(weights normalized to sum 1), rounded to double precision with "
                    "weights multiplied by 8; made by code/import_jaskowiec_2021_cube.py; "
                    "the build re-checks the moment equations."
                ),
                "de": (
                    "Nicht symmetrische PI-Regeln auf dem Würfel aus der Literatur, zum "
                    "Vergleich übernommen (nur solche mit gelungenem Intervallbeweis): "
                    "J. Jaśkowiec, N. Sukumar: Addendum to the paper "
                    "“High-order symmetric cubature rules for tetrahedra and pyramids”. "
                    "Int. J. Numer. Methods Eng. 122(7) (2021), 1875–1883. "
                    "Grade 1 bis 4, 6, 8 und 10 bis 20 (Grade 5, 7 und 9 fehlen: "
                    "Grad 5 besitzt fünf kollineare Knoten mit schlecht konditionierter "
                    "Jacobi-Matrix, und die Grade 7 und 9 enthalten Knoten mit Gewichten "
                    "um 10^-197 bzw. 10^-192, sodass ihre Intervallbeweise nicht gelingen). "
                    "Daten: die veröffentlichten 128-stelligen Zusatztabellen auf [-1,1]^3 "
                    "(Gewichte auf Summe 1 normiert), auf doppelte Genauigkeit gerundet "
                    "und Gewichte mit 8 multipliziert; erzeugt mit "
                    "code/import_jaskowiec_2021_cube.py; der Build rechnet die "
                    "Momentengleichungen nach."
                ),
            },
            "references": [24],
            "author": "Jaśkowiec–Sukumar",
        },
    },
}


def parse_rule_text(text):
    """Parse 4-column x y z w rows (whitespace or comma separated) and scale weights by 8."""
    nodes = []
    weights = []
    scale = Decimal(8)
    for line_no, raw_line in enumerate(text.splitlines(), 1):
        cleaned = raw_line.strip().replace(",", " ")
        if not cleaned:
            continue
        tokens = cleaned.split()
        if len(tokens) != 4:
            raise ValueError("line %d: expected 4 columns, got %d" % (line_no, len(tokens)))
        coords = [float(Decimal(tok)) for tok in tokens[:3]]
        weight = float(Decimal(tokens[3]) * scale)
        nodes.append(coords)
        weights.append(weight)
    if not nodes:
        raise ValueError("empty cubature table")
    return np.array(nodes, dtype=float), np.array(weights, dtype=float)


def _match_member(variant, filename):
    """Return (degree, points) if filename matches the variant pattern, else None."""
    match = VARIANTS[variant]["pattern"].match(filename)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def collect_tables_from_tar(tar_obj, variant):
    """Read matching hex rule text files from a tarfile (either outer or inner archive)."""
    tables = {}
    inner_name = VARIANTS[variant]["inner_archive"]
    for member in tar_obj.getmembers():
        if not member.isfile():
            continue
        base = os.path.basename(member.name)
        if base.startswith("._"):
            continue
        if base == inner_name:
            extracted = tar_obj.extractfile(member)
            if extracted is None:
                continue
            raw_bytes = extracted.read()
            with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as inner_tar:
                tables.update(collect_tables_from_tar(inner_tar, variant))
            continue
        parsed = _match_member(variant, base)
        if parsed is None:
            continue
        extracted = tar_obj.extractfile(member)
        if extracted is None:
            continue
        degree, points = parsed
        tables[degree] = (points, base, extracted.read().decode("utf-8"))
    return tables


def collect_tables_from_archive(archive_path, variant):
    """Load all matching hex tables for variant from a .tar.gz archive."""
    with tarfile.open(archive_path, mode="r:*") as tar_obj:
        return collect_tables_from_tar(tar_obj, variant)


def collect_tables_from_dir(root_dir, variant):
    """Load all matching hex tables for variant from an extracted directory tree."""
    tables = {}
    for current_dir, _, filenames in os.walk(root_dir):
        for filename in sorted(filenames):
            if filename.startswith("._"):
                continue
            parsed = _match_member(variant, filename)
            if parsed is None:
                continue
            degree, points = parsed
            full_path = os.path.join(current_dir, filename)
            with open(full_path, encoding="utf-8") as fh:
                tables[degree] = (points, filename, fh.read())
    return tables


def build_rule(variant, degree, expected_points, filename, text, retrieved=DEFAULT_RETRIEVED):
    """Parse, validate, and assemble one Atlas rule dictionary."""
    cfg = VARIANTS[variant]
    X, W = parse_rule_text(text)
    count = len(W)
    if count != expected_points:
        raise ValueError(
            "%s: filename says %d nodes, parsed %d" % (filename, expected_points, count)
        )
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(W)):
        raise ValueError("%s: non-finite values" % filename)
    min_w = float(W.min())
    if min_w <= 0.0:
        raise ValueError("%s: non-positive weight (%g)" % (filename, min_w))
    marg = build_atlas.margin("cube", X)
    if marg < -build_atlas.INSIDE_TOL:
        raise ValueError("%s: node outside [-1,1]^3 (margin=%g)" % (filename, marg))
    res = build_atlas.moment_residual("cube", degree, X, W)
    if res > 1e-12:
        raise ValueError("%s: moment residual %.3e exceeds 1e-12" % (filename, res))
    rid = "CA-C3-%02d-%d-PI-%s" % (degree, count, cfg["tag"])
    source = (
        "%s; data: supplementary material (%s, archive %s, file %s/%s, 128 digits "
        "on [-1,1]^3 with weights summing to 1, rounded to double precision and "
        "weights multiplied by 8). Retrieved %s."
        % (PAPER_CITATION, ARCHIVE_URL, cfg["inner_archive"], cfg["subdir"], filename, retrieved)
    )
    rule = {
        "id": rid,
        "family": cfg["family"],
        "domain": "cube",
        "dimension": 3,
        "degree": int(degree),
        "points": int(count),
        "quality": "PI",
        "origin": "literature",
        "method": cfg["method"],
        "author": "Jaśkowiec–Sukumar",
        "source": source,
        "status": "proposed",
        "nodes": [[float(v) for v in row] for row in X],
        "weights": [float(v) for v in W],
    }
    return rule, res, marg, min_w


def write_family_json(root, variant):
    """Write rules/<family>/family.json for the given variant."""
    meta = VARIANTS[variant]["family_meta"]
    fam_dir = str(family_directory(os.path.join(root, "rules"), meta["id"]))
    os.makedirs(fam_dir, exist_ok=True)
    path = os.path.join(fam_dir, "family.json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return path


def write_rule_file(root, rule):
    """Write a single Atlas rule JSON file using tools/rule_io.dumps_rule."""
    out_dir = str(domain_directory(os.path.join(root, "rules"), rule["family"], rule["domain"]))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, rule["id"] + ".json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps_rule(rule).rstrip("\n") + "\n")
    return path


def import_variant(source_path, variant, root, degrees=None, include_excluded=False, write_families=False, retrieved=DEFAULT_RETRIEVED):
    """Import all selected degrees for one variant and return written rule paths."""
    if os.path.isdir(source_path):
        tables = collect_tables_from_dir(source_path, variant)
    else:
        tables = collect_tables_from_archive(source_path, variant)
    if not tables:
        raise SystemExit("no matching %s cube rule files found in %s" % (variant, source_path))
    if write_families:
        fam_path = write_family_json(root, variant)
        print("  wrote", fam_path, flush=True)
    excluded = EXCLUDED_DEGREES[variant]
    if degrees is None:
        selected = sorted(tables.keys())
    else:
        selected = sorted(degrees)
    written = []
    for degree in selected:
        if degree not in tables:
            raise SystemExit("variant %s: degree %d not found in %s" % (variant, degree, source_path))
        if not include_excluded and degree in excluded:
            print("skip %s degree %d: %s" % (variant, degree, excluded[degree]), flush=True)
            continue
        expected_points, filename, text = tables[degree]
        rule, res, marg, min_w = build_rule(
            variant, degree, expected_points, filename, text, retrieved=retrieved
        )
        out_path = write_rule_file(root, rule)
        written.append(out_path)
        print(
            "%s degree %2d: %3d nodes, res=%.2e, min_w=%.3e, margin=%.3e -> %s"
            % (variant, degree, rule["points"], res, min_w, marg, os.path.relpath(out_path, root)),
            flush=True,
        )
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--archive",
        help="path to supplement_cubatures_symm_nsymm_prismcubepyr.tar.gz or an inner repository .tar.gz",
    )
    source_group.add_argument(
        "--dir",
        help="path to an extracted directory containing cubature_hex_*.txt files",
    )
    parser.add_argument(
        "--variant",
        choices=("sym", "nonsym", "both"),
        default="both",
        help="which cube rule family to import (default: both)",
    )
    parser.add_argument(
        "--degrees",
        type=int,
        nargs="+",
        default=None,
        help="specific degrees to import (default: all provable degrees)",
    )
    parser.add_argument(
        "--include-excluded",
        action="store_true",
        help="also export degrees known to fail strict interval proofs",
    )
    parser.add_argument(
        "--write-families",
        action="store_true",
        help="also write rules/<family>/family.json",
    )
    parser.add_argument(
        "--retrieved",
        default=DEFAULT_RETRIEVED,
        help="retrieval date recorded in rule source metadata (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--root",
        default=ROOT_DEFAULT,
        help="repository root directory",
    )
    args = parser.parse_args()
    source_path = args.archive if args.archive else args.dir
    variants = ("sym", "nonsym") if args.variant == "both" else (args.variant,)
    for variant in variants:
        import_variant(
            source_path=source_path,
            variant=variant,
            root=args.root,
            degrees=args.degrees,
            include_excluded=args.include_excluded,
            write_families=args.write_families,
            retrieved=args.retrieved,
        )


if __name__ == "__main__":
    main()
