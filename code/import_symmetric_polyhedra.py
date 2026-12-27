"""Reconstruct published reflection-symmetric polyhedral rules on S^2.

McLaren (1963), Table 2, and Bellet--Brachet--Croisille, low-resolution
cubed sphere, Table 1, use explicit geometrical nodes and formulas.  The
optional authors' archive supplies unchanged numerical tables from their
2022 paper, with the observed precision in Table 7 (not an exactness proof).
The numerical checks here are independent checks of all monomials and all
spherical harmonics.  No search or adjustment of nodes/weights is performed.

    python code/import_symmetric_polyhedra.py --out DIR
    python code/import_symmetric_polyhedra.py --out DIR --cubed-zip xyzwCSN.zip

Author archive: https://hal.science/hal-03223150/file/xyzwCSN.zip
The literature exception to the Atlas license applies to imported data.
"""
import argparse
import hashlib
import io
import itertools
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import sph_harm_y

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import RES_TOL, moment_residual, margin
from rule_io import dumps_rule

AREA = 4 * math.pi
FAMILY = "polyhedra_symmetric"
TAG = "PHS"
MCLAREN = "A. D. McLaren, Optimal numerical integration on a sphere, Math. Comp. 17 (1963), 361–383, Table 2; https://doi.org/10.1090/S0025-5718-1963-0159418-2"
CUBED_ANALYTIC = "J.-B. Bellet, M. Brachet, J.-P. Croisille, Quadrature on the Cubed Sphere: the low resolution case (2024), Table 1; https://jeanpierre-croisille.fr/images/document/publication/optimalQuadrature_20241121.pdf"
CUBED_NUMERICAL = "J.-B. Bellet, M. Brachet, J.-P. Croisille, Quadrature and symmetry on the Cubed Sphere, J. Comput. Appl. Math. 409 (2022), 114142; https://doi.org/10.1016/j.cam.2022.114142; authors' archive https://hal.science/hal-03223150/file/xyzwCSN.zip"
CUBED_AUTHOR = "Bellet, Brachet, Croisille"
CUBED_ARCHIVE_SHA = "5893b8810fcd082186b6f9c07dc5c13d831bb50efa6759c8e55502911f4ff252"
CUBED_OBSERVED_TOL = 1e-14  # absolute real orthonormal harmonic error, Table 7 and Eq. (11)


def normalized(points):
    p = np.asarray(points, dtype=float)
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


def signed_permutations(point):
    """Full signed-permutation orbit, without changing its orientation."""
    points = {tuple(float(x) if x else 0. for x in (a*b for a, b in zip(p, s)))
              for p in itertools.permutations(point)
              for s in itertools.product((-1, 1), repeat=3)}
    return normalized(sorted(points))


def icosahedral_sets():
    """Aligned icosahedral vertex, face-centre and edge-centre orbits."""
    phi = (1 + math.sqrt(5)) / 2
    points = []
    for a, b in itertools.product((-1., 1.), repeat=2):
        x = (0., a, b*phi)
        points.extend((x[i:] + x[:i] for i in range(3)))
    ico = normalized(sorted(points))
    e = 1 / math.sqrt(5)
    edges = [(i, j) for i in range(12) for j in range(i+1, 12)
             if abs(ico[i] @ ico[j] - e) < 1e-12]
    faces = [(i, j, k) for i, j, k in itertools.combinations(range(12), 3)
             if (i, j) in edges and (i, k) in edges and (j, k) in edges]
    assert len(edges) == 30 and len(faces) == 20
    dodeca = normalized([ico[list(f)].sum(axis=0) for f in faces])
    mids = normalized([ico[list(edge)].sum(axis=0) for edge in edges])
    return ico, dodeca, mids


def compound(orbits, ratios):
    # McLaren specifies per-node relative weights, not total orbit weights.
    scale = AREA / sum(len(x)*r for x, r in zip(orbits, ratios))
    return np.concatenate(orbits), np.concatenate([np.full(len(x), scale*r)
                                                  for x, r in zip(orbits, ratios)])


def with_weights(orbits, weights):
    return np.concatenate(orbits), np.concatenate([np.full(len(x), w)
                                                  for x, w in zip(orbits, weights)])


def exact_candidates():
    tetra = normalized([x for x in itertools.product((-1., 1.), repeat=3)
                        if math.prod(x) == 1])
    axis = signed_permutations((1, 0, 0))
    cube = signed_permutations((1, 1, 1))
    edge = signed_permutations((1, 1, 0))
    ico, dodeca, mid = icosahedral_sets()
    # Name, degree, nodes/weights, author, source, expansion method.
    for name, q, orbits, ratios in [
        ("tetrahedron", 2, [tetra], [1]),
        ("octahedron", 3, [axis], [1]),
        ("cube", 3, [cube], [1]),
        ("cuboctahedron", 3, [edge], [1]),
        ("octahedron + cube", 5, [axis, cube], [8, 9]),
        ("octahedron + cuboctahedron", 5, [axis, edge], [1, 2]),
        ("cube + cuboctahedron (signed)", 5, [cube, edge], [9, -16]),
        ("icosahedron", 5, [ico], [1]),
        ("dodecahedron", 5, [dodeca], [1]),
        ("icosidodecahedron", 5, [mid], [1]),
        ("octahedron + cube + cuboctahedron", 7, [axis, cube, edge], [40, 27, 32]),
        ("icosahedron + dodecahedron", 9, [ico, dodeca], [25, 27]),
        ("icosahedron + icosidodecahedron", 9, [ico, mid], [25, 32]),
        ("dodecahedron + icosidodecahedron (signed)", 9, [dodeca, mid], [27, -32]),
        ("cube vertices, face centres, edge midpoints and four projected face points per face",
         11, [axis, cube, edge, signed_permutations((3, 1, 1))], [9216, 15309, 16384, 14641]),
        ("icosahedron + dodecahedron + icosidodecahedron", 11, [ico, dodeca, mid], [625, 243, 512]),
    ]:
        X, W = compound(orbits, ratios)
        method = (f"{name}; McLaren Table 2. Normalized polyhedral vertices and aligned dual face/edge centres "
                  f"or stated signed-permutation orbit, per-node relative weights {ratios} scaled by 4 pi "
                  "over their multiplicity-weighted sum. Exact formulas evaluated in binary64, no fit; source terms apply.")
        yield name, q, X, W, "McLaren", MCLAREN, method
    t = 2 - math.sqrt(3)
    s = math.sqrt(2) - 1
    configs = [
        (1, 3, [cube], [math.pi/2]),
        (2, 7, [cube, edge, axis], [9*math.pi/70, 16*math.pi/105, 4*math.pi/21]),
        (3, 11, [cube, signed_permutations((1,1,t)), signed_permutations((1,t,t))],
         [9*math.pi/140, 61*math.pi/840 - 3*math.pi*math.sqrt(3)/560,
          61*math.pi/840 + 3*math.pi*math.sqrt(3)/560]),
        (4, 15, [cube, signed_permutations((1,1,s)), signed_permutations((1,s,s)),
                  edge, signed_permutations((1,s,0)), axis],
         [729*math.pi/20020, 2053*math.pi/51480 - 183*math.pi*math.sqrt(2)/80080,
          2053*math.pi/51480 + 183*math.pi*math.sqrt(2)/80080, 512*math.pi/15015,
          2048*math.pi/45045, 736*math.pi/15015]),
    ]
    for n, q, orbits, weights in configs:
        X, W = with_weights(orbits, weights)
        assert len(X) == 6*n*n + 2
        name = f"equiangular cubed sphere CS{n}"
        method = (f"{name}; explicit per-node weights and representatives from Table 1, expanded by "
                  "signed permutations. Exact formulas evaluated in binary64, no fit; source terms apply.")
        yield name, q, X, W, CUBED_AUTHOR, CUBED_ANALYTIC, method


# Published Table 7 observed degree at harmonic tolerance 1e-14; not a theorem.
CUBED_DEGREES = {1:3,2:7,3:11,4:15,5:11,6:15,7:15,8:19,9:19,10:23,11:23,12:27,
                 13:27,14:31,15:31,16:35,17:35,18:39,19:39,20:43,21:43,22:47,23:47,
                 24:51,25:51,26:55,27:55,28:59,29:59,30:63,31:63,32:67,64:139}


def numerical_candidates(archive, max_points):
    digest = hashlib.sha256(Path(archive).read_bytes()).hexdigest()
    if digest != CUBED_ARCHIVE_SHA:
        raise ValueError(f"Unexpected authors' archive SHA-256: {digest}; expected {CUBED_ARCHIVE_SHA}")
    with zipfile.ZipFile(archive) as z:
        for n, q in CUBED_DEGREES.items():
            count = 6*n*n + 2
            if count > max_points:
                continue
            filename = f"xyzwCS{n}.txt"
            rows = np.loadtxt(io.BytesIO(z.read(filename)))
            assert rows.shape == (count, 4)
            name = f"equiangular cubed sphere CS{n} (authors' numerical table)"
            method = (f"{filename}, unchanged Cartesian nodes and surface-measure weights from authors' "
                      f"archive (SHA-256 {CUBED_ARCHIVE_SHA}), Table 7 observed numerical precision at absolute real orthonormal harmonic tolerance 1e-14; "
                      "no coordinate or weight correction. Independent Atlas numerical checks and CI proof required. "
                      "No separate data license specified in archive readme; original source terms apply.")
            yield name, q, rows[:, :3], rows[:, 3], CUBED_AUTHOR, CUBED_NUMERICAL, method


def harmonic_residual(X, W, q, *, include_real=False):
    """Independent all-m errors: normalized complex, optionally absolute real."""
    theta = np.arccos(np.clip(X[:,2], -1, 1))
    phi = np.arctan2(X[:,1], X[:,0])
    errs, real_errs = [], []
    for l in range(q+1):
        err = 0.
        real_err = 0.
        for m in range(-l, l+1):
            exact = math.sqrt(4*math.pi) if l == 0 else 0.
            delta = W @ sph_harm_y(l, m, theta, phi) - exact
            err = max(err, abs(delta) / AREA)
            if include_real:
                # The paper uses the real orthonormal basis: Y_l^0 and,
                # up to signs, sqrt(2) Re/Im Y_l^m for m > 0 (Section 2).
                # Its Eq. (11) uses ABSOLUTE, not area-normalized, errors.
                if m == 0:
                    real_err = max(real_err, abs(delta.real))
                elif m > 0:
                    real_err = max(real_err, math.sqrt(2)*abs(delta.real),
                                   math.sqrt(2)*abs(delta.imag))
        errs.append(float(err))
        real_errs.append(float(real_err))
    return (errs, real_errs) if include_real else errs


def validate(candidate):
    name, q, X, W, author, source, method = candidate
    assert len(X) == len(W) and np.isfinite(X).all() and np.isfinite(W).all()
    assert math.isclose(W.sum(), AREA, rel_tol=0, abs_tol=1e-11)
    assert margin("sphere", X) > -1e-12
    assert np.max(abs(np.linalg.norm(X, axis=1)-1)) < 1e-12
    tree = cKDTree(X)
    nearest = float(tree.query(X, k=2)[0][:,1].min())
    assert nearest > 1e-8
    # The tetrahedron has coordinate-swap mirror symmetry; all other listed
    # geometries have inversion as an improper weighted orthogonal symmetry.
    def matches(Y):
        dist, index = tree.query(Y)
        return (max(dist) < 1e-10 and len(set(index)) == len(X)
                and max(abs(W - W[index])) < 1e-11)
    assert matches(-X) or matches(X[:, [1, 0, 2]]), name
    mono = moment_residual("sphere", q, X, W)
    next_mono = moment_residual("sphere", q+1, X, W)
    if source == CUBED_NUMERICAL:
        harmonics, paper_harmonics = harmonic_residual(X, W, q+1, include_real=True)
    else:
        harmonics = harmonic_residual(X, W, q+1)
    # Unchanged through-degree acceptance; the interval proof is separate.
    assert mono < 1e-11 and max(harmonics[:-1]) < 1e-11, name
    if source == CUBED_NUMERICAL:
        # The degree in Table 7 is OBSERVED at its specified real-harmonic
        # tolerance, not a maximal exact algebraic degree. At high resolution
        # the first failing harmonic can be smaller than 1e-10 after area
        # normalization, so check the paper's actual diagnostic convention.
        assert paper_harmonics[-1] > CUBED_OBSERVED_TOL, (name, paper_harmonics[-1])
    else:
        assert harmonics[-1] > 1e-10, (name, harmonics[-1])
    quality = "PI" if W.min() > 0 else "NI"
    symmetry = rule_symmetry_key(dict(domain="sphere", nodes=X, weights=W))
    stats = (name, q, len(X), quality, symmetry, mono, max(harmonics[:-1]), next_mono,
             harmonics[-1], nearest, float(W.min()), float(W @ W))
    print("\t".join(map(str, stats)))
    reference = {MCLAREN: 63, CUBED_ANALYTIC: 66, CUBED_NUMERICAL: 65}[source]
    if source == CUBED_NUMERICAL:
        method += " The reported degree is numerical, not a proved full algebraic degree in the paper."
    r = dict(id=f"CA-S2-{q:02d}-{len(X)}-{quality}-{TAG}", family=FAMILY, domain="sphere",
             dimension=3, degree=q, points=len(X), quality=quality, origin="literature",
             status="proposed", symmetry=symmetry, author=author, reference=reference, source=source, method=method,
             numerical_check={"monomial_max_normalized": mono, "harmonic_max_normalized": max(harmonics[:-1]),
                              "next_degree_harmonic_max_normalized": harmonics[-1]},
             nodes=X.tolist(), weights=W.tolist())
    if source == CUBED_NUMERICAL:
        r["numerical_check"].update(
            published_real_harmonic_max_absolute=max(paper_harmonics[:-1]),
            next_degree_published_real_harmonic_max_absolute=paper_harmonics[-1],
            next_degree_harmonic_exceeds_atlas_tolerance=harmonics[-1] > RES_TOL)
    return r, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cubed-zip", type=Path)
    p.add_argument("--max-points", type=int, default=1000)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    winners = {}
    candidates = list(exact_candidates())
    if args.cubed_zip:
        candidates.extend(numerical_candidates(args.cubed_zip, args.max_points))
    for c in candidates:
        r, stats = validate(c)
        # Prefer smaller node count, then PI over signed at equal count,
        # then smaller L2 sum. At identical numerical score prefer listed
        # exact published formulas over unchanged numerical tables.
        rank = (r["points"], r["quality"] != "PI", round(stats[-1], 13))
        old = winners.get(r["degree"])
        if old is None or rank < old[0]:
            winners[r["degree"]] = rank, r, stats
    for q, (_, r, stats) in sorted(winners.items()):
        file = args.out / (r["id"] + ".json")
        file.write_text(dumps_rule(r), encoding="utf8")
        print("WINNER", file, stats[0])


if __name__ == "__main__":
    main()
