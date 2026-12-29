"""Import published reflection-free polyhedral cubatures of the unit sphere.

Exact formulas: Hardin--Sloane (1992), New spherical 4-designs, theorem 3
and the 16-point 5-design; McLaren (1963), Optimal numerical integration
on a sphere, the 24-, 30-, and 72-point rules. Other designs: unchanged
author point files (Hardin--Sloane, 1996), pinned by SHA-256.

Download the named files from https://neilsloane.com/sphdesigns/dim3/
into DIR. Then:
    python code/import_nonsymmetric_polyhedra.py --author-data DIR --out RESULTS

This importer does not vary, optimize or normalize any published point.
The analytic constructions are evaluated at 70 digits then rounded to
binary64. The 30- and 72-point McLaren rules have published unequal weights;
all other designs have equal weights 4*pi/N. The interval proof is
a separate Atlas verification step.
"""
import argparse
import hashlib
import itertools
from pathlib import Path
import shlex
import sys

from flint import arb, arb_mat, fmpq, ctx
from arb_helpers import sqrt, sin, cos, real_roots
import numpy as np
from scipy.special import sph_harm_y

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from import_sphere_literature import AREA, build_rule
from rule_io import dumps_rule
from sphere_polyhedra import has_improper_symmetry

AUTHOR_URL = "https://neilsloane.com/sphdesigns/dim3/"
HARDIN92 = "R. H. Hardin, N. J. A. Sloane, New spherical 4-designs, Discrete Mathematics 106/107 (1992), 255–264, https://doi.org/10.1016/0012-365X(92)90552-Q"
HARDIN96 = "R. H. Hardin, N. J. A. Sloane, McLaren’s improved snub cube and other new spherical designs in three dimensions, Discrete Comput. Geom. 15 (1996), 429–441, https://doi.org/10.1007/BF02711518"
MCLAREN63 = "A. D. McLaren, Optimal numerical integration on a sphere, Math. Comp. 17 (1963), 361–383, https://doi.org/10.1090/S0025-5718-1963-0159418-2"
AUTHOR_FILES = {
    (8, 36): "599c18e6aa64d240d5feef55986e32aadf93a6c4d01c0afd5604a032c6bcc5ff",
    (9, 48): "411897dd8e1a4f3fd1881e8d542c908bbb839728510610480a4fe3d84baea6ac",
    (10, 60): "6f6962d1e4e49db1afea36f200d74d2889c8042c9a743f23821e25caccaf1782",
    (11, 72): "f0692898bd70669898655bc108322b2663084b3f60f1dd0fbedbae7513d9700c",
    (12, 84): "e3c36c4948cfc7e978cab02f46daf1ab57219055b8b119a5957c1804b347c97a",
    (13, 96): "33ec9120c4f216f15032bd5b0fb1cec39fb8019874ad23463875e36a368c4fca",
    (14, 108): "d2ea38e1f5c554afe0741cc3ff87131700a75141c2df86ea93ac9e8b62f87f16",
}


def twisted_icosahedron():
    """Theorem 3, rotate one pentagonal half by pi/10; the poles are fixed."""
    z = 1 / sqrt(5)
    r = 2 / sqrt(5)
    rows = [[0, 0, 1], [0, 0, -1]]
    for k in range(5):
        a = 2 * arb.pi() * k / 5 + arb.pi() / 10
        b = 2 * arb.pi() * k / 5 + arb.pi() / 5
        rows.extend(([r * cos(a), r * sin(a), z],
                     [r * cos(b), r * sin(b), -z]))
    return np.array(rows, dtype=float)


def tetrahedral_sixteen():
    """Four tetrahedral and twelve opposite-parity cyclic points."""
    a = 1 / sqrt(3)
    roots = real_roots([1, -1, fmpq(7,45), fmpq(-1,243)])
    v = [sqrt(x) for x in sorted(roots)]
    rows = [[a * x, a * y, a * z] for x, y, z in
            itertools.product((-1, 1), repeat=3) if x * y * z == 1]
    for j in range(3):
        q = v[j:] + v[:j]
        rows.extend([sign * p for sign, p in zip(s, q)] for s in
                    itertools.product((-1, 1), repeat=3) if np.prod(s) == -1)
    return np.array(rows, dtype=float)


def improved_snub_cube(coefficients=(105, -105, 21, -1)):
    """McLaren: proper octahedral orbit of the three positive roots."""
    roots = real_roots(coefficients)
    v = [sqrt(t) for t in sorted(roots)]
    rows = []
    for p in itertools.permutations(range(3)):
        parity = (-1) ** sum(p[i] > p[j] for i in range(3) for j in range(i + 1, 3))
        rows.extend([s[i] * v[p[i]] for i in range(3)] for s in
                    itertools.product((-1, 1), repeat=3) if np.prod(s) * parity == 1)
    return np.array(rows, dtype=float)


def weighted_octahedron():
    """McLaren §6.2: axes and proper octahedral orbit, weights 16:21."""
    axes = np.vstack((np.eye(3), -np.eye(3)))
    orbit = improved_snub_cube((441, -441, 105, -5))
    return np.vstack((axes, orbit)), AREA * np.repeat([16, 21], [6, 24]) / (6*16 + 24*21)


def weighted_icosahedron():
    """McLaren §§6.3,6.42: vertices and proper icosahedral orbit, weights 125:143."""
    phi = (1 + sqrt(5)) / 2
    lam = 1 / sqrt(1 + phi**2)
    rho = phi * lam
    six = [(0, lam, rho), (0, -lam, rho), (-rho, 0, lam),
           (rho, 0, lam), (-lam, rho, 0), (lam, rho, 0)]
    vertices = [arb_mat([[x] for x in v]) for v in six]
    vertices += [-v for v in vertices]
    mu = [sqrt(k) for k in sorted(real_roots([2556125, -5112250, 3578575, -1043900, 115115, -3562, 9]), reverse=True)]
    rep = arb_mat([[(mu[3]-mu[2])/(2*rho)], [(mu[0]-mu[1])/(2*lam)],
                   [(mu[0]+mu[1])/(2*rho)]])
    def dot(a,b): return sum(x*y for x,y in zip(a,b))
    def norm(a): return sqrt(dot(a,a))
    def distance_upper(a):
        return sqrt(sum(abs(x).upper()**2 for x in a))
    assert abs(norm(rep)-1) < arb('1e-60')
    assert max(abs(dot(vertices[j], rep)-mu[j]) for j in range(6)) < arb('1e-60')
    def pair_frame(a,b):
        a,b=list(a),list(b)
        cross = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
                 a[0]*b[1]-a[1]*b[0]]
        return arb_mat([[a[i], b[i], cross[i]] for i in range(3)])
    source = pair_frame(vertices[0], vertices[1]).inv()
    target_dot = dot(vertices[0], vertices[1])
    orbit = []
    for a in vertices:
        for b in vertices:
            if abs(dot(a,b)-target_dot)>arb('1e-60'):
                continue
            rotation = pair_frame(a,b)*source
            assert abs(rotation.det()-1) < arb('1e-60')
            assert all(min(distance_upper(rotation*v-u) for u in vertices) < arb('1e-60')
                       for v in vertices)
            orbit.append(rotation*rep)
    assert len(orbit)==60
    return np.array([list(v) for v in vertices+orbit], dtype=float), AREA * np.repeat([125, 143], [12, 60]) / (12*125+60*143)


def read_author(directory, degree, count):
    name = f"des.3.{count}.{degree}.txt"
    path = directory / name
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != AUTHOR_FILES[degree, count]:
        raise ValueError(f"{name}: unexpected SHA-256 {actual}")
    x = np.loadtxt(path, dtype=float).reshape(-1, 3)
    if x.shape != (count, 3):
        raise ValueError(f"{name}: wrong coordinate count")
    return x, name


def harmonic_residual(x, w, degree):
    """Independent normalized full spherical harmonic errors, by degree."""
    z = np.clip(x[:, 2], -1, 1)  # evaluate theta; do not modify coordinates
    theta = np.arccos(z)
    phi = np.arctan2(x[:, 1], x[:, 0])
    errors = []
    for l in range(1, degree + 1):
        err = max(abs(np.dot(w, sph_harm_y(l, m, theta, phi))) / AREA
                  for m in range(-l, l + 1))
        errors.append(float(err))
    return errors


def make_rule(degree, x, author, source, method, reference, command, w=None):
    if w is None:
        w = np.full(len(x), AREA / len(x))
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("duplicate published node")
    if has_improper_symmetry(x, w):
        raise ValueError("published node set has orientation-reversing symmetry")
    errors = harmonic_residual(x, w, degree + 1)
    if max(errors[:-1]) > 1e-12:
        raise ValueError(f"degree {degree}: spherical harmonics {max(errors[:-1]):.3e}")
    if errors[-1] <= 1e-11:
        raise ValueError(f"degree {degree + 1} also exact: check advertised degree")
    rule = build_rule("polyhedra_nonsymmetric", "PHN", degree, x, w, author, source, method)
    rule["reference"] = reference
    rule["status"] = "proposed"
    rule["reproduce"] = {"script": "code/import_nonsymmetric_polyhedra.py", "seed": None, "command": command}
    print(f"{rule['id']}: harmonics {max(errors[:-1]):.3e}, next degree {errors[-1]:.3e}, Atlas symmetry {rule['symmetry']}", flush=True)
    return rule


def rules(directory, command):
    with ctx.workdps(70):
        yield make_rule(4, twisted_icosahedron(), "Hardin, Sloane", HARDIN92 + "; theorem 3, twist pi/10",
                        "Published analytic twisted icosahedral 4-design (opposite poles and two pentagons), evaluated at 70 digits; equal weights.", 67, command)
        yield make_rule(5, tetrahedral_sixteen(), "Hardin, Sloane", HARDIN92 + "; exact 16-point 5-design",
                        "Published 4 tetrahedral points and 12 opposite-parity cyclic points; squared coordinates solve the published cubic; evaluated at 70 digits; equal weights.", 67, command)
        yield make_rule(7, improved_snub_cube(), "McLaren", MCLAREN63 + "; 24-point degree-seven rule",
                        "Published proper octahedral orbit of the positive cubic roots for squared coordinates (improved snub cube); evaluated at 70 digits; equal weights.", 63, command)
        x, w = weighted_octahedron()
        yield make_rule(8, x, "McLaren", MCLAREN63 + "; §6.2, Table 2, 30-point degree-eight rule",
                        "Published octahedral axes and proper orbit of positive cubic roots for squared coordinates; evaluated at 70 digits; per-node weights 16:21.", 63, command, w)
        x, w = weighted_icosahedron()
        yield make_rule(14, x, "McLaren", MCLAREN63 + "; §§6.3,6.42, Table 2, 72-point degree-fourteen rule",
                        "Published icosahedral vertices and proper orbit of Cartesian representative from sextic roots; evaluated at 70 digits; per-node weights 125:143.", 63, command, w)
    for degree, count in AUTHOR_FILES:
        if degree in (8, 14):
            continue
        x, name = read_author(directory, degree, count)
        yield make_rule(degree, x, "Hardin, Sloane", HARDIN96 + "; author point file " + AUTHOR_URL + name,
                        "Author point coordinates unchanged; equal weights 4*pi/N. SHA-256 " + AUTHOR_FILES[degree, count], 64, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author-data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--equal-weight-alternatives", action="store_true",
                        help="Import the degree-eight and degree-fourteen author designs directly into EQW")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    command = "python " + shlex.join(sys.argv)
    if args.equal_weight_alternatives:
        generated = []
        for degree, count in ((8, 36), (14, 108)):
            x, name = read_author(args.author_data, degree, count)
            rule = make_rule(degree, x, "Hardin, Sloane", HARDIN96 + "; author point file " + AUTHOR_URL + name,
                             "Author point coordinates unchanged; equal weights 4*pi/N. SHA-256 " + AUTHOR_FILES[degree, count],
                             64, command)
            rule["family"] = "equal_weights"
            rule["id"] = rule["id"].replace("-PHN", "-EQW")
            generated.append(rule)
    else:
        generated = rules(args.author_data, command)
    for rule in generated:
        path = args.out / (rule["id"] + ".json")
        path.write_text(dumps_rule(rule), encoding="utf8")


if __name__ == "__main__":
    main()
