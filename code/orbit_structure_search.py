"""Orbit-structure search for symmetric cubature rules on the cube and the tetrahedron.

A symmetric rule is fixed by its orbit structure: how many orbits of every orbit
type (centre, symmetry lines, mirror planes, general position) it has. For a
degree n and a symmetry group G this program

1. lists the orbit types of G (fixed subspaces of the stabilizers), their orbit
   sizes and free parameters, and the number E of G-invariant moment equations;
2. enumerates orbit structures with N nodes in ascending order of N, keeping
   only those with unknowns >= E, the stratum condition (unknowns outside every
   symmetry stratum >= E - rank of the invariant basis on the stratum), and the
   equidistance bound in angle space: with h = (V / N)^(1/3) the mean node
   spacing in the angle space (cube: theta = arccos x, volume pi^3; tetrahedron:
   phi = sqrt(lambda) on the unit sphere, volume pi^2 / 8), a line type of
   length L (fundamental part, angle space) carries L / h +- 1 orbits and a
   plane type of area A carries A / h^2 - (nodes of its boundary lines) +- 1;
3. tries every structure with K random starts drawn from a generator seeded by
   (seed, degree, group, structure, start index): every orbit representative is
   drawn uniformly (angle-space measure) on its stratum, all weights equal;
4. runs a short Levenberg-Marquardt solve with the exponential boundary
   penalty and early stop on stagnation (the solver of cubature_generic.py),
   then pulls near-solutions inside and polishes them.

The first PI rule (positive weights, nodes in the closed domain) ends the
search for (degree, group); PO rules found on the way are kept as well. Every
solution is written with its seed to the --out file (JSON lines).

This tool uses random starts with stored seeds on purpose; the default
deterministic single start of cubature_generic.py is not changed by it.

Modes:
  --check-atlas   orbit counts of the best atlas PI rules against the bounds
  (default)       search, e.g.
  python code/orbit_structure_search.py --domain cube --degrees 9 --groups Oh --starts 20 --out o.jsonl
"""

import argparse
import itertools
import json
from rule_io import unpack_rule, pack_rule
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from rule_paths import family_directories, domain_directory

import cubature_generic as cg  # noqa: E402


# ---------------------------------------------------------------------------
# Symmetry groups
# ---------------------------------------------------------------------------


def permutation_parity(perm):
    """0 for an even permutation, 1 for an odd one."""
    inversions = 0
    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            if perm[i] > perm[j]:
                inversions = inversions + 1
    return inversions % 2


CUBE_GROUPS = {
    # name: predicate on (perm, signs) of the signed permutation (M x)_i = s_i x_{p_i}
    "Oh": lambda p, s: True,
    "O": lambda p, s: (permutation_parity(p) == 0) == (s.count(-1) % 2 == 0),
    "Td": lambda p, s: s.count(-1) % 2 == 0,
    "Th": lambda p, s: permutation_parity(p) == 0,
    "D4h": lambda p, s: p[2] == 2,
    "D3d": lambda p, s: len(set(s)) == 1,
    "S6": lambda p, s: len(set(s)) == 1 and permutation_parity(p) == 0,
    "D2h": lambda p, s: tuple(p) == (0, 1, 2),
}

TETRA_GROUPS = {
    # name: predicate on the vertex permutation (vertex k -> vertex perm[k])
    "Td": lambda p: True,
    "T": lambda p: permutation_parity(p) == 0,
    "D2d": lambda p: {frozenset((p[0], p[1])), frozenset((p[2], p[3]))}
    == {frozenset((0, 1)), frozenset((2, 3))},
    "C3v": lambda p: p[0] == 0,
    "D2": lambda p: tuple(p) in ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0)),
    "C2v": lambda p: tuple(p) in ((0, 1, 2, 3), (1, 0, 2, 3), (0, 1, 3, 2), (1, 0, 3, 2)),
    "C3": lambda p: p[0] == 0 and permutation_parity(p) == 0,
    "C2": lambda p: tuple(p) in ((0, 1, 2, 3), (1, 0, 3, 2)),
    "Cs": lambda p: tuple(p) in ((0, 1, 2, 3), (1, 0, 2, 3)),
}


class Group:
    """A finite symmetry group: affine transforms, and the action on angle space."""

    def __init__(self, domain, name):
        self.domain = domain
        self.name = name
        self.transforms = []
        self.labels = []
        if domain == "cube":
            for perm in itertools.permutations(range(3)):
                for signs in itertools.product((1, -1), repeat=3):
                    if not CUBE_GROUPS[name](perm, list(signs)):
                        continue
                    matrix = np.zeros((3, 3))
                    for row in range(3):
                        matrix[row, perm[row]] = float(signs[row])
                    self.transforms.append(cg.AffineTransform(matrix, np.zeros(3)))
                    self.labels.append((perm, signs))
            self.centre = np.zeros(3)
        else:
            vertices = np.zeros((4, 3))
            for axis in range(3):
                vertices[axis + 1, axis] = 1.0
            for perm in itertools.permutations(range(4)):
                if not TETRA_GROUPS[name](perm):
                    continue
                translation = vertices[perm[0]].copy()
                linear = np.zeros((3, 3))
                for axis in range(3):
                    linear[:, axis] = vertices[perm[axis + 1]] - translation
                self.transforms.append(cg.AffineTransform(linear, translation))
                self.labels.append(perm)
            self.centre = np.full(3, 0.25)
        self.order = len(self.transforms)


def null_space(matrix, tol=1e-9):
    """Orthonormal basis (columns) of the null space of a matrix."""
    if matrix.shape[0] == 0:
        return np.eye(matrix.shape[1])
    _, singular, right_t = np.linalg.svd(matrix, full_matrices=True)
    rank = int(np.sum(singular > tol))
    return right_t[rank:].T.copy()


def same_span(basis_a, basis_b):
    """True if two column bases span the same linear subspace."""
    if basis_a.shape[1] != basis_b.shape[1]:
        return False
    if basis_a.shape[1] == 0:
        return True
    rank = np.linalg.matrix_rank(np.hstack([basis_a, basis_b]), tol=1e-8)
    return rank == basis_a.shape[1]


def contained_in(basis_small, basis_big):
    """True if span(basis_small) lies in span(basis_big)."""
    if basis_small.shape[1] == 0:
        return True
    if basis_big.shape[1] == 0:
        return False
    rank = np.linalg.matrix_rank(np.hstack([basis_big, basis_small]), tol=1e-8)
    return rank == basis_big.shape[1]


class OrbitType:
    """One orbit type: a fixed subspace (through the centre) and its data."""

    def __init__(self, basis, stabilizer, group):
        self.basis = basis
        self.dim = basis.shape[1]
        self.stabilizer = stabilizer
        self.size = group.order // len(stabilizer)
        self.unknowns = self.dim + 1
        # Distinct images g S of the subspace.
        images = []
        for transform in group.transforms:
            image = transform.linear @ basis
            if not any(same_span(image, other) for other in images):
                images.append(image)
        self.images = images
        self.fundamental_measure = None
        self.inside_types = []
        self.restricted_rank = None
        self.name = ""


def orbit_types(group):
    """All orbit types of a group: fixed subspaces of stabilizers, up to conjugacy."""
    dimension = 3
    identity = np.eye(dimension)
    subspaces = [identity.copy()]
    for transform in group.transforms:
        basis = null_space(transform.linear - identity)
        if not any(same_span(basis, other) for other in subspaces):
            subspaces.append(basis)
    changed = True
    while changed:
        changed = False
        current = list(subspaces)
        for basis_a, basis_b in itertools.combinations(current, 2):
            # Intersection: x = A a = B b.
            if basis_a.shape[1] == 0 or basis_b.shape[1] == 0:
                inter = np.zeros((dimension, 0))
            else:
                coeffs = null_space(np.hstack([basis_a, -basis_b]))
                inter = basis_a @ coeffs[: basis_a.shape[1]]
                if inter.shape[1] > 0:
                    q, r = np.linalg.qr(inter)
                    keep = np.abs(np.diag(r)) > 1e-9
                    inter = q[:, keep]
            if not any(same_span(inter, other) for other in subspaces):
                subspaces.append(inter)
                changed = True
    types = []
    for basis in subspaces:
        stabilizer = [
            idx
            for idx, transform in enumerate(group.transforms)
            if np.allclose(transform.linear @ basis, basis, atol=1e-9)
        ]
        # Keep only fixed spaces of their stabilizer (closure check).
        constraint = np.vstack([group.transforms[idx].linear - identity for idx in stabilizer])
        fixed = null_space(constraint)
        if fixed.shape[1] != basis.shape[1]:
            continue
        candidate = OrbitType(basis, stabilizer, group)
        if any(
            other.dim == candidate.dim and any(same_span(image, other.basis) for image in candidate.images)
            for other in types
        ):
            continue
        types.append(candidate)
    types.sort(key=lambda t: (t.dim, -t.size))
    for orbit_type in types:
        for other in types:
            if other.dim > orbit_type.dim:
                continue
            if any(contained_in(other.basis, image) for image in orbit_type.images):
                orbit_type.inside_types.append(other)
    counter = {}
    for orbit_type in types:
        key = orbit_type.dim
        counter[key] = counter.get(key, 0) + 1
        orbit_type.name = f"{'PLAG'[orbit_type.dim]}{orbit_type.size}" + (
            "" if sum(1 for t in types if t.dim == key and t.size == orbit_type.size) == 1
            else chr(ord("a") + counter[key] - 1)
        )
    return types


# ---------------------------------------------------------------------------
# Angle space: measures and uniform sampling on strata
# ---------------------------------------------------------------------------


def angle_volume(domain):
    """Volume of the domain in angle space."""
    if domain == "cube":
        return math.pi ** 3
    return math.pi ** 2 / 8.0


def tetra_vertex_blocks(group, orbit_type):
    """Orbits of the stabilizer on the 4 vertices (blocks of equal barycentrics)."""
    parent = list(range(4))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for idx in orbit_type.stabilizer:
        perm = group.labels[idx]
        for k in range(4):
            a = find(k)
            b = find(perm[k])
            if a != b:
                parent[a] = b
    blocks = {}
    for k in range(4):
        blocks.setdefault(find(k), []).append(k)
    return list(blocks.values())


def tetra_block_space(blocks):
    """Orthonormal basis of {phi in R^4 : phi constant on every block}."""
    columns = []
    for block in blocks:
        column = np.zeros(4)
        column[block] = 1.0 / math.sqrt(len(block))
        columns.append(column)
    return np.array(columns).T


def cube_polytope_measure(basis):
    """k-volume of {t : basis t in [-1,1]^3} (k = 1, 2), in x coordinates."""
    k = basis.shape[1]
    if k == 0:
        return 1.0
    if k == 1:
        bound = min(1.0 / abs(v) for v in basis[:, 0] if abs(v) > 1e-12)
        return 2.0 * bound
    if k == 2:
        rows = []
        for i in range(3):
            if np.linalg.norm(basis[i]) > 1e-12:
                rows.append((basis[i], 1.0))
                rows.append((-basis[i], 1.0))
        vertices = []
        for (a1, b1), (a2, b2) in itertools.combinations(rows, 2):
            mat = np.array([a1, a2])
            if abs(np.linalg.det(mat)) < 1e-12:
                continue
            point = np.linalg.solve(mat, np.array([b1, b2]))
            if all(a @ point <= b + 1e-9 for a, b in rows):
                if not any(np.linalg.norm(point - v) < 1e-9 for v in vertices):
                    vertices.append(point)
        vertices.sort(key=lambda v: math.atan2(v[1], v[0]))
        area = 0.0
        for i in range(len(vertices)):
            a = vertices[i]
            b = vertices[(i + 1) % len(vertices)]
            area = area + 0.5 * (a[0] * b[1] - a[1] * b[0])
        return abs(area)
    return 8.0


def tetra_sphere_measure(space, rng, samples=2_000_000):
    """Measure of the unit sphere of span(space) inside the positive orthant of R^4."""
    k = space.shape[1] - 1
    if k == 0:
        return 1.0
    if k == 1:
        # Great arc between the two positive endpoints: all of the circle in
        # span(space) with phi >= 0. The block space has non-negative columns,
        # so the positive part is the arc between the columns.
        return math.acos(max(-1.0, min(1.0, float(space[:, 0] @ space[:, 1]))))
    gauss = rng.standard_normal((samples, space.shape[1]))
    points = gauss @ space.T
    inside = np.all(points >= 0.0, axis=1)
    sphere_area = 2.0 * math.pi ** ((k + 1) / 2.0) / math.gamma((k + 1) / 2.0)
    return sphere_area * float(np.mean(inside))


def attach_measures(domain, group, types, rng):
    """Fundamental measure (angle space) of every orbit type."""
    for orbit_type in types:
        if orbit_type.dim == 3:
            orbit_type.fundamental_measure = angle_volume(domain) / group.order
            continue
        if orbit_type.dim == 0:
            orbit_type.fundamental_measure = 1.0
            continue
        if domain == "cube":
            measure = cube_polytope_measure(orbit_type.basis) * (math.pi / 2.0) ** orbit_type.dim
        else:
            blocks = tetra_vertex_blocks(group, orbit_type)
            measure = tetra_sphere_measure(tetra_block_space(blocks), rng)
        orbit_type.fundamental_measure = len(orbit_type.images) * measure / orbit_type.size


def sample_on_type(domain, group, orbit_type, rng):
    """A point uniform (angle-space measure) on the stratum of an orbit type, in x."""
    if orbit_type.dim == 0:
        return group.centre.copy()
    if domain == "cube":
        basis = orbit_type.basis
        radius = 0.5 * math.pi * math.sqrt(3.0)
        while True:
            coords = rng.uniform(-radius, radius, size=basis.shape[1])
            theta = basis @ coords
            if np.all(np.abs(theta) <= 0.5 * math.pi):
                return -np.sin(theta)
    blocks = tetra_vertex_blocks(group, orbit_type)
    space = tetra_block_space(blocks)
    while True:
        phi = space @ rng.standard_normal(space.shape[1])
        if np.all(phi <= 0.0):
            phi = -phi
        if np.all(phi >= 0.0):
            phi = phi / np.linalg.norm(phi)
            lam = phi * phi
            return lam[1:].copy()


# ---------------------------------------------------------------------------
# Expected orbit counts from the equidistance bound
# ---------------------------------------------------------------------------


def mean_spacing(domain, num_points):
    """Mean node spacing h = (V / N)^(1/3) in angle space."""
    return (angle_volume(domain) / float(num_points)) ** (1.0 / 3.0)


def boundary_line_nodes(plane_type, types, spacing):
    """Expected number of orbits of the lines bounding one fundamental plane piece.

    The lines in the closure of the plane stratum carry about L / h orbits each
    (fundamental length L). Every orbit of a line type lies on
    (number of plane images through one line image) planes; counted per plane
    orbit piece this is the multiplicity factor below.
    """
    total = 0.0
    for line_type in plane_type.inside_types:
        if line_type.dim != 1:
            continue
        line_basis = line_type.basis
        planes_through_line = sum(1 for image in plane_type.images if contained_in(line_basis, image))
        # nodes of the line type lying in the union of the plane images,
        # converted to plane-orbit units: (size_line * k_line) * planes / size_plane
        expected_line_orbits = line_type.fundamental_measure / spacing
        total = total + expected_line_orbits * line_type.size * planes_through_line / plane_type.size
    return total


def expected_counts(domain, types, num_points):
    """Expected orbit count of every line and plane type for N nodes."""
    spacing = mean_spacing(domain, num_points)
    expected = {}
    for orbit_type in types:
        if orbit_type.dim == 1:
            expected[orbit_type.name] = orbit_type.fundamental_measure / spacing
        elif orbit_type.dim == 2:
            raw = orbit_type.fundamental_measure / spacing ** 2
            expected[orbit_type.name] = raw - boundary_line_nodes(orbit_type, types, spacing)
    return expected


def count_window(value, tolerance):
    """Integers k >= 0 with |k - value| <= tolerance."""
    low = max(0, math.ceil(value - tolerance - 1e-12))
    high = math.floor(value + tolerance + 1e-12)
    return list(range(low, high + 1))


# ---------------------------------------------------------------------------
# Atlas rules: symmetry detection and orbit structure
# ---------------------------------------------------------------------------


def load_atlas_rules(repo_root, domain, quality="PI"):
    """All atlas rules of a domain with the given quality."""
    atlas_domain = "cube" if domain == "cube" else "tetra"
    rules = []
    rules_dir = os.path.join(repo_root, "rules")
    for family, _ in family_directories(rules_dir):
        folder = domain_directory(rules_dir, family, atlas_domain)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.endswith(".json"):
                with open(os.path.join(folder, name)) as handle:
                    data = unpack_rule(json.load(handle))
                if data.get("quality") == quality:
                    rules.append(data)
    return rules


def load_best_atlas_rules(repo_root, domain, quality="PI"):
    """For each degree the atlas rule with fewest nodes among rules of quality and degree >= n."""
    atlas_domain = "cube" if domain == "cube" else "tetra"
    rules = []
    rules_dir = os.path.join(repo_root, "rules")
    for family, _ in family_directories(rules_dir):
        folder = domain_directory(rules_dir, family, atlas_domain)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".json"):
                continue
            with open(os.path.join(folder, name)) as handle:
                data = unpack_rule(json.load(handle))
            if data.get("quality") != quality:
                continue
            rules.append(data)
    best = {}
    max_degree = max(rule["degree"] for rule in rules)
    for degree in range(1, max_degree + 1):
        candidates = [rule for rule in rules if rule["degree"] >= degree]
        if candidates:
            best[degree] = min(candidates, key=lambda rule: (rule["points"], -rule["degree"]))
    return best


def rule_is_invariant(nodes, weights, transforms, tol=1e-7):
    """True if the weighted node set is invariant under all transforms."""
    from scipy.spatial import cKDTree

    tree = cKDTree(nodes)
    for transform in transforms:
        images = nodes @ transform.linear.T + transform.translation
        distance, index = tree.query(images)
        if float(distance.max()) > tol:
            return False
        if float(np.max(np.abs(weights[index] - weights))) > tol * max(1.0, float(np.max(weights))):
            return False
    return True


def conjugating_elements(domain):
    """Transforms of the full group (Oh or Td), for conjugate subgroups."""
    return Group(domain, "Oh" if domain == "cube" else "Td").transforms


def detect_symmetry(domain, nodes, weights, group_names):
    """Largest listed group (or a conjugate) leaving the rule invariant.

    Returns (group, nodes mapped so that the rule is invariant under the group
    itself) or (None, nodes).
    """
    full = conjugating_elements(domain)
    for name in group_names:
        group = Group(domain, name)
        for element in full:
            # Rule invariant under g H g^-1 <=> rule mapped by g^-1 invariant under H.
            inverse = np.linalg.inv(element.linear)
            mapped = (nodes - element.translation) @ inverse.T
            if rule_is_invariant(mapped, weights, group.transforms):
                return group, mapped
    return None, nodes


def classify_orbits(group, types, nodes):
    """Number of orbits of every type in a G-invariant node set."""
    counts = {orbit_type.name: 0 for orbit_type in types}
    orbits = cg.cluster_points_into_orbits(nodes, group.transforms, tol=1e-6)
    for orbit in orbits:
        basis = orbit.subspace_basis
        found = None
        for orbit_type in types:
            if orbit_type.dim != basis.shape[1] or orbit_type.size != orbit.size:
                continue
            if any(same_span(image, basis) for image in orbit_type.images):
                found = orbit_type
                break
        if found is None:
            raise RuntimeError("orbit of unknown type")
        counts[found.name] = counts[found.name] + 1
    return counts


def check_atlas(domain, degrees, group_names, tolerance, out_path, symmetric_only=False):
    """Print orbit counts of the best atlas PI rules against the equidistance bound.

    With symmetric_only the smallest PI rule (degree >= n) that has one of the
    listed symmetries is taken instead of the smallest PI rule.
    """
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    best = load_best_atlas_rules(repo_root, domain)
    if symmetric_only:
        all_rules = sorted(load_atlas_rules(repo_root, domain), key=lambda rule: rule["points"])
        best = {}
        for degree in degrees:
            for rule in all_rules:
                if rule["degree"] < degree:
                    continue
                group, _ = detect_symmetry(
                    domain, np.asarray(rule["nodes"], dtype=float), np.asarray(rule["weights"], dtype=float), group_names
                )
                if group is not None:
                    best[degree] = rule
                    break
    rng = np.random.default_rng(12345)
    type_cache = {}
    records = []
    for degree in degrees:
        rule = best.get(degree)
        if rule is None:
            continue
        nodes = np.asarray(rule["nodes"], dtype=float)
        weights = np.asarray(rule["weights"], dtype=float)
        group, mapped = detect_symmetry(domain, nodes, weights, group_names)
        if group is None:
            print(f"n={degree:2d} N={rule['points']:5d} {rule['id']}: no listed symmetry")
            records.append({"degree": degree, "id": rule["id"], "N": rule["points"], "group": None})
            continue
        if group.name not in type_cache:
            types = orbit_types(group)
            attach_measures(domain, group, types, rng)
            type_cache[group.name] = types
        types = type_cache[group.name]
        counts = classify_orbits(group, types, mapped)
        expected = expected_counts(domain, types, rule["points"])
        parts = []
        inside = True
        for orbit_type in types:
            if orbit_type.dim in (1, 2):
                value = expected[orbit_type.name]
                ok = abs(counts[orbit_type.name] - value) <= tolerance + 1e-12
                inside = inside and ok
                parts.append(f"{orbit_type.name}:{counts[orbit_type.name]}/{value:.1f}{'' if ok else '!'}")
            else:
                parts.append(f"{orbit_type.name}:{counts[orbit_type.name]}")
        print(f"n={degree:2d} N={rule['points']:5d} {group.name:3s} {' '.join(parts)} {'in' if inside else 'OUT'}  {rule['id']}")
        records.append({
            "degree": degree, "id": rule["id"], "N": rule["points"], "group": group.name,
            "counts": counts, "expected": expected, "inside": inside,
        })
    if out_path:
        with open(out_path, "w") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")



# ---------------------------------------------------------------------------
# Structure enumeration and random-start solves
# ---------------------------------------------------------------------------


def invariant_rank_on_type(sym_basis, domain, group, orbit_type, rng):
    """Rank of the invariant basis restricted to the stratum of an orbit type."""
    if orbit_type.dim == 0:
        return 1
    limit = min(sym_basis.num_basis, math.comb(sym_basis.degree + orbit_type.dim, orbit_type.dim))
    points = np.array([sample_on_type(domain, group, orbit_type, rng) for _ in range(limit + 20)])
    values = sym_basis.evaluate_values(points)
    singular = np.linalg.svd(values, compute_uv=False)
    return int(np.sum(singular > 1e-9 * singular[0]))


class SearchSetup:
    """Everything fixed for one (domain, degree, group)."""

    def __init__(self, domain, degree, group_name, rng):
        self.domain = domain
        self.degree = degree
        self.group = Group(domain, group_name)
        self.types = orbit_types(self.group)
        attach_measures(domain, self.group, self.types, rng)
        base = cg.CubeBasis(3, degree) if domain == "cube" else cg.SimplexBasis(3, degree)
        self.sym_basis = cg.SymmetricBasis(base, group_name, self.group.transforms)
        self.equations = self.sym_basis.num_basis
        for orbit_type in self.types:
            if orbit_type.dim < 3:
                orbit_type.restricted_rank = invariant_rank_on_type(
                    self.sym_basis, domain, self.group, orbit_type, rng
                )

    def structure_ok(self, counts):
        """Unknowns >= E and the stratum condition for every stratum."""
        unknowns = sum(counts[t.name] * t.unknowns for t in self.types)
        if unknowns < self.equations:
            return False
        for orbit_type in self.types:
            if orbit_type.dim == 3:
                continue
            inside_names = {t.name for t in orbit_type.inside_types}
            outside = sum(counts[t.name] * t.unknowns for t in self.types if t.name not in inside_names)
            if outside < self.equations - orbit_type.restricted_rank:
                return False
        return True

    def structures(self, num_points, tolerance, line_scale, plane_scale, window="both", order="bound"):
        """Admissible orbit structures with exactly N nodes, closest to the bound first.

        window "both": |k - expected| <= tolerance for lines and planes (the
        equidistance bound); "upper": only k <= expected + tolerance (a line of
        length L cannot carry more than about L / h + 1 nodes of spacing h), with
        the raw plane area A / h^2 as the plane bound.
        """
        expected = expected_counts(self.domain, self.types, num_points)
        spacing = mean_spacing(self.domain, num_points)
        general = [t for t in self.types if t.dim == 3][0]
        choices = []
        centre = []
        for orbit_type in self.types:
            if orbit_type.dim == 0:
                choices.append([0, 1])
                centre.append(0.5)
            elif orbit_type.dim == 1:
                value = line_scale * expected[orbit_type.name]
                if window == "upper":
                    choices.append(list(range(0, math.floor(value + tolerance + 1e-12) + 1)))
                else:
                    choices.append(count_window(value, tolerance))
                centre.append(value)
            elif orbit_type.dim == 2:
                value = plane_scale * expected[orbit_type.name]
                if window == "upper":
                    raw = plane_scale * orbit_type.fundamental_measure / spacing ** 2
                    choices.append(list(range(0, math.floor(raw + tolerance + 1e-12) + 1)))
                else:
                    choices.append(count_window(value, tolerance))
                centre.append(value)
        lower = [t for t in self.types if t.dim < 3]
        found = []

        def recurse(position, combo, used):
            if position == len(lower):
                rest = num_points - used
                if rest % general.size != 0:
                    return
                counts = {t.name: k for k, t in zip(combo, lower)}
                counts[general.name] = rest // general.size
                if not self.structure_ok(counts):
                    return
                score = sum((k - c) ** 2 for k, c in zip(combo, centre))
                if order == "unknowns":
                    # Most unknowns (fewest nodes on symmetry strata) first.
                    score = -sum(counts[t.name] * t.unknowns for t in self.types) + 1e-6 * score
                if order == "tight":
                    # Fewest unknowns above the equation count first (no free
                    # parameters wasted), then closest to the bound.
                    surplus = sum(counts[t.name] * t.unknowns for t in self.types) - self.equations
                    score = surplus + 1e-6 * score
                found.append((score, counts))
                return
            orbit_type = lower[position]
            for k in choices[position]:
                if used + k * orbit_type.size > num_points:
                    break
                recurse(position + 1, combo + [k], used + k * orbit_type.size)

        recurse(0, [], 0)
        found.sort(key=lambda item: (item[0], sorted(item[1].items())))
        return [counts for _, counts in found]

    def random_orbits(self, counts, rng):
        """Orbits with representatives drawn uniformly (angle space) on their strata."""
        num_points = sum(counts[t.name] * t.size for t in self.types)
        orbits = []
        for orbit_type in self.types:
            for _ in range(counts[orbit_type.name]):
                while True:
                    point = sample_on_type(self.domain, self.group, orbit_type, rng)
                    size, origin, basis, _ = cg.compute_orbit_subspace(point, self.group.transforms)
                    if size == orbit_type.size and basis.shape[1] == orbit_type.dim:
                        break
                coords = basis.T @ (point - origin) if basis.shape[1] > 0 else np.zeros(0)
                orbits.append(cg.SymmetryOrbit(
                    size=size, subspace_origin=origin, subspace_basis=basis,
                    subspace_coords=coords, weight_sqrt=math.sqrt(1.0 / num_points),
                    initial_point=point.copy(),
                ))
        return orbits


def quick_then_full_solve(sym_basis, orbits, quick_steps, quick_window, screen):
    """Short penalised LM; continue with the full single-start pipeline only if promising."""
    params = cg.pack_orbit_parameters(orbits)
    res, bdist, _, quick_params = cg.solve_geodesic_levenberg_marquardt(
        sym_basis, orbits, params, max_steps=quick_steps, stagnation_window=quick_window,
        initial_damping=0.25, geodesic_threshold=0.05, penalty_margin=0.0, penalty_weight=25.0,
        require_interior=False, phase_label="Q", weight_norm_direction=True,
    )
    if res > screen:
        return None, res
    warm = cg.unpack_orbit_parameters(orbits, quick_params)
    solution = cg.solve_from_single_start(sym_basis, warm)
    return solution, res


def solution_record(setup, counts, seed_list, solution, elapsed, command):
    """JSON record of one converged rule."""
    scale = setup.sym_basis.base_basis.volume
    nodes = solution.nodes
    weights = solution.weights * scale
    residual = cg.compute_monomial_residual(
        "cube" if setup.domain == "cube" else "simplex", 3, setup.degree, nodes, weights
    )
    return {
        "domain": setup.domain, "degree": setup.degree, "group": setup.group.name,
        "N": int(len(weights)), "quality": solution.quality, "structure": counts,
        "seed": seed_list, "moment_residual": float(solution.moment_residual),
        "monomial_residual": float(residual), "boundary_distance": float(solution.boundary_distance),
        "min_weight": float(weights.min()), "seconds": round(elapsed, 2), "command": command,
        "nodes": nodes.tolist(), "weights": weights.tolist(),
    }


def search_degree_group(domain, degree, group_name, group_index, args, out_handle, command):
    """Ascending-N structure search for one degree and group; returns the best PI N."""
    started = time.time()
    setup_rng = np.random.default_rng([args.seed, degree, group_index, 0])
    setup = SearchSetup(domain, degree, group_name, setup_rng)
    n_low = max(1, cg.point_count_lower_bound("cube" if domain == "cube" else "simplex", 3, degree))
    if args.min_points is not None:
        n_low = max(n_low, args.min_points)
    n_high = args.max_points
    best_pi = None
    best_po = None
    tried = 0
    for num_points in range(n_low, n_high + 1):
        if best_pi is not None or time.time() - started > args.time_limit:
            break
        if best_po is not None and args.stop_at_po:
            break
        structures = setup.structures(num_points, args.tolerance, args.line_scale, args.plane_scale, args.window, args.order)
        for s_index, counts in enumerate(structures[: args.max_structures]):
            if best_pi is not None or time.time() - started > args.time_limit:
                break
            for start in range(args.starts):
                seed_list = [args.seed, degree, group_index, num_points, s_index, start]
                rng = np.random.default_rng(seed_list)
                orbits = setup.random_orbits(counts, rng)
                t0 = time.time()
                solution, quick_res = quick_then_full_solve(
                    setup.sym_basis, orbits, args.quick_steps, args.quick_window, args.screen
                )
                tried = tried + 1
                if solution is None:
                    continue
                record = solution_record(setup, counts, seed_list, solution, time.time() - t0, command)
                if record["monomial_residual"] > 1e-11:
                    continue
                out_handle.write(json.dumps(pack_rule(record)) + "\n")
                out_handle.flush()
                if solution.quality == "PI":
                    best_pi = num_points
                    print(f"  {domain} n={degree} {group_name} N={num_points} PI structure={counts} start={start} "
                          f"bdist={record['boundary_distance']:.2e} wmin={record['min_weight']:.2e}", flush=True)
                    break
                if best_po is None:
                    best_po = num_points
                    print(f"  {domain} n={degree} {group_name} N={num_points} PO structure={counts} start={start}", flush=True)
    elapsed = time.time() - started
    summary = {"summary": True, "domain": domain, "degree": degree, "group": group_name,
               "equations": setup.equations, "PI": best_pi, "PO": best_po, "starts": tried,
               "seconds": round(elapsed, 1), "command": command}
    out_handle.write(json.dumps(summary) + "\n")
    out_handle.flush()
    print(f"{domain} n={degree:2d} {group_name:3s} E={setup.equations:4d} PI={best_pi} PO={best_po} "
          f"starts={tried} {elapsed:.1f}s", flush=True)
    return best_pi, best_po


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain", choices=("cube", "tetra"), required=True)
    parser.add_argument("--degrees", default="1-30", help="e.g. 5-12 or 7,9,11")
    parser.add_argument("--groups", default=None, help="comma list, default all of the domain, largest first")
    parser.add_argument("--tolerance", type=float, default=1.0, help="+- window of the line/plane counts")
    parser.add_argument("--check-atlas", action="store_true")
    parser.add_argument("--symmetric-only", action="store_true", help="check: smallest PI rule with a listed symmetry")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--starts", type=int, default=20, help="random starts per structure")
    parser.add_argument("--max-structures", type=int, default=12, help="structures tried per N")
    parser.add_argument("--max-points", type=int, default=None, help="largest N (default: best atlas PI N)")
    parser.add_argument("--min-points", type=int, default=None,
                        help="smallest N (default: the classical lower bound dim P_floor(n/2))")
    parser.add_argument("--window", choices=("both", "upper"), default="both", help="two-sided bound or upper bound only")
    parser.add_argument("--order", choices=("bound", "unknowns", "tight"), default="bound",
                        help="structures per N: closest to the bound first, most unknowns first, "
                             "or fewest unknowns above the equation count first")
    parser.add_argument("--time-limit", type=float, default=1e9, help="seconds per (degree, group)")
    parser.add_argument("--max-factor", type=float, default=1.2, help="largest N = factor * best atlas PI N")
    parser.add_argument("--line-scale", type=float, default=1.0, help="factor on the expected line counts")
    parser.add_argument("--plane-scale", type=float, default=1.0, help="factor on the expected plane counts")
    parser.add_argument("--quick-steps", type=int, default=60)
    parser.add_argument("--quick-window", type=int, default=12)
    parser.add_argument("--screen", type=float, default=1e-3, help="continue a start if the quick residual is below")
    parser.add_argument("--stop-at-po", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    degrees = []
    for part in args.degrees.split(","):
        if "-" in part:
            low, high = part.split("-")
            degrees.extend(range(int(low), int(high) + 1))
        else:
            degrees.append(int(part))
    all_groups = list(CUBE_GROUPS if args.domain == "cube" else TETRA_GROUPS)
    group_names = args.groups.split(",") if args.groups else all_groups
    if args.check_atlas:
        check_atlas(args.domain, degrees, group_names, args.tolerance, args.out, args.symmetric_only)
        return
    if not args.verbose:
        cg.log_message = lambda message: None
    command = "python code/orbit_structure_search.py " + " ".join(sys.argv[1:])
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    best_atlas = load_best_atlas_rules(repo_root, args.domain)
    out_path = args.out or f"orbit_search_{args.domain}.jsonl"
    with open(out_path, "a") as out_handle:
        for degree in degrees:
            max_points = args.max_points
            if max_points is None:
                max_points = int(args.max_factor * best_atlas[degree]["points"]) if degree in best_atlas else 10 ** 6
            local = argparse.Namespace(**vars(args))
            local.max_points = max_points
            for group_index, group_name in enumerate(group_names):
                search_degree_group(args.domain, degree, group_name, all_groups.index(group_name),
                                    local, out_handle, command)


if __name__ == "__main__":
    main()
