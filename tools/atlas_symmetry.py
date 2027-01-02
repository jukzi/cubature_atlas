"""Numerical symmetry classification of stored cubature rules (not an interval proof)."""
import itertools
from itertools import product
import numpy as np

DIM = {"interval": 1, "triangle": 2, "square": 2, "tetra": 3, "cube": 3, "pyramid": 3, "sphere": 3, "ball": 3, "shell": 3, "prism": 3, "disk": 2, "torus": 3, "cylinder": 3, "cone": 3, "tesseract": 4, "pentatope": 4, "hyperball": 4, "sphere3": 4, "line_gauss": 1, "plane_gauss": 2, "space_gauss": 3, "hyperspace_gauss": 4}
# The Gaussian-weight domains (whole space R^d, weight exp(-|x|^2)) have the symmetry group O(d) of the ball
# (the full group of the interval is its reflection) and share the logic of the matching round domain.
LIKE = {"line_gauss": "interval", "plane_gauss": "disk", "space_gauss": "ball", "hyperspace_gauss": "hyperball"}
SIGNED = {"interval", "square", "cube", "pyramid", "sphere", "ball", "shell", "tesseract", "hyperball", "sphere3", "line_gauss", "plane_gauss", "space_gauss", "hyperspace_gauss"}

def domain_maps(dom):
    """Symmetry maps of the domain: signed permutation matrices (box domains) or vertex permutations (simplex)."""
    dom = LIKE.get(dom, dom)
    d = DIM[dom]
    maps = []
    if dom == "prism":
        # (permutation of the three triangle vertices, sign of z)
        for p in itertools.permutations(range(3)):
            for sz in (1, -1):
                maps.append((p, sz))
    elif dom in SIGNED:
        for p in itertools.permutations(range(d)):
            for s in product([1.0, -1.0], repeat=d):
                if dom == "pyramid" and (p[2] != 2 or s[2] != 1):
                    continue
                m = np.zeros((d, d))
                for i in range(d):
                    m[i, p[i]] = s[i]
                maps.append(m)
    else:
        for p in itertools.permutations(range(d + 1)):
            maps.append(p)
    return maps


def map_nodes(dom, g, x):
    dom = LIKE.get(dom, dom)
    if dom == "prism":
        p, sz = g
        b = np.hstack([1.0 - x[:, :2].sum(axis=1, keepdims=True), x[:, :2]])
        return np.hstack([b[:, list(p)][:, 1:], sz * x[:, 2:3]])
    if dom in SIGNED:
        return x @ g.T
    b = np.hstack([1.0 - x.sum(axis=1, keepdims=True), x])
    return b[:, list(g)][:, 1:]


def sorted_rows(z):
    """Rows of z in lexicographic order of their values rounded to 1e-6 (mapped copies of a node land on the same key)."""
    key = np.round(z, 6) + 0.0
    return z[np.lexsort(key.T[::-1])]


def rot_order(m):
    """Smallest k with m^k = identity (m is a signed permutation matrix)."""
    q = m.copy()
    for k in range(1, 9):
        if np.allclose(q, np.eye(len(m))):
            return k
        q = q @ m
    return 0


def perm_order(p):
    q = tuple(range(len(p)))
    for k in range(1, 9):
        q = tuple(p[i] for i in q)
        if q == tuple(range(len(p))):
            return k
    return 0


def group_name(dom, h):
    """Name of the subgroup h of the symmetry group of the domain.
    Square and cube: Schoenflies symbols. Triangle and tetrahedron: permutation group of the vertices."""
    dom = LIKE.get(dom, dom)
    n = len(h)
    if n <= 1:
        return "C1"
    if dom == "interval":
        return "C2"
    if dom in ("triangle", "tetra"):
        orders = [perm_order(p) for p in h]
        if dom == "triangle":
            return {6: "S3", 3: "C3", 2: "C2"}.get(n, "G%d" % n)
        if n == 4:
            return "C4" if 4 in orders else "V4"
        return {24: "S4", 12: "A4", 8: "D4", 6: "S3", 3: "C3", 2: "C2"}.get(n, "G%d" % n)
    if dom == "prism":
        return prism_schoenflies(h)
    d = DIM[dom]
    inv = any(np.allclose(m, -np.eye(d)) for m in h)
    proper = [m for m in h if np.linalg.det(m) > 0]
    improper = [m for m in h if np.linalg.det(m) < 0]
    c4 = any(rot_order(m) == 4 for m in proper)
    if dom == "pyramid":
        return {8: "C4v", 4: "C4" if c4 else "C2v", 2: "C2" if proper and not improper else "Cs"}[n]
    if dom == "square":
        if n == 8:
            return "D4"
        if n == 4:
            return "C4" if c4 else "D2"
        if n == 2:
            return "C2" if inv else "D1"
        return "G%d" % n
    s4 = any(rot_order(m) == 4 for m in improper)
    allp = len(improper) == 0
    if n == 48:
        return "Oh"
    if n == 24:
        return "Th" if inv else ("O" if allp else "Td")
    if n == 16:
        return "D4h"
    if n == 12:
        return "D3d" if inv else "T"
    if n == 8:
        if inv:
            return "C4h" if c4 else "D2h"
        if allp:
            return "D4"
        return "C4v" if c4 else "D2d"
    if n == 6:
        if inv:
            return "S6"
        return "D3" if allp else "C3v"
    if n == 4:
        if inv:
            return "C2h"
        if allp:
            return "C4" if c4 else "D2"
        return "S4" if s4 else "C2v"
    if n == 3:
        return "C3"
    if n == 2:
        return "Ci" if inv else ("C2" if allp else "Cs")
    return "G%d" % n


def prism_schoenflies(h):
    """Schoenflies symbol of a subgroup h of D3h (elements: vertex permutation, sign of z)."""
    n = len(h)
    if n == 12:
        return "D3h"
    if n == 6:
        if all(sz == 1 for p, sz in h):
            return "C3v"
        if all(perm_sign(p) == 1 for p, sz in h):
            return "C3h"
        return "D3"
    if n == 4:
        return "C2v"
    if n == 3:
        return "C3"
    if n == 2:
        p, sz = [g for g in h if g != ((0, 1, 2), 1)][0]
        return "C2" if perm_sign(p) == -1 and sz == -1 else "Cs"
    return "C1" if n == 1 else "G%d" % n


def perm_sign(p):
    """+1 for an even permutation, -1 for an odd one."""
    seen, sign = set(), 1
    for i in range(len(p)):
        if i in seen:
            continue
        j, length = i, 0
        while j not in seen:
            seen.add(j)
            j = p[j]
            length += 1
        if length % 2 == 0:
            sign = -sign
    return sign


# Stored key of the symmetry group (field "symmetry" of a rule file), per domain: key -> (order, Schoenflies symbol).
# The keys are short English words; the website shows a description per domain, the order and the symbol.
# A group outside this list is stored as its Schoenflies symbol in lower case (for example "d3d").
SYMMETRY_KEYS = {
    "interval": {"full": (2, "C2"), "none": (1, "C1")},
    "square": {"full": (8, "D4"), "chiral": (4, "C4"), "demi": (4, "D2"), "axes": (4, "D2"),
               "central": (2, "C2"), "mirror": (2, "D1"), "axis_mirror": (2, "D1"), "none": (1, "C1")},
    "pyramid": {"full": (8, "C4v"), "c4": (4, "C4"), "c2v": (4, "C2v"),
                "c2": (2, "C2"), "cs": (2, "Cs"), "none": (1, "C1")},
    "cube": {"full": (48, "Oh"), "demi": (24, "Td"), "chiral": (6, "S6"), "central": (2, "Ci"),
             "mirror": (2, "Cs"), "axis_mirror": (2, "Cs"), "d3d": (12, "D3d"), "none": (1, "C1")},
    "triangle": {"full": (6, "D3"), "chiral": (3, "C3"), "mirror": (2, "D1"), "none": (1, "C1")},
    "prism": {"full": (12, "D3h"), "c3h": (6, "C3h"), "c3v": (6, "C3v"), "d3": (6, "D3"), "c2v": (4, "C2v"),
              "c3": (3, "C3"), "mirror_h": (2, "Cs"), "mirror_v": (2, "Cs"), "c2": (2, "C2"), "none": (1, "C1")},
    # 4D: the full group of the tesseract is the hyperoctahedral group (order 384), that of the pentatope S5 (order 120);
    # every other subgroup is stored as "g<order>" (see symmetry_key)
    "tesseract": {"full": (384, "B4"), "none": (1, "C1")},
    "hyperball": {"full": (384, "B4"), "none": (1, "C1")},
    "sphere3": {"full": (384, "B4"), "none": (1, "C1")},
    "pentatope": {"full": (120, "S5"), "none": (1, "C1")},
    "tetra": {"full": (24, "Td"), "chiral": (12, "T"), "c3v": (6, "C3v"), "c3": (3, "C3"), "s4": (4, "S4"),
              "d2": (4, "D2"), "c2v": (4, "C2v"), "d2d": (8, "D2d"), "mirror": (2, "Cs"), "c2": (2, "C2"),
              "none": (1, "C1")},
}


def schoenflies(dom, h):
    """Schoenflies symbol of the subgroup h (triangle and tetrahedron as point groups of the regular simplex)."""
    dom = LIKE.get(dom, dom)
    n = len(h)
    if dom == "triangle":
        return {6: "D3", 3: "C3", 2: "D1", 1: "C1"}.get(n, "G%d" % n)
    if dom == "tetra":
        if n == 4:
            if any(perm_order(p) == 4 for p in h):
                return "S4"
            return "D2" if all(perm_sign(p) == 1 for p in h) else "C2v"
        if n == 2:
            return "C2" if all(perm_sign(p) == 1 for p in h) else "Cs"
        return {24: "Td", 12: "T", 8: "D2d", 6: "C3v", 3: "C3", 1: "C1"}.get(n, "G%d" % n)
    return group_name(dom, h)


def symmetry_key(dom, h):
    """Stored key of the subgroup h of the symmetry group of the domain (see SYMMETRY_KEYS)."""
    dom = LIKE.get(dom, dom)
    n = len(h)
    if dom == "disk":
        # the group of the disk is infinite, no rule is "full": rotations C_k, with reflections D_k
        if n <= 1:
            return "none"
        k, refl = disk_group(h)
        return ("d%d" if refl else "c%d") % k if k > 1 else "mirror"
    if dom in ("torus", "cylinder", "cone"):
        # infinite group (rotations about the axis, vertical mirrors, the mirror z -> -z): finite subgroup g<order>
        return "none" if n <= 1 else "g%d" % n
    full = len(domain_maps(dom))
    if n <= 1:
        return "none"
    if n == full:
        return "full"
    if dom in ("tesseract", "pentatope", "hyperball", "sphere3"):
        return "g%d" % n
    if dom == "prism":
        sym = prism_schoenflies(h)
        if sym == "Cs":
            return "mirror_h" if h[-1][1] == -1 or any(g[1] == -1 for g in h) else "mirror_v"
        return sym.lower()
    sym = schoenflies(dom, h)
    if dom == "square":
        swap = [m for m in h if abs(m[0, 1]) > 0.5]
        if sym == "C4":
            return "chiral"
        if sym == "D2":
            return "demi" if swap else "axes"
        if sym == "C2":
            return "central"
        if sym == "D1":
            return "mirror" if swap else "axis_mirror"
    if dom in ("cube", "sphere", "ball", "shell"):
        if sym == "Td":
            return "demi"
        if sym == "S6":
            return "chiral"
        if sym == "Ci":
            return "central"
        if sym == "Cs":
            # mirror plane x_i = +-x_j (a permutation) or x_i = 0 (a sign change)
            m = [g for g in h if not np.allclose(g, np.eye(3))][0]
            return "axis_mirror" if np.allclose(np.abs(m), np.eye(3)) else "mirror"
    if dom == "triangle":
        return {"C3": "chiral", "D1": "mirror"}.get(sym, sym.lower())
    if dom == "tetra":
        return {"T": "chiral", "Cs": "mirror"}.get(sym, sym.lower())
    return sym.lower()


def symmetry_display(dom, key, order=None):
    """[key, order, Schoenflies symbol] of a stored key (order and symbol from SYMMETRY_KEYS, else from the key)."""
    dom = LIKE.get(dom, dom)
    info = SYMMETRY_KEYS.get(dom, {}).get(key)
    if info:
        return [key, info[0], info[1]]
    return [key, order, key[:1].upper() + key[1:]]


def disk_maps(x, w, sc):
    """Symmetry maps of a rule on the unit disk: rotations about the centre and reflections in lines through it.
    The group of the disk is infinite; the maps that carry the weighted nodes onto themselves form a finite
    group C_k or D_k.  Candidates map the node of largest radius (the first of them) onto a node of the same
    radius and weight."""
    z0 = sorted_rows(np.hstack([x, w[:, None] * sc]))
    rad = np.hypot(x[:, 0], x[:, 1])
    if float(rad.max()) < 1e-12:
        return [np.eye(2)]
    i0 = int(np.argmax(rad - 1e-9 * np.arange(len(rad)) / len(rad)))
    cand = [j for j in range(len(w)) if abs(rad[j] - rad[i0]) < 1e-6 and abs(w[j] - w[i0]) * sc < 1e-5]
    a0 = np.arctan2(x[i0, 1], x[i0, 0])
    maps = []
    for j in cand:
        a1 = np.arctan2(x[j, 1], x[j, 0])
        c, s = np.cos(a1 - a0), np.sin(a1 - a0)
        rot = np.array([[c, -s], [s, c]])
        # reflection in the line at angle (a0 + a1) / 2 maps angle a0 to a1
        t = a0 + a1
        ref = np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]])
        for g in (rot, ref):
            z = sorted_rows(np.hstack([x @ g.T, w[:, None] * sc]))
            if float(np.abs(z - z0).max()) < 1e-5 and not any(np.allclose(g, h, atol=1e-7) for h in maps):
                maps.append(g)
    if not maps:
        maps = [np.eye(2)]
    return maps


def torus_maps(x, w, sc, R=2.0):
    """Symmetry maps of a rule on the torus: rotations about the z axis, mirrors in vertical planes through the axis and the
    sign change of z, in all combinations.  Candidates map the first node of largest weight and radius onto nodes of the same
    weight, distance from the axis and |z|."""
    z0 = sorted_rows(np.hstack([x, w[:, None] * sc]))
    rho = np.hypot(x[:, 0], x[:, 1])
    i0 = int(np.argmax(rho + 1e-9 * np.abs(x[:, 2])))
    a0 = np.arctan2(x[i0, 1], x[i0, 0])
    maps = []
    for j in range(len(w)):
        if abs(rho[j] - rho[i0]) > 1e-6 or abs(abs(x[j, 2]) - abs(x[i0, 2])) > 1e-6 or abs(w[j] - w[i0]) * sc > 1e-5:
            continue
        a1 = np.arctan2(x[j, 1], x[j, 0])
        c, s = np.cos(a1 - a0), np.sin(a1 - a0)
        rot = np.array([[c, -s], [s, c]])
        t = a0 + a1
        ref = np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]])
        for g2 in (rot, ref):
            for sz in (1.0, -1.0):
                g = np.zeros((3, 3))
                g[:2, :2] = g2
                g[2, 2] = sz
                z = sorted_rows(np.hstack([x @ g.T, w[:, None] * sc]))
                if float(np.abs(z - z0).max()) < 1e-5 and not any(np.allclose(g, h, atol=1e-7) for h in maps):
                    maps.append(g)
    return maps or [np.eye(3)]


def disk_group(h):
    """(number of rotations, has reflections) of a finite subgroup h of O(2)."""
    rots = [m for m in h if np.linalg.det(m) > 0]
    return len(rots), len(rots) != len(h)


def symmetry_maps(r):
    """All maps of the domain that carry the nodes with their weights onto nodes.
    Same matching tolerance as the orbit detection of Figure A: nodes within 1e-5 after weights are scaled to 1e3."""
    dom = LIKE.get(r["domain"], r["domain"])
    w = np.asarray([float(v) for v in r["weights"]], dtype=float)
    x = np.asarray([[float(v) for v in p] for p in r["nodes"]], dtype=float).reshape(len(w), -1)
    sc = 1e3 / max(float(np.abs(w).max()), 1e-300)
    if dom == "disk":
        return disk_maps(x, w, sc)
    if dom in ("torus", "cylinder", "cone"):
        return torus_maps(x, w, sc)
    z0 = sorted_rows(np.hstack([x, w[:, None] * sc]))
    h = []
    maps = domain_maps(dom)
    if (dom in SIGNED and len(x) >= 64 and x.shape[1] == 4
            and np.isfinite(x).all() and np.isfinite(w).all()):
        # A map can only match if its first row in the same stable rounded
        # lexicographic order matches the reference's first row. It is often
        # enough to just look at the few nodes tied for the smallest first
        # coordinate; this rejects asymmetric maps before their full sort.
        rounded = np.round(x, 6) + 0.0
        scaled = w * sc
        weight_key = np.round(scaled, 6) + 0.0
        matrices = np.asarray(maps)
        perms = np.argmax(np.abs(matrices), axis=2)
        signs = np.take_along_axis(matrices, perms[..., None], axis=2)[..., 0]
        eligible = np.zeros(len(maps), dtype=bool)
        # Batch maps with the same first coordinate and sign, so every map
        # in a batch has exactly the same candidates for its first row.
        for axis in range(x.shape[1]):
            for sign in (1., -1.):
                group = np.flatnonzero((perms[:, 0] == axis) & (signs[:, 0] == sign))
                if not len(group):
                    continue
                primary = sign * rounded[:, axis]
                candidates = np.flatnonzero(primary == primary.min())
                # A very large tie is not cheap to inspect in batch. Leave
                # those maps to the original full comparison.
                if len(candidates) > 1024:
                    eligible[group] = True
                    continue
                p, s = perms[group], signs[group]
                if len(candidates) > 1:
                    remaining = rounded[candidates[None, :, None], p[:, None, 1:]] * s[:, None, 1:]
                    weights = np.broadcast_to(weight_key[candidates], remaining.shape[:2])
                    first = candidates[np.lexsort((weights, *remaining.transpose(2, 0, 1)[::-1]), axis=1)[:, 0]]
                else:
                    first = np.full(len(group), candidates[0])
                rows = np.column_stack((x[first[:, None], p] * s, scaled[first]))
                eligible[group] = np.abs(rows - z0[0]).max(axis=1) < 1e-5
        maps = [g for g, ok in zip(maps, eligible) if ok]
    for g in maps:
        z = sorted_rows(np.hstack([map_nodes(dom, g, x), w[:, None] * sc]))
        if float(np.abs(z - z0).max()) < 1e-5:
            h.append(g)
    return h


def rule_symmetry_key(r):
    """Key of the symmetry group of the rule computed from its nodes and weights (the value of the field "symmetry")."""
    if "_symkey" not in r:
        h = symmetry_maps(r)
        r["_symkey"] = symmetry_key(r["domain"], h)
        r["_symorder"] = len(h)
    return r["_symkey"]


AXIAL_DOMAINS = ("torus", "cylinder", "cone")


def axial_best_symmetric(rule):
    """D2 about the axis, and independent horizontal reflection where possible.

    Fedotova, Medvedeva and Katsunova (2024), section 1, use D2 times
    the horizontal reflection for the torus. The same finite convention
    applies to the cylinder, and D2 alone to the cone. An order g8
    does not identify this subgroup (rotations and reflections can couple).
    """
    x = np.asarray(rule["nodes"], dtype=float)
    w = np.asarray(rule["weights"], dtype=float)
    horizontal = np.diag([1., 1., -1.])
    if np.max(np.hypot(x[:,0], x[:,1])) < 1e-12:
        # Every vertical-plane reflection and axial rotation fixes axis nodes.
        if rule["domain"] == "cone":
            return True
        sc = 1e3 / max(float(np.abs(w).max()), 1e-300)
        A = sorted_rows(np.c_[x,w*sc])
        B = sorted_rows(np.c_[x@horizontal.T,w*sc])
        return bool(np.max(np.abs(A-B)) < 1e-5)
    maps = symmetry_maps(rule)
    half = np.diag([-1., -1., 1.])
    if not any(np.allclose(g,half,atol=1e-7) for g in maps):
        return False
    if not any(g[2,2] > 0 and np.linalg.det(g[:2,:2]) < 0 for g in maps):
        return False
    return rule["domain"] == "cone" or any(np.allclose(g,horizontal,atol=1e-7) for g in maps)


def best_symmetric_rule(rule):
    """Eligibility for Best symmetric; the disk uses the finite D2 convention.

    Takaki, Forbes and Rolland (2022), section 3.2, use two perpendicular
    reflection axes for their fully symmetric disk rules. An even dihedral
    subgroup D_k contains D2, whereas C_k or odd D_k does not. The exact
    single node at the centre is invariant under every rotation/reflection.
    The actual stored symmetry key is intentionally not relabelled "full".
    """
    if rule["domain"] in AXIAL_DOMAINS:
        return axial_best_symmetric(rule)
    if LIKE.get(rule["domain"], rule["domain"]) != "disk":
        return rule_symmetry_key(rule) == "full"
    nodes = rule["nodes"]
    if len(nodes) == 1 and len(nodes[0]) == 2 and all(v == 0 for v in nodes[0]):
        return True
    key = rule_symmetry_key(rule)
    return (key.startswith("d") and key[1:].isdigit()
            and int(key[1:]) >= 2 and int(key[1:]) % 2 == 0)
