"""Render PNG previews of new or changed cubature rules in angle coordinates on the regular domain.

Intended for pull requests: finds added or modified rule JSON files against a git base ref
(or takes explicit rule files), renders light and dark PNGs for each rule, and writes a
manifest.json into the output directory so assemble_pages.py can publish them and post or
update a pull-request comment.

Needs numpy and matplotlib.
Usage:
    python tools/render_pr_rules.py --base origin/main --out site/rule-images
    python tools/render_pr_rules.py --out /tmp/rule-images rules/.../CA-T2-20-78-PI-MPC.json
"""
import argparse
import json
from rule_io import unpack_rule
from domain_order import DOMAINS, DOMAIN_ORDER
import math
from pathlib import Path
from pathlib import PurePosixPath
import re
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.patches import Rectangle, Circle

HPI = math.pi / 2.0
SQ3 = math.sqrt(3.0)
SQ23 = math.sqrt(2.0 / 3.0)
DPI = 150
LABEL = {
    "interval": "Interval",
    "triangle": "Triangle",
    "square": "Square",
    "tetra": "Tetrahedron",
    "cube": "Cube",
    "pyramid": "Pyramid",
    "sphere": "Sphere",
    "ball": "Ball",
    "shell": "Spherical shell",
    "prism": "Prism",
    "disk": "Disk",
    "torus": "Torus",
    "cylinder": "Cylinder",
    "cone": "Cone",
    "tesseract": "Tesseract",
    "pentatope": "Pentatope",
    "sphere3": "Hypersphere",
    "hyperball": "Hyperball",
    "line_gauss": "Line R, weight e^(-r^2)",
    "plane_gauss": "Plane R^2, weight e^(-r^2)",
    "space_gauss": "Space R^3, weight e^(-r^2)",
    "hyperspace_gauss": "Space R^4, weight e^(-r^2)",
}
DIM = {
    "interval": 1,
    "triangle": 2,
    "square": 2,
    "tetra": 3,
    "cube": 3,
    "pyramid": 3,
    "sphere": 3,
    "ball": 3,
    "shell": 3,
    "prism": 3,
    "disk": 2,
    "torus": 3,
    "cylinder": 3,
    "cone": 3,
    "tesseract": 4,
    "pentatope": 4,
    "sphere3": 4,
    "hyperball": 4,
    "line_gauss": 1,
    "plane_gauss": 2,
    "space_gauss": 3,
    "hyperspace_gauss": 4,
}
BOX = {"interval", "square", "cube", "tesseract"}
GAUSS = {"line_gauss", "plane_gauss", "space_gauss", "hyperspace_gauss"}
TORUS_R = 2.0  # ring radius of the torus surface (tube radius 1), as in build_atlas.TORUS_R
# Colors match tools/make_readme_figures.py for light and dark GitHub themes.
THEMES = {
    "light": {
        "bg": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "dom": "#9e9d97",
        "dom_back": "#cfcec8",
        "atlas": "#2a78d6",
        "po": "#1baf7a",
        "neg": "#d93b3b",
    },
    "dark": {
        "bg": "#0d1117",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "dom": "#6e737c",
        "dom_back": "#3c414a",
        "atlas": "#3987e5",
        "po": "#199e70",
        "neg": "#f05a5a",
    },
}
SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def asin1(x):
    """Angle coordinate on [-1, 1], scaled to [-1, 1] and extended smoothly via acosh."""
    if -1.0 <= x <= 1.0:
        return math.asin(x) / HPI
    ax = abs(x)
    val = 1.0 + math.log(ax + math.sqrt(ax * ax - 1.0)) / HPI
    return -val if x < 0.0 else val


def a_simp(lam):
    """Simplex barycentric angle arcsin(sqrt(lam)), extended smoothly outside [0, 1]."""
    if lam < 0.0:
        s = math.sqrt(-lam)
        return -math.log(s + math.sqrt(1.0 - lam))
    if lam > 1.0:
        r = math.sqrt(lam)
        return HPI + math.log(r + math.sqrt(lam - 1.0))
    return math.asin(math.sqrt(lam))


# Angle views of the round domains; same maps as site_template/index.html.
SHELL_I = 19.0 * math.pi / 32.0
QSC_H = math.sqrt(math.pi / 6.0)
QSC_C = ((-1, 0), (3, 0), (1, 0), (-3, 0), (-1, 2), (-1, -2))
QSC_N = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
QSC_U = ((0, 1, 0), (0, -1, 0), (-1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 1, 0))
QSC_V = ((0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1), (-1, 0, 0), (1, 0, 0))


def disk_lambert(x, y):
    """Lambert equal-area projection of the hemisphere over the unit disk."""
    r = math.hypot(x, y)
    if r <= 1.0:
        f = 1.0 / math.sqrt(1.0 + math.sqrt(max(0.0, (1.0 - r) * (1.0 + r))))
    else:
        f = math.sqrt(1.0 + math.sqrt((r - 1.0) * (r + 1.0))) / r
    return [x * f, y * f]


def ball_lambert_r3(r):
    if r < 0.001:
        z = r * r
        return 2.0 / math.pi * r * z * (2.0 / 3.0 + z * (1.0 / 5.0 + z * 3.0 / 28.0))
    if r <= 1.0:
        return 2.0 / math.pi * (math.asin(r) - r * math.sqrt(max(0.0, (1.0 - r) * (1.0 + r))))
    return 1.0 + 2.0 / math.pi * (r * math.sqrt((r - 1.0) * (r + 1.0)) + math.acosh(r))


def shell_r3(r):
    """Cube of the radius in the view of the shell: uniform for the density 1 / sqrt((1 - r) (r - 1/2))."""
    if r > 1.0:
        return 1.0 + math.sqrt(8.0 * (r - 1.0)) / SHELL_I
    if r < 0.5:
        return -math.sqrt(8.0 * (0.5 - r)) / (4.0 * SHELL_I)
    t = math.acos(max(-1.0, min(1.0, 3.0 - 4.0 * r)))
    return (19.0 * t / 32.0 - 3.0 * math.sin(t) / 8.0 + math.sin(2.0 * t) / 64.0) / SHELL_I


def cone_height(z):
    """Height coordinate of the cone view on [0, 1]: 1 - (1 + z / 2) sqrt(1 - z)."""
    if z < 0.0:
        return -cone_height(-z)
    if z > 1.0:
        return 1.0 + 1.5 * math.sqrt(z - 1.0)
    return 1.0 - (1.0 + z / 2.0) * math.sqrt(1.0 - z)


def sphere_qsc(p):
    """Net of the quadrilateralized spherical cube (equal area)."""
    r = math.sqrt(sum(float(v) ** 2 for v in p[:3]))
    k = max(range(3), key=lambda i: (abs(float(p[i])), -i))
    f = 2 * k + (1 if p[k] < 0 else 0)
    cx, cy = QSC_C[f]
    if not r > 0.0:
        return [cx * QSC_H, cy * QSC_H]
    n, u, v = (sum(float(a) * b for a, b in zip(p, axis)) / r for axis in (QSC_N[f], QSC_U[f], QSC_V[f]))
    t = math.atan2(v, u)
    sector = math.floor((t + math.pi / 4.0) / HPI)
    theta = t - sector * HPI
    mu = math.atan(12.0 / math.pi * (theta - math.asin(math.sin(theta) / math.sqrt(2.0))))
    den = math.cos(mu) ** 2 * (1.0 - math.cos(math.atan(1.0 / math.cos(theta))))
    rho = math.sqrt(max(0.0, (u * u + v * v) / (1.0 + n) / den))
    a = mu + sector * HPI
    return [QSC_H * (cx + r * rho * math.cos(a)), QSC_H * (cy + r * rho * math.sin(a))]


def angle_point(domain, p):
    """Map a physical node p into angle coordinates (matches site_template/index.html trigPt)."""
    if domain == "disk":
        return disk_lambert(float(p[0]), float(p[1]))
    if domain in ("ball", "shell"):
        r = math.sqrt(sum(float(v) ** 2 for v in p[:3]))
        if r < 1e-14:
            return [0.0, 0.0, 0.0]
        r3 = ball_lambert_r3(r) if domain == "ball" else shell_r3(r)
        f = math.copysign(abs(r3) ** (1.0 / 3.0), r3) / r
        return [float(v) * f for v in p[:3]]
    if domain == "cylinder":
        return disk_lambert(float(p[0]), float(p[1])) + [asin1(float(p[2]))]
    if domain == "cone":
        z = float(p[2])
        h = z if abs(z) > 1e-12 else 1e-12
        return disk_lambert(float(p[0]) / h, float(p[1]) / h) + [2.0 * cone_height(z) - 1.0]
    if domain == "torus":
        v = math.atan2(float(p[2]), math.hypot(float(p[0]), float(p[1])) - TORUS_R)
        return [math.atan2(float(p[1]), float(p[0])) / math.pi, (v + math.sin(v) / 2.0) / math.pi]
    if domain == "sphere":
        return sphere_qsc(p)
    if domain == "prism":
        return angle_point("triangle", p[:2]) + [asin1(float(p[2]))]
    if domain == "pyramid":
        h = 1 - p[2]
        z = (1 + asin1(2*p[2] - 1))/2
        if not h:
            return list(p[:3])
        return [(1-z)*asin1(p[0]/h), (1-z)*asin1(p[1]/h), z]
    if domain in BOX:
        return [asin1(float(v)) for v in p]
    d = DIM[domain]
    lam0 = 1.0 - sum(float(v) for v in p[:d])
    angles = [a_simp(lam0)]
    for k in range(d):
        angles.append(a_simp(float(p[k])))
    total = sum(angles)
    if not (abs(total) > 1e-12):
        return [float(v) for v in p[:d]]
    return [angles[k + 1] / total for k in range(d)]


def regular_point(domain, p):
    """Map reference simplex coordinates to the regular equilateral triangle or tetrahedron."""
    if domain == "triangle":
        x = float(p[0])
        y = float(p[1])
        return [x + 0.5 * y, y * SQ3 / 2.0]
    if domain == "prism":
        return regular_point("triangle", p) + [float(p[2])]
    if domain == "tetra":
        x = float(p[0])
        y = float(p[1])
        z = float(p[2])
        return [x + 0.5 * y + 0.5 * z, y * SQ3 / 2.0 + z * SQ3 / 6.0, z * SQ23]
    return [float(v) for v in p]


def regular_det(domain):
    """Volume scaling factor of regular_point."""
    if domain == "triangle":
        return SQ3 / 2.0
    if domain == "tetra":
        return (SQ3 / 2.0) * SQ23
    return 1.0


def trig_weight(domain, p, aw):
    """Cell-averaged Jacobian-scaled weight in angle coordinates (matches site_template/index.html)."""
    if domain == "disk":
        q = math.sqrt(abs(1.0 - float(p[0]) ** 2 - float(p[1]) ** 2))
        if q < 1e-6:
            lo = max(0.0, 1.0 - math.sqrt(aw / math.pi))
            return aw / max(1e-6, math.sqrt((1.0 - lo) * (1.0 + lo)))
        return aw / (2.0 * q)
    if domain == "ball":
        r = math.sqrt(sum(float(v) ** 2 for v in p[:3]))
        q = math.sqrt(abs((1.0 - r) * (1.0 + r)))
        if q < 1e-6:
            lo = max(0.0, 1.0 - max(1e-6, (3.0 * aw / (4.0 * math.pi)) ** (1.0 / 3.0)))
            return aw * (1.0 - ball_lambert_r3(lo)) / (1.0 - lo ** 3)
        return aw * 4.0 / (3.0 * math.pi * q)
    if domain == "shell":
        r = math.sqrt(sum(float(v) ** 2 for v in p[:3]))
        q = math.sqrt(abs((1.0 - r) * (r - 0.5)))
        if q < 1e-6:
            e = max(1e-6, min(0.25, aw / (4.0 * math.pi * r * r)))
            inner = r - e if r > 0.75 else r + e
            return aw * abs(shell_r3(r) - shell_r3(inner)) / (3.0 * r * r * e)
        return aw / (3.0 * SHELL_I * q)
    if domain == "cylinder":
        z = float(p[2])
        return trig_weight("disk", p[:2], aw) * 2.0 / (math.pi * math.sqrt(max(1.0 - z * z, 1e-4)))
    if domain == "cone":
        e = max(1e-6, min(0.5, (3.0 * aw / (4.0 * math.pi)) ** (1.0 / 3.0)))
        z = max(0.0, min(1.0, float(p[2])))
        if 1e-6 < z < 1.0 - 1e-6:
            dc = 3.0 * z / (2.0 * math.sqrt(1.0 - z))
        else:
            a, b = max(0.0, z - e), min(1.0, z + e)
            dc = 2.0 * (cone_height(b) - cone_height(a)) / (b - a)
            z = (a + b) / 2.0
        h = max(z, 1e-6)
        return trig_weight("disk", [float(p[0]) / h, float(p[1]) / h], aw / (h * h)) * dc
    if domain == "torus":
        return aw / (2.0 * math.pi * math.pi)
    if domain == "sphere":
        return aw
    if domain == "prism":
        z = float(p[2])
        zj = HPI * math.sqrt(max(1e-12, 1.0 - z * z)) if abs(z) <= 1.0 else HPI
        return trig_weight("triangle", p[:2], aw) / zj
    if domain == "pyramid":
        h = 1 - p[2]
        if not h:
            return aw
        ratio = (1 - angle_point(domain, p)[2])/h
        return ratio**2 * trig_weight("cube", [p[0]/h, p[1]/h, 2*p[2]-1], aw)
    if not (aw > 0.0):
        return 0.0
    d = DIM[domain]
    if d == 1:
        r0 = aw / 2.0
    elif d == 2:
        r0 = math.sqrt(aw / math.pi)
    else:
        r0 = (3.0 * aw / (4.0 * math.pi)) ** (1.0 / 3.0)
    if domain in BOX:
        jac = 1.0
        for k in range(d):
            xk = float(p[k])
            if abs(xk) <= 1.0:
                a = max(-1.0, xk - r0)
                b = min(1.0, xk + r0)
                if d == 1:
                    if xk - r0 < -1.0:
                        b = min(1.0, -1.0 + aw)
                    elif xk + r0 > 1.0:
                        a = max(-1.0, 1.0 - aw)
            else:
                a = xk - r0
                b = xk + r0
            du = asin1(b) - asin1(a)
            dx = b - a
            if du > 1e-15:
                jac *= dx / du
            else:
                jac *= HPI * math.sqrt(max(1e-12, abs(1.0 - xk * xk)))
        return aw / jac
    lam = [1.0 - sum(float(v) for v in p[:d])]
    for k in range(d):
        lam.append(float(p[k]))
    av = [a_simp(v) for v in lam]
    tot = sum(av)
    if not (abs(tot) > 1e-12):
        return aw
    prod = 1.0
    sumac = 0.0
    for k in range(d + 1):
        v = lam[k]
        if 0.0 <= v <= 1.0:
            lo = max(0.0, v - r0)
            hi = min(1.0, v + r0)
            if hi - lo < 1e-15:
                hi = min(1.0, lo + max(r0, 1e-9))
        else:
            lo = v - r0
            hi = v + r0
        dl = hi - lo
        ci = abs(a_simp(hi) - a_simp(lo)) / dl if dl > 1e-15 else 1.0
        if ci < 1e-12:
            ci = 1e-12
        prod *= ci
        sumac += abs(av[k]) / ci
    return (aw * prod * sumac / (abs(tot) ** (d + 1))) * regular_det(domain)


def in_domain(domain, p, tol=1e-12):
    """Return True if the physical node p lies in the closed reference domain."""
    if domain == "shell":
        return 0.5 - tol <= math.sqrt(float(p[0]) ** 2 + float(p[1]) ** 2 + float(p[2]) ** 2) <= 1.0 + tol
    if domain == "ball":
        return math.sqrt(float(p[0]) ** 2 + float(p[1]) ** 2 + float(p[2]) ** 2) <= 1.0 + tol
    if domain == "cylinder":
        return math.hypot(float(p[0]), float(p[1])) <= 1.0 + tol and abs(float(p[2])) <= 1.0 + tol
    if domain == "cone":
        return math.hypot(float(p[0]), float(p[1])) <= float(p[2]) + tol and float(p[2]) <= 1.0 + tol
    if domain == "torus":
        return abs(math.sqrt((math.hypot(float(p[0]), float(p[1])) - TORUS_R) ** 2 + float(p[2]) ** 2) - 1.0) <= tol
    if domain == "sphere":
        return abs(math.sqrt(float(p[0]) ** 2 + float(p[1]) ** 2 + float(p[2]) ** 2) - 1.0) <= tol
    if domain == "disk":
        return math.hypot(float(p[0]), float(p[1])) <= 1.0 + tol
    if domain == "interval":
        return abs(float(p[0])) <= 1.0 + tol
    if domain == "square":
        return abs(float(p[0])) <= 1.0 + tol and abs(float(p[1])) <= 1.0 + tol
    if domain == "prism":
        x = float(p[0])
        y = float(p[1])
        return x >= -tol and y >= -tol and 1.0 - x - y >= -tol and abs(float(p[2])) <= 1.0 + tol
    if domain == "pyramid":
        return p[2] >= -tol and max(abs(p[0]), abs(p[1])) + p[2] <= 1 + tol
    if domain == "cube":
        return abs(float(p[0])) <= 1.0 + tol and abs(float(p[1])) <= 1.0 + tol and abs(float(p[2])) <= 1.0 + tol
    if domain == "triangle":
        x = float(p[0])
        y = float(p[1])
        return x >= -tol and y >= -tol and 1.0 - x - y >= -tol
    if domain == "tetra":
        x = float(p[0])
        y = float(p[1])
        z = float(p[2])
        return x >= -tol and y >= -tol and z >= -tol and 1.0 - x - y - z >= -tol
    return True


def project_3d(pts, center, yaw=0.58, pitch=0.34):
    """Orthographic 3D projection returning (x2d, y2d, depth) for points centered around center."""
    arr = np.asarray(pts, dtype=float) - np.asarray(center, dtype=float)
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    # Map (X, Y, Z) with Z vertical onto screen (sx, sy) and depth sz (larger = closer).
    x = arr[:, 0]
    y = arr[:, 2]
    z = -arr[:, 1]
    x1 = cy * x + sy * z
    z1 = -sy * x + cy * z
    y1 = cp * y - sp * z1
    z2 = sp * y + cp * z1
    return np.column_stack((x1, y1)), z2


def gaussian_angles(nodes):
    # Same adaptive extent and semicircle CDF as the Atlas angle view.
    scale = 1.08 * max(1.0, float(np.max(np.abs(nodes))))
    u = np.asarray(nodes, dtype=float) / scale
    return (2.0 / math.pi) * (u * np.sqrt(np.maximum(0.0, 1.0 - u * u)) + np.arcsin(u))


def gaussian_relative_weights(nodes, weights):
    # Normalise in log space before exponentiation to avoid overflow.
    nodes = np.asarray(nodes, dtype=float)
    scale = 1.08 * max(1.0, float(np.max(np.abs(nodes))))
    u = np.minimum(0.999, np.abs(nodes) / scale)
    with np.errstate(divide="ignore"):
        logs = np.log(np.abs(weights)) + np.sum(nodes * nodes, axis=1)
        logs += 0.5 * np.sum(np.log1p(-u * u), axis=1)
    finite = np.isfinite(logs)
    scaled = np.zeros(len(weights), dtype=float)
    if np.any(finite):
        scaled[finite] = np.exp(logs[finite] - np.max(logs[finite]))
    return scaled


def draw_gaussian(ax, rule, theme):
    dom = rule["domain"]
    weights = np.asarray(rule["weights"], dtype=float)
    nodes = np.asarray(rule["nodes"], dtype=float).reshape(len(weights), DIM[dom])
    a = gaussian_angles(nodes)
    sizes = marker_sizes(dom, nodes, weights)
    colors = np.where(weights < 0, theme["neg"], theme["atlas"])
    ax.set_facecolor(theme["bg"])
    if DIM[dom] == 1:
        q = np.column_stack((a[:, 0], np.zeros(len(weights))))
        ax.plot([-1, 1], [0, 0], color=theme["dom"], linewidth=1.2)
        ax.set_ylim(-0.2, 0.2)
        ax.set_xlim(-1.08, 1.08)
    elif DIM[dom] == 2:
        q = a
        ax.axhline(0, color=theme["dom"], linewidth=1.0)
        ax.axvline(0, color=theme["dom"], linewidth=1.0)
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal")
    else:
        q, depth = project_3d(a, np.zeros(3))
        for axis in np.eye(3):
            ends, _ = project_3d(np.array([-axis, axis]), np.zeros(3))
            ax.plot(ends[:, 0], ends[:, 1], color=theme["dom"], linewidth=1.0)
        order = np.argsort(depth)
        q, sizes, colors = q[order], sizes[order], colors[order]
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect("equal")
    ax.scatter(q[:, 0], q[:, 1], s=sizes, c=colors, alpha=0.88, linewidths=0.0, zorder=3)
    ax.axis("off")


def marker_sizes(domain, nodes, weights):
    """Compute scatter marker areas proportional to Jacobian-scaled weights, with >= 1 pixel minimum."""
    n = len(weights)
    if domain in GAUSS:
        scaled = gaussian_relative_weights(nodes, weights)
    else:
        scaled = np.array([trig_weight(domain, p, abs(float(w))) for p, w in zip(nodes, weights)], dtype=float)
    mean_w = float(np.mean(scaled)) if n > 0 else 1.0
    if not (mean_w > 0.0):
        mean_w = 1.0
    rel = scaled / mean_w
    if DIM[domain] == 1:
        base = max(18.0, min(180.0, 900.0 / max(n, 1) ** 0.75))
    elif DIM[domain] == 2 or domain in ("sphere", "torus"):
        base = max(6.0, min(220.0, 2200.0 / max(n, 1) ** 0.82))
    else:
        base = max(4.5, min(160.0, 1600.0 / max(n, 1) ** 0.72))
    # Guarantee every node renders with at least 1 visible pixel (diameter >= 2 px at DPI).
    min_pt2 = max(4.0 if n <= 300 else 2.0, (2.0 * 72.0 / DPI) ** 2)
    return np.maximum(base * rel, min_pt2)


def angles_4d(dom, nodes):
    """Angle coordinates of the 4D nodes: arcsin(x) / (pi / 2) on the tesseract, arcsin(sqrt(lambda)) / (pi / 2) with the four
    barycentric coordinates x_1 .. x_4 on the pentatope; four columns in [-1, 1] resp. [0, 1]."""
    if dom == "hyperspace_gauss":
        return gaussian_angles(nodes)
    if dom in ("hyperball", "sphere3"):
        return nodes
    if dom == "tesseract":
        return np.arcsin(np.clip(nodes, -1.0, 1.0)) / HPI
    return np.arcsin(np.sqrt(np.clip(nodes, 0.0, 1.0))) / HPI


def draw_rule_4d(fig, rule, theme):
    """Two projections of a 4D rule (angle coordinates 1, 2 and 3, 4), the area of a marker is proportional to the weight."""
    dom = rule["domain"]
    weights = np.asarray(rule["weights"], dtype=float)
    a = angles_4d(dom, np.asarray(rule["nodes"], dtype=float).reshape(len(weights), 4))
    round4 = dom in ("sphere3", "hyperball")
    gaussian = dom == "hyperspace_gauss"
    lo = -1.0 if dom == "tesseract" or round4 or gaussian else 0.0
    if gaussian:
        sizes = marker_sizes(dom, np.asarray(rule["nodes"], dtype=float).reshape(len(weights), 4), weights)
    else:
        sizes = 2.0 + 60.0 * np.abs(weights) / max(float(np.abs(weights).max()), 1e-300)
    for k, (i, j) in enumerate(((0, 1), (2, 3))):
        ax = fig.add_subplot(1, 2, k + 1)
        ax.set_facecolor(theme["bg"])
        if gaussian:
            ax.axhline(0, color=theme["dom"], linewidth=1.0)
            ax.axvline(0, color=theme["dom"], linewidth=1.0)
        elif round4:
            ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor=theme["dom"], linewidth=1.4, zorder=1))
        else:
            ax.add_patch(Rectangle((lo, lo), 1.0 - lo, 1.0 - lo, fill=False, edgecolor=theme["dom"], linewidth=1.4, zorder=1))
        color = np.where(weights < 0.0, theme["neg"], theme["atlas"])
        ax.scatter(a[:, i], a[:, j], s=sizes, c=color, linewidths=0.0, zorder=2)
        ax.set_aspect("equal")
        ax.set_xlim(lo - 0.08, 1.08)
        ax.set_ylim(lo - 0.08, 1.08)
        ax.set_title(("projection (%s, %s)" % ("xyzw"[i], "xyzw"[j])) if round4 else "angles %d, %d" % (i + 1, j + 1), color=theme["ink2"], fontsize=9.0)
        ax.axis("off")


def draw_rule(ax, rule, theme):
    """Draw a single cubature rule in angle coordinates on the regular domain."""
    dom = rule["domain"]
    if dom in GAUSS:
        return draw_gaussian(ax, rule, theme)
    weights = np.asarray(rule["weights"], dtype=float)
    nodes = np.asarray(rule["nodes"], dtype=float).reshape(len(weights), DIM[dom])
    transformed = np.array([regular_point(dom, angle_point(dom, p)) for p in nodes], dtype=float)
    sizes = marker_sizes(dom, nodes, weights)
    inside = np.array([in_domain(dom, p) for p in nodes], dtype=bool)
    negative = weights < 0.0

    ax.set_facecolor(theme["bg"])

    if dom == "interval":
        ax.plot([-1.0, 1.0], [0.0, 0.0], color=theme["dom"], linewidth=1.8, zorder=1)
        for tick in (-1.0, 0.0, 1.0):
            ax.plot([tick, tick], [-0.045, 0.045], color=theme["dom"], linewidth=1.2, zorder=1)
        q = np.column_stack((transformed[:, 0], np.zeros(len(weights))))
        pad_x = max(0.14, float(np.max(np.abs(transformed[:, 0]))) - 0.92)
        ax.set_xlim(-1.0 - pad_x, 1.0 + pad_x)
        ax.set_ylim(-0.20, 0.20)
        centroid = np.array([0.0, 0.0])
    elif dom == "triangle":
        verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, SQ3 / 2.0]], dtype=float)
        ax.add_patch(Polygon(verts, closed=True, fill=False, edgecolor=theme["dom"], linewidth=1.4, zorder=1))
        q = transformed
        centroid = np.mean(verts, axis=0)
        all_xy = np.vstack((verts, q)) if len(q) else verts
        span = max(float(np.ptp(all_xy[:, 0])), float(np.ptp(all_xy[:, 1])), 1.0)
        pad = 0.08 * span
        ax.set_xlim(float(np.min(all_xy[:, 0])) - pad, float(np.max(all_xy[:, 0])) + pad)
        ax.set_ylim(float(np.min(all_xy[:, 1])) - pad, float(np.max(all_xy[:, 1])) + pad)
    elif dom in ("square", "sphere", "disk", "torus"):
        q = transformed
        centroid = np.array([0.0, 0.0])
        verts = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=float)
        if dom == "disk":
            ax.add_patch(Circle((0.0, 0.0), 1.0, fill=False, edgecolor=theme["dom"], linewidth=1.4, zorder=1))
        elif dom == "sphere":
            for cx, cy in QSC_C:
                ax.add_patch(Rectangle((QSC_H * (cx - 1), QSC_H * (cy - 1)), 2 * QSC_H, 2 * QSC_H, fill=False,
                                       edgecolor=theme["dom"], linewidth=1.4, zorder=1))
            verts = QSC_H * np.array([[-4.0, -3.0], [4.0, -3.0], [4.0, 3.0], [-4.0, 3.0]])
        else:
            ax.add_patch(Rectangle((-1.0, -1.0), 2.0, 2.0, fill=False, edgecolor=theme["dom"], linewidth=1.4, zorder=1))
        all_xy = np.vstack((verts, q)) if len(q) else verts
        span = max(float(np.ptp(all_xy[:, 0])), float(np.ptp(all_xy[:, 1])), 2.0)
        pad = 0.08 * span
        ax.set_xlim(float(np.min(all_xy[:, 0])) - pad, float(np.max(all_xy[:, 0])) + pad)
        ax.set_ylim(float(np.min(all_xy[:, 1])) - pad, float(np.max(all_xy[:, 1])) + pad)
    else:
        if dom == "prism":
            tri = [[0.0, 0.0], [1.0, 0.0], [0.5, SQ3 / 2.0]]
            verts = np.array([t + [z] for z in (-1.0, 1.0) for t in tri], dtype=float)
            edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4), (2, 5)]
        elif dom == "pyramid":
            verts = np.array([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0], [0,0,1]], dtype=float)
            edges = [(i, (i+1)%4) for i in range(4)] + [(i, 4) for i in range(4)]
        elif dom == "tetra":
            verts = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.5, SQ3 / 2.0, 0.0],
                    [0.5, SQ3 / 6.0, SQ23],
                ],
                dtype=float,
            )
            edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        elif dom in ("ball", "shell", "cylinder", "cone"):
            # outline of the view: three great circles of the ball, or the two rims and four lines of the cylinder
            angles = np.linspace(0.0, 2.0 * math.pi, 65)
            c, sn, o = np.cos(angles), np.sin(angles), np.zeros(65)
            if dom in ("ball", "shell"):
                lines = [np.column_stack(t) for t in ((c, sn, o), (o, c, sn), (sn, o, c))]
            else:
                lines = [np.column_stack((c, sn, o + z)) for z in (-1.0, 1.0)]
                lines += [np.array([[x, y, -1.0], [x, y, 1.0]]) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]
            verts = np.vstack(lines)
            start = np.cumsum([0] + [len(line) for line in lines])
            edges = [(i, i + 1) for a, b in zip(start[:-1], start[1:]) for i in range(a, b - 1)]
        else:
            verts = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)], dtype=float)
            edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(verts[i] - verts[j])) == 2.0]
        center3 = np.mean(verts, axis=0)
        pv, dv = project_3d(verts, center3)
        q, dq = project_3d(transformed, center3)
        median_d = float(np.median(dv))
        for i, j in edges:
            edge_d = 0.5 * (dv[i] + dv[j])
            ecolor = theme["dom"] if edge_d >= median_d else theme["dom_back"]
            lw = 1.2 if edge_d >= median_d else 0.9
            ax.plot(pv[[i, j], 0], pv[[i, j], 1], color=ecolor, linewidth=lw, zorder=1)
        order = np.argsort(dq)
        q = q[order]
        sizes = sizes[order]
        inside = inside[order]
        negative = negative[order]
        centroid = np.array([0.0, 0.0])
        all_xy = np.vstack((pv, q)) if len(q) else pv
        span = max(float(np.ptp(all_xy[:, 0])), float(np.ptp(all_xy[:, 1])), 1.0)
        pad = 0.09 * span
        ax.set_xlim(float(np.min(all_xy[:, 0])) - pad, float(np.max(all_xy[:, 0])) + pad)
        ax.set_ylim(float(np.min(all_xy[:, 1])) - pad, float(np.max(all_xy[:, 1])) + pad)

    colors = []
    for is_in, is_neg in zip(inside, negative):
        if is_neg:
            colors.append(theme["neg"])
        elif not is_in:
            colors.append(theme["po"])
        else:
            colors.append(theme["atlas"])

    for (x, y), is_in in zip(q, inside):
        if not is_in and dom != "interval":
            ax.plot([x, centroid[0]], [y, centroid[1]], color=theme["po"], linewidth=0.9, linestyle=(0, (3, 3)), alpha=0.75, zorder=2)

    edge_lw = 0.45 if len(weights) <= 300 else 0.0
    edge_col = theme["bg"] if edge_lw > 0.0 else "none"
    ax.scatter(q[:, 0], q[:, 1], s=sizes, c=colors, alpha=0.88, edgecolors=edge_col, linewidths=edge_lw, zorder=3)

    out_mask = ~inside
    if np.any(out_mask):
        ax.scatter(
            q[out_mask, 0],
            q[out_mask, 1],
            s=np.maximum(sizes[out_mask] * 2.1, 70.0),
            facecolors="none",
            edgecolors=theme["po"],
            linewidths=1.3,
            zorder=4,
        )

    if dom != "interval":
        ax.set_aspect("equal")
    ax.axis("off")


def render_rule(rule, out_dir, rule_filename=None):
    """Render light and dark PNGs for one rule and return its manifest entry."""
    rule_id = str(rule["id"])
    display_name = rule_filename if rule_filename else rule_id + ".json"
    stem = SAFE_ID_RE.sub("_", display_name)
    dom = rule["domain"]
    deg = int(rule["degree"])
    pts = int(rule["points"])
    qual = str(rule["quality"])
    figsize = (5.4, 2.2) if DIM[dom] == 1 else (4.6, 4.7)

    files = {}
    for theme_name, theme in THEMES.items():
        if DIM[dom] == 4:
            fig = plt.figure(figsize=(6.4, 3.4), facecolor=theme["bg"])
            draw_rule_4d(fig, rule, theme)
        else:
            fig, ax = plt.subplots(figsize=figsize, facecolor=theme["bg"])
            draw_rule(ax, rule, theme)
        fig.suptitle(display_name, color=theme["ink"], fontsize=11.0, fontweight="bold", y=0.965)
        if DIM[dom] == 1:
            fig.subplots_adjust(left=0.04, right=0.96, top=0.78, bottom=0.08)
        elif DIM[dom] == 4:
            fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.03)
        else:
            fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.03)
        filename = "%s_%s.png" % (stem, theme_name)
        fig.savefig(out_dir / filename, dpi=DPI, facecolor=theme["bg"])
        plt.close(fig)
        files[theme_name] = filename

    return {
        "id": rule_id,
        "domain": dom,
        "degree": deg,
        "points": pts,
        "quality": qual,
        "light": files["light"],
        "dark": files["dark"],
    }


def is_rule_path(rel_path):
    """Return True for paths of the form rules/<family>/<domain>/<id>.json."""
    from rule_paths import path_identity
    p = PurePosixPath(rel_path)
    try:
        _, domain, _ = path_identity(p)
    except ValueError:
        return False
    if domain not in DOMAIN_ORDER:
        return False
    if p.suffix != ".json" or p.name == "family.json":
        return False
    return True


def changed_rule_files(base_ref, repo_root):
    """Return added or modified rule JSON paths relative to repo_root against base_ref."""
    out = subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=AMR", base_ref + "...HEAD", "--", "rules"],
        cwd=repo_root,
        text=True,
    )
    paths = []
    for line in out.splitlines():
        rel = line.strip()
        if not rel or not is_rule_path(rel):
            continue
        full = repo_root / rel
        if full.is_file():
            paths.append(full)
    return paths


def load_rule(path):
    """Load and validate minimal fields of a rule JSON file."""
    data = unpack_rule(json.loads(path.read_text(encoding="utf8")))
    if data.get("domain") not in DOMAIN_ORDER:
        raise ValueError("Unsupported domain in %s: %r" % (path, data.get("domain")))
    if "nodes" not in data or "weights" not in data or "id" not in data:
        raise ValueError("Missing required rule fields in %s" % path)
    return data


def render_rules(paths, out_dir, max_rules=40, repo_root=None):
    """Render all given rule files to out_dir and write manifest.json."""
    loaded = []
    for path in paths:
        rule = load_rule(path)
        rel = str(path.relative_to(repo_root).as_posix()) if repo_root and path.is_relative_to(repo_root) else path.name
        loaded.append((rule, rel))
    loaded.sort(key=lambda item: (DOMAIN_ORDER[item[0]["domain"]], int(item[0]["degree"]), int(item[0]["points"]), str(item[0]["id"])))

    total = len(loaded)
    if total == 0:
        manifest_path = out_dir / "manifest.json"
        if manifest_path.exists():
            manifest_path.unlink()
        return {"total": 0, "omitted": 0, "rules": []}

    out_dir.mkdir(parents=True, exist_ok=True)
    selected = loaded[:max_rules] if max_rules > 0 else loaded
    omitted = total - len(selected)
    entries = []
    for rule, rel in selected:
        entry = render_rule(rule, out_dir, rule_filename=PurePosixPath(rel).name)
        entry["path"] = rel
        entries.append(entry)

    manifest = {
        "total": total,
        "omitted": omitted,
        "rules": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    return manifest


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", help="Git base ref to diff against (e.g. origin/main).")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for PNGs and manifest.json.")
    parser.add_argument("--max-rules", type=int, default=40, help="Maximum number of rules to render (0 for unlimited).")
    parser.add_argument("files", nargs="*", type=Path, help="Explicit rule JSON files to render.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    if args.files:
        paths = [p.resolve() for p in args.files]
    elif args.base:
        paths = changed_rule_files(args.base, repo_root)
    else:
        parser.error("Provide either --base or explicit rule JSON files.")

    manifest = render_rules(paths, args.out, max_rules=args.max_rules, repo_root=repo_root)
    if manifest["total"] == 0:
        print("No new or changed rules to render.")
    else:
        print("Rendered %d of %d rule(s) to %s" % (len(manifest["rules"]), manifest["total"], args.out))


if __name__ == "__main__":
    main()
