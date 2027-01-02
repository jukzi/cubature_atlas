"""Render the fixed rule examples in the README (light and dark PNGs).

Needs numpy and matplotlib. Usage: python tools/make_readme_figures.py
"""
import os
import glob
from rule_paths import rule_files
import json
from rule_io import unpack_rule
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets")
EXAMPLES = [
    ("triangle", "Triangle", "CA-T2-20-78-PI-MPC"),
    ("square", "Square", "CA-C2-20-77-PI-MPC"),
    ("tetra", "Tetrahedron", "CA-T3-12-116-PI-MPC"),
    ("cube", "Cube", "CA-C3-12-114-PI-MPC"),
]
THEMES = {
    "light": {"bg": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "dom": "#bdbcb6",
              "atlas": "#2a78d6", "po": "#1baf7a"},
    "dark": {"bg": "#0d1117", "ink": "#f0efec", "ink2": "#c3c2b7", "dom": "#5b5f66",
             "atlas": "#3987e5", "po": "#199e70"},
}


def example_rule(domain, rule_id):
    path, = [p for p in rule_files(os.path.join(ROOT, "rules")) if p.parent.name == domain and p.name == rule_id + ".json"]
    with open(path, encoding="utf-8") as handle:
        return unpack_rule(json.load(handle))


def proj3(P):
    """Simple oblique projection of 3D points."""
    a = np.radians(28)
    x = P[:, 0] + 0.45 * P[:, 1] * np.cos(a)
    y = P[:, 2] + 0.45 * P[:, 1] * np.sin(a)
    return np.c_[x, y]


def draw_rule(ax, r, t, color, outside_color=None):
    """Nodes of a rule, marker area proportional to the weight; the domain outline in gray."""
    dom = r["domain"]
    P = np.array(r["nodes"], dtype=float)
    W = np.array(r["weights"], dtype=float)
    vol = {"triangle": 0.5, "square": 4.0, "tetra": 1 / 6, "cube": 8.0}[dom]
    # Average marker area about 2000 / N^0.8 points^2, at least 6.
    s = np.maximum(2000.0 * (W / vol) * len(W) / len(W) ** 0.8, 6.0)
    if dom == "triangle":
        ax.add_patch(Polygon([[0, 0], [1, 0], [0, 1]], closed=True, fill=False, edgecolor=t["dom"], linewidth=1.2))
        Q = P
    elif dom == "square":
        ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, edgecolor=t["dom"], linewidth=1.2))
        Q = P
    else:
        if dom == "tetra":
            V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
            E = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        else:
            V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
            E = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(V[i] - V[j])) == 2]
        PV = proj3(V)
        for i, j in E:
            ax.plot(PV[[i, j], 0], PV[[i, j], 1], color=t["dom"], linewidth=1.0, zorder=1)
        order = np.argsort(-P[:, 1])
        P = P[order]
        W = W[order]
        s = s[order]
        Q = proj3(P)
    cols = [color] * len(W)
    if outside_color is not None:
        lo = -1 - 1e-12
        hi = 1 + 1e-12
        cols = [outside_color if (np.any(p < lo) or np.any(p > hi)) else color for p in P]
    ax.scatter(Q[:, 0], Q[:, 1], s=s, c=cols, alpha=0.85, edgecolors=t["bg"], linewidths=0.6, zorder=2)
    if outside_color is not None:
        for (x, y), c in zip(Q, cols):
            if c == outside_color:
                ax.scatter([x], [y], s=260, facecolors="none", edgecolors=outside_color, linewidths=1.6, zorder=3)
                ax.annotate("node outside", (x, y), xytext=(x - 0.95, y + 0.12), color=t["ink"], fontsize=9,
                            arrowprops=dict(arrowstyle="-", color=t["ink2"], linewidth=0.8, shrinkB=9))
    ax.set_aspect("equal")
    ax.axis("off")


def gallery(t, name):
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), facecolor=t["bg"])
    for ax, (domain, label, rule_id) in zip(axs, EXAMPLES):
        r = example_rule(domain, rule_id)
        draw_rule(ax, r, t, t["atlas"])
        ax.set_title("%s, p = %d\nN = %d nodes" % (label, r["degree"], r["points"]), color=t["ink"], fontsize=11, pad=6)
    fig.text(0.5, 0.02, "Marker area proportional to the weight. Every rule integrates all polynomials up to its degree exactly.", ha="center", color=t["ink2"], fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.1, wspace=0.08)
    fig.savefig(os.path.join(OUT, "readme_gallery_%s.png" % name), dpi=150, facecolor=t["bg"])
    plt.close(fig)


def outside(t, name):
    r = example_rule("square", "CA-C2-08-15-PO-MPC")
    fig, ax = plt.subplots(figsize=(3.6, 3.6), facecolor=t["bg"])
    draw_rule(ax, r, t, t["atlas"], outside_color=t["po"])
    ax.set_xlim(-1.3, 1.45)
    ax.set_ylim(-1.3, 1.45)
    ax.set_title("Square, p = 8: N = 15 nodes,\none of them outside", color=t["ink"], fontsize=10)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.02)
    fig.savefig(os.path.join(OUT, "readme_outside_%s.png" % name), dpi=150, facecolor=t["bg"])
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, t in THEMES.items():
        gallery(t, name)
        outside(t, name)
    print("written to", OUT)


if __name__ == "__main__":
    main()
