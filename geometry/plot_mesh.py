"""Quick visual check of mesh.npz: triangles plus boundary edges coloured by tag."""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

from geometry.mesh_gen import load_mesh


def plot(mesh_path: str, out_png: str) -> None:
    m = load_mesh(mesh_path)
    xy = m["nodes"] * 1e3  # mm for readability
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.triplot(Triangulation(xy[:, 0], xy[:, 1], m["triangles"]), lw=0.3, color="0.6")
    cmap = plt.get_cmap("tab10")
    for tag in sorted(set(m["boundary_tags"].tolist())):
        sel = m["boundary_edges"][m["boundary_tags"] == tag]
        for k, (a, b) in enumerate(sel):
            ax.plot(xy[[a, b], 0], xy[[a, b], 1], color=cmap(tag % 10), lw=1.8,
                    label=str(m["tag_names"][tag]) if k == 0 else None)
    ax.set_aspect("equal"); ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout(); fig.savefig(out_png, dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="data/mesh/blade_v1.npz")
    ap.add_argument("--out", default="docs/mesh_v1.png")
    a = ap.parse_args()
    import os; os.makedirs(os.path.dirname(a.out), exist_ok=True)
    plot(a.mesh, a.out)
    print("saved", a.out)
