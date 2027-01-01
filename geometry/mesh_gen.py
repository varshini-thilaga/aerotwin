"""Generate mesh.npz (the shared mesh contract) for the blade section.

mesh.npz contents (SI units, node order fixed once written):
    nodes          float32 [nn, 2]   x, y in metres
    triangles      int32   [nt, 3]   node indices, counter-clockwise
    boundary_edges int32   [ne, 2]   node indices of each boundary edge
    boundary_tags  int32   [ne]      index into tag_names
    tag_names      str     [ntag]    tag_names[0] == "interior"; then
                                     pressure_side, suction_side, leading_edge,
                                     trailing_edge, hole_0 .. hole_{N-1}
    hole_centers   float32 [N, 2]    hole centres (m)
    hole_radii     float32 [N]       hole radii (m)
    schema_version str
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import triangle as tr

from geometry.blade_profile import BladeParams, hole_centers, outline_with_tags, turbine_params, validate

SCHEMA_VERSION = "1.0"
BASE_TAGS = ["interior", "pressure_side", "suction_side", "leading_edge", "trailing_edge"]


def generate_mesh(p: BladeParams | None = None, max_area: float = 1.0e-6,
                  min_angle: float = 28.0) -> dict:
    """Triangulate the blade section. max_area is in m^2 (1e-6 ~ 1.5 mm edges)."""
    p = p or BladeParams()
    validate(p)
    tag_names = BASE_TAGS + [f"hole_{i}" for i in range(len(p.hole_radius))]
    tag_id = {name: i for i, name in enumerate(tag_names)}

    outer, outer_tags = outline_with_tags(p)
    verts = [outer]
    seg_list = [np.column_stack([np.arange(len(outer)), (np.arange(len(outer)) + 1) % len(outer)])]
    markers = [np.array([tag_id[t] for t in outer_tags])]
    offset = len(outer)

    centers = hole_centers(p)
    for i, (c, r) in enumerate(zip(centers, p.hole_radius)):
        ang = np.linspace(0, 2 * np.pi, p.n_hole, endpoint=False)
        circle = c + r * np.column_stack([np.cos(ang), np.sin(ang)])
        idx = np.arange(p.n_hole)
        verts.append(circle)
        seg_list.append(offset + np.column_stack([idx, (idx + 1) % p.n_hole]))
        markers.append(np.full(p.n_hole, tag_id[f"hole_{i}"]))
        offset += p.n_hole

    pslg = {
        "vertices": np.vstack(verts),
        "segments": np.vstack(seg_list).astype(np.int32),
        "segment_markers": np.concatenate(markers).reshape(-1, 1).astype(np.int32),
        "holes": centers,
    }
    out = tr.triangulate(pslg, f"pq{min_angle}a{max_area:.3e}")

    nodes = out["vertices"].astype(np.float32)
    tris = out["triangles"].astype(np.int32)
    edges = out["segments"].astype(np.int32)
    etags = out["segment_markers"].reshape(-1).astype(np.int32)

    # enforce counter-clockwise orientation
    a, b, c = (nodes[tris[:, k]].astype(np.float64) for k in range(3))
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    flip = area2 < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]

    return {
        "nodes": nodes, "triangles": tris,
        "boundary_edges": edges, "boundary_tags": etags,
        "tag_names": np.array(tag_names),
        "hole_centers": centers.astype(np.float32),
        "hole_radii": np.asarray(p.hole_radius, dtype=np.float32),
        "schema_version": np.array(SCHEMA_VERSION),
    }


def write_mesh(path: str | Path, mesh: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **mesh)
    return path


def load_mesh(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


PRESETS = {
    # name: (parameters, default max triangle area in m^2, default output file)
    "naca": (BladeParams, 1.0e-6, "data/mesh/blade_v1.npz"),
    "turbine": (turbine_params, 7.0e-7, "data/mesh/blade_v2.npz"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the AeroTwin blade mesh")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="naca",
                    help="naca = thin v1 section, turbine = thick cambered v2 section")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-area", type=float, default=None, help="max triangle area, m^2")
    args = ap.parse_args()
    make_params, default_area, default_out = PRESETS[args.preset]
    out = args.out or default_out
    mesh = generate_mesh(make_params(), max_area=args.max_area or default_area)
    write_mesh(out, mesh)
    print(f"wrote {out}: {len(mesh['nodes'])} nodes, {len(mesh['triangles'])} triangles, "
          f"{len(mesh['boundary_edges'])} boundary edges")


if __name__ == "__main__":
    main()
