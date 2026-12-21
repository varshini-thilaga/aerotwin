"""Export mesh + a synthetic temperature field as JSON for the frontend.

The field is FAKE (analytic, for UI development only): hot near the leading
edge, cooled around each hole. Replace with real API data from Day 8 onward.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geometry.mesh_gen import load_mesh


def synthetic_field(mesh: dict, nt: int = 40, t_end: float = 20.0) -> dict:
    xy = mesh["nodes"].astype(float)
    chord = xy[:, 0].max()
    hot = 1400 * np.exp(-xy[:, 0] / (0.35 * chord))                    # leading-edge heating shape
    cool = np.zeros(len(xy))
    for c, r in zip(mesh["hole_centers"], mesh["hole_radii"]):
        d = np.linalg.norm(xy - c, axis=1)
        cool += 350 * np.exp(-np.maximum(d - r, 0) / 0.004)
    shape = np.clip(0.45 + 0.55 * hot / 1400 - cool / 700, 0, 1)
    times = np.linspace(0, t_end, nt)
    ramp = 1 - np.exp(-times / 6.0)
    T = 300 + 900 * ramp[:, None] * shape[None, :]                      # [nt, nn] Kelvin
    std = 3 + 25 * (1 - shape)[None, :] * ramp[:, None]                 # fake uncertainty
    # FAKE reference ("ground truth") field so the compare view can be built before real solver data exists.
    bump = 15 * np.exp(-((xy[:, 0] - 0.035) / 0.008) ** 2)
    ref = T - ramp[:, None] * (bump[None, :] + 5 * (xy[:, 1] > 0)[None, :])
    return {"times": times.tolist(), "T": T.astype(np.float32), "std": std.astype(np.float32),
            "reference": ref.astype(np.float32)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="data/mesh/blade_v1.npz")
    ap.add_argument("--out", default="frontend/public/fixtures/blade_v1_fixture.json")
    a = ap.parse_args()
    m = load_mesh(a.mesh)
    f = synthetic_field(m)
    names = [str(n) for n in m["tag_names"]]
    payload = {
        "schema_version": "1.0",
        "mesh_id": "blade_v1",
        "nodes": np.round(m["nodes"], 7).tolist(),
        "triangles": m["triangles"].tolist(),
        "boundary_edges": m["boundary_edges"].tolist(),
        "boundary_tags": [names[t] for t in m["boundary_tags"]],
        "times": f["times"],
        "temperature": np.round(f["T"], 2).tolist(),
        "std": np.round(f["std"], 2).tolist(),
        "reference": np.round(f["reference"], 2).tolist(),
        "synthetic": True,
    }
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
