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


FAULT_SENSOR, FAULT_START_S, FAULT_OFFSET_K = "S3", 12.0, 70.0


def default_sensors(mesh: dict) -> list[dict]:
    """PLACEHOLDER sensor layout taken from the mesh itself, so it fits any blade shape.
    Surface sensors: leading edge, suction side and pressure side at 40% chord, trailing edge."""
    xy = mesh["nodes"].astype(float)
    names = [str(n) for n in mesh["tag_names"]]
    chord = xy[:, 0].max() - xy[:, 0].min()

    def on_tag(tag: str) -> np.ndarray:
        sel = mesh["boundary_edges"][mesh["boundary_tags"] == names.index(tag)]
        return np.unique(sel)

    def pick(tag: str, x_target: float | None) -> int:
        nodes = on_tag(tag)
        if x_target is None:
            return int(nodes[np.argmin(xy[nodes, 0])])
        return int(nodes[np.argmin(np.abs(xy[nodes, 0] - x_target))])

    x0 = xy[:, 0].min()
    picks = [
        ("S1", "Leading edge", pick("leading_edge", None)),
        ("S2", "Suction side, 40% chord", pick("suction_side", x0 + 0.40 * chord)),
        ("S3", "Pressure side, 40% chord", pick("pressure_side", x0 + 0.40 * chord)),
        ("S4", "Trailing edge", int(on_tag("trailing_edge")[np.argmax(xy[on_tag("trailing_edge"), 0])])),
    ]
    return [{"id": i, "label": lab, "x": float(xy[n, 0]), "y": float(xy[n, 1])} for i, lab, n in picks]


def synthetic_measurements(mesh: dict, field: dict, seed: int = 7) -> dict:
    """FAKE sensor readings: reference field at each sensor's nearest node, plus noise,
    with one injected fault (a stuck +70 K offset on S3 after 12 s) so the anomaly panel has something to find."""
    rng = np.random.default_rng(seed)
    xy = mesh["nodes"].astype(float)
    times = np.asarray(field["times"])
    out: dict[str, list[float]] = {}
    for s in default_sensors(mesh):
        node = int(np.argmin((xy[:, 0] - s["x"]) ** 2 + (xy[:, 1] - s["y"]) ** 2))
        series = field["reference"][:, node].astype(float) + rng.normal(0, 1.5, len(times))
        if s["id"] == FAULT_SENSOR:
            series = series + np.where(times >= FAULT_START_S, FAULT_OFFSET_K, 0.0)
        out[s["id"]] = np.round(series, 2).tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="data/mesh/blade_v2.npz")
    ap.add_argument("--out", default="frontend/public/fixtures/blade_fixture.json")
    a = ap.parse_args()
    m = load_mesh(a.mesh)
    f = synthetic_field(m)
    names = [str(n) for n in m["tag_names"]]
    payload = {
        "schema_version": "1.0",
        "mesh_id": Path(a.mesh).stem,
        "nodes": np.round(m["nodes"], 7).tolist(),
        "triangles": m["triangles"].tolist(),
        "boundary_edges": m["boundary_edges"].tolist(),
        "boundary_tags": [names[t] for t in m["boundary_tags"]],
        "times": f["times"],
        "temperature": np.round(f["T"], 2).tolist(),
        "std": np.round(f["std"], 2).tolist(),
        "reference": np.round(f["reference"], 2).tolist(),
        "condition": {"t_gas_peak_K": 1400, "h_scale": 1.0, "ramp_s": 20},   # nominal label; field itself is synthetic
        "sensors": default_sensors(m),
        "measurements": synthetic_measurements(m, f),
        "synthetic": True,
    }
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
