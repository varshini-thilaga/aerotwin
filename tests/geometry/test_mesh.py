import numpy as np
import pytest

from geometry.blade_profile import BladeParams, hole_centers, validate
from geometry.mesh_gen import generate_mesh, load_mesh, write_mesh


@pytest.fixture(scope="module")
def mesh():
    return generate_mesh()


def test_shapes_and_dtypes(mesh):
    assert mesh["nodes"].dtype == np.float32 and mesh["nodes"].shape[1] == 2
    assert mesh["triangles"].dtype == np.int32 and mesh["triangles"].shape[1] == 3
    assert mesh["boundary_edges"].shape[0] == mesh["boundary_tags"].shape[0]


def test_indices_valid(mesh):
    nn = len(mesh["nodes"])
    assert mesh["triangles"].min() >= 0 and mesh["triangles"].max() < nn
    assert mesh["boundary_edges"].min() >= 0 and mesh["boundary_edges"].max() < nn


def test_triangles_counter_clockwise(mesh):
    a, b, c = (mesh["nodes"][mesh["triangles"][:, k]].astype(float) for k in range(3))
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    assert np.all(area2 > 0)


def test_all_tags_present(mesh):
    names = list(mesh["tag_names"])
    used = {names[t] for t in mesh["boundary_tags"]}
    expected = {"pressure_side", "suction_side", "leading_edge", "trailing_edge",
                "hole_0", "hole_1", "hole_2", "hole_3"}
    assert expected <= used
    assert "interior" not in used


def test_hole_nodes_lie_on_circle(mesh):
    names = list(mesh["tag_names"])
    for i, (c, r) in enumerate(zip(mesh["hole_centers"], mesh["hole_radii"])):
        sel = mesh["boundary_edges"][mesh["boundary_tags"] == names.index(f"hole_{i}")]
        pts = mesh["nodes"][np.unique(sel)]
        d = np.linalg.norm(pts - c, axis=1)
        assert np.allclose(d, r, rtol=1e-3)


def test_area_is_blade_minus_holes(mesh):
    a, b, c = (mesh["nodes"][mesh["triangles"][:, k]].astype(float) for k in range(3))
    area = 0.5 * np.sum((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    assert 0 < area < 0.05 * 0.01     # smaller than chord x 10 mm bounding box


def test_no_nodes_inside_holes(mesh):
    for c, r in zip(mesh["hole_centers"], mesh["hole_radii"]):
        d = np.linalg.norm(mesh["nodes"] - c, axis=1)
        assert np.all(d >= r * 0.999)


def test_save_load_roundtrip(tmp_path, mesh):
    path = write_mesh(tmp_path / "m.npz", mesh)
    back = load_mesh(path)
    assert np.array_equal(back["nodes"], mesh["nodes"])
    assert np.array_equal(back["triangles"], mesh["triangles"])
    assert str(back["schema_version"]) == "1.0"


def test_deterministic(mesh):
    again = generate_mesh()
    assert np.array_equal(again["nodes"], mesh["nodes"])


def test_validate_rejects_oversized_hole():
    p = BladeParams(hole_radius=[0.006, 0.0024, 0.0017, 0.0010])
    with pytest.raises(ValueError):
        validate(p)


def test_validate_rejects_overlapping_holes():
    p = BladeParams(hole_x_over_c=[0.18, 0.20, 0.58, 0.76])
    with pytest.raises(ValueError):
        validate(p)


def test_hole_centers_inside_chord():
    c = hole_centers(BladeParams())
    assert np.all(c[:, 0] > 0) and np.all(c[:, 0] < 0.05)
