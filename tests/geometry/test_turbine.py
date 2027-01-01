import numpy as np
import pytest

from geometry.blade_profile import BladeParams, surfaces, turbine_params, validate
from geometry.export_fixture import default_sensors
from geometry.mesh_gen import generate_mesh
from geometry.mesh_quality import checks, quality


@pytest.fixture(scope="module")
def mesh():
    return generate_mesh(turbine_params(), max_area=7e-7)


def test_turbine_params_are_valid():
    validate(turbine_params())


def test_turbine_blade_is_much_thicker_than_v1():
    def max_thickness(p):
        up, lo = surfaces(p)
        return float(np.max(up[:, 1] - lo[:, 1]))
    assert max_thickness(turbine_params()) > 1.5 * max_thickness(BladeParams())


def test_trailing_edge_is_about_one_millimetre():
    p = turbine_params()
    up, lo = surfaces(p)
    te = np.linalg.norm(up[-1] - lo[-1])
    assert 0.8e-3 < te < 1.6e-3


def test_five_cooling_holes_with_walls():
    p = turbine_params()
    assert len(p.hole_radius) == 5
    assert all(r > 0.0015 for r in p.hole_radius)


def test_v1_parameters_unchanged_by_the_new_option():
    assert BladeParams().te_thickness == 0.0


def test_turbine_mesh_passes_the_quality_checks(mesh):
    failed = [n for n, ok, _ in checks(quality(mesh)) if not ok]
    assert failed == []


def test_turbine_mesh_has_all_tags(mesh):
    names = [str(n) for n in mesh["tag_names"]]
    used = {names[t] for t in mesh["boundary_tags"]}
    assert {"pressure_side", "suction_side", "leading_edge", "trailing_edge"} <= used
    assert {f"hole_{i}" for i in range(5)} <= used


def test_sensors_sit_on_the_right_surfaces(mesh):
    sensors = {s["id"]: s for s in default_sensors(mesh)}
    xy = mesh["nodes"]
    assert sensors["S1"]["x"] == pytest.approx(float(xy[:, 0].min()), abs=1e-6)
    assert sensors["S4"]["x"] == pytest.approx(float(xy[:, 0].max()), abs=1e-3)
    assert sensors["S2"]["y"] > sensors["S3"]["y"]       # suction side is above the pressure side
