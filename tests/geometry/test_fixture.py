import numpy as np

from geometry.export_fixture import synthetic_field
from geometry.mesh_gen import generate_mesh


def test_fixture_shapes_match_mesh():
    m = generate_mesh()
    f = synthetic_field(m, nt=5)
    nn = len(m["nodes"])
    assert f["T"].shape == (5, nn)
    assert f["std"].shape == (5, nn)
    assert f["reference"].shape == (5, nn)


def test_reference_differs_from_prediction_but_stays_close():
    m = generate_mesh()
    f = synthetic_field(m, nt=5)
    err = np.abs(f["T"] - f["reference"])
    assert err.max() > 1.0          # there is something to compare
    assert err.max() < 40.0         # but it is a realistic-sized error


def test_reference_matches_at_time_zero():
    m = generate_mesh()
    f = synthetic_field(m, nt=5)
    assert np.allclose(f["T"][0], f["reference"][0])


def test_measurements_have_one_series_per_sensor():
    from geometry.export_fixture import default_sensors, synthetic_measurements
    m = generate_mesh()
    f = synthetic_field(m, nt=40)
    meas = synthetic_measurements(m, f)
    assert set(meas) == {s["id"] for s in default_sensors(m)}
    assert all(len(v) == 40 for v in meas.values())


def test_only_the_fault_sensor_deviates_strongly():
    from geometry.export_fixture import default_sensors, synthetic_measurements
    m = generate_mesh()
    f = synthetic_field(m, nt=40)
    meas = synthetic_measurements(m, f)
    xy = m["nodes"].astype(float)
    for s in default_sensors(m):
        node = int(np.argmin((xy[:, 0] - s["x"]) ** 2 + (xy[:, 1] - s["y"]) ** 2))
        dev = np.abs(np.asarray(meas[s["id"]]) - f["T"][:, node])
        if s["id"] == "S3":
            assert dev[-1] > 40
            assert dev[0] < 10
        else:
            assert dev.max() < 12


def test_condition_vector_keys_match_the_contract():
    import json
    import pathlib
    from geometry.export_fixture import main  # noqa: F401  (ensures module imports)
    path = pathlib.Path("frontend/public/fixtures/blade_fixture.json")
    if path.exists():
        cond = json.loads(path.read_text())["condition"]
        assert set(cond) == {"t_gas_peak_K", "h_scale", "ramp_s"}
