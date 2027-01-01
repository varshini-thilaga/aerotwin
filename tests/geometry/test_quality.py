import pytest

from geometry.mesh_gen import generate_mesh
from geometry.mesh_quality import MIN_ANGLE_DEG, checks, quality, to_markdown


@pytest.fixture(scope="module")
def q():
    return quality(generate_mesh())


def test_counts_match_the_published_mesh(q):
    assert q["n_nodes"] == 509
    assert q["n_triangles"] == 765


def test_angles_are_sane(q):
    assert q["min_angle_deg"] >= MIN_ANGLE_DEG
    assert q["max_angle_deg"] < 130


def test_areas_and_edges_are_positive(q):
    assert q["area_min_mm2"] > 0
    assert 0 < q["edge_min_mm"] < q["edge_max_mm"]


def test_all_acceptance_checks_pass(q):
    failed = [name for name, ok, _ in checks(q) if not ok]
    assert failed == []


def test_total_area_equals_sum_of_triangles(q):
    assert q["total_area_mm2"] == pytest.approx(q["area_mean_mm2"] * q["n_triangles"], rel=1e-9)


def test_a_bad_mesh_fails_the_angle_check(q):
    bad = dict(q, min_angle_deg=5.0)
    assert not dict((n, ok) for n, ok, _ in checks(bad))["Minimum angle"]


def test_markdown_report_contains_the_numbers(q):
    text = to_markdown(q, "blade_v1.npz")
    assert "# Mesh quality report: blade_v1.npz" in text
    assert str(q["n_nodes"]) in text
    assert "pass" in text and "FAIL" not in text
