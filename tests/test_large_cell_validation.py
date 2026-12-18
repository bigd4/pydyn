"""Offline checks for large-cell NVE science reports and matched windows."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools._large_cell_reference import image_digest, verlet
from tools.diagnose_hotpp_reduction import _sums
from tools.validate_large_cell import (
    REFINEMENT, SHORT, _check_logs, _diff, _drift, _flash_route, _issues, _limits, _order, window,
)


def test_offline_flash_report_keeps_recaptures_and_separates_radial_modes():
    # A restarted segment may need fewer captures than a continuous run.
    # An inline run copied alongside the wrong control must not be pooled.
    plan = dict(model_sha256="model", reference_sha256="ase",
                hotpp_revision="flash-commit", radial_table="off")
    route = dict(plan, backend="flash", compensated=False, fused_layers=[0, 1])
    phases = {name: {"flash": route, "graph": {"captures": 1 if name == "prefix" else 2}}
              for name in (*SHORT, *REFINEMENT)}
    result = _flash_route(phases, plan)
    assert result["graphs"]["prefix"]["captures"] == 1
    assert result["graphs"]["control"]["captures"] == 2
    with pytest.raises(ValueError, match="collection plan"):
        _flash_route(phases, dict(plan, reference_sha256="another-export"))
    inline = dict(flash=dict(route, radial_table="inline"), graph={"captures": 2})
    with pytest.raises(ValueError, match="resume"):
        _flash_route(dict(phases, resume=inline), plan)


def test_crystal_edges_ignore_order_but_preserve_directed_images():
    # Two interactions with the same pair across different cell boundaries.
    edges = np.array([[0, 1, 0, 0, 0], [0, 1, -1, 0, 0],
                      [1, 0, 0, 0, 0], [1, 0, 1, 0, 0]])

    def digest(data):
        return image_digest(data[:, 0], data[:, 1], data[:, 2:])

    assert digest(edges) == digest(edges[::-1])
    assert digest(edges) != digest(edges[[0, 2]])
    assert digest(edges) != digest(np.vstack([edges, edges]))
    assert digest(edges) != digest(edges * [1, 1, -1, 1, 1])


def test_verlet_reference_uses_predicted_geometry_and_mass():
    # 1 eV/Å at x=1 Å for a harmonic force. Kicks use ps and amu Å/ps.
    r = np.array([[1., 0., 0.], [-1., 0., 0.]])
    p = np.zeros_like(r)
    m = np.array([12., 28.])
    dt = 0.0005
    kick = dt / (2 * 1.0364269e-4)
    result = verlet(r, p, m, dt, -r, lambda x: -x)
    expected = r * (1 - dt * kick / m[:, None])
    np.testing.assert_allclose(result["half"], -kick * r)
    np.testing.assert_allclose(result["r"], expected)
    np.testing.assert_allclose(result["p"], -kick * (r + expected))


def test_split_log_uses_absolute_schedule_and_first_resumed_step(tmp_path):
    args = SimpleNamespace(steps=20, save_at=8, observe_every=5)
    assert window(args) == [1, 9, 10, 20]
    header = "Step\tenergy_eV\n"
    prefix = "5\t-200.0\n"
    suffix = "10\t-200.0\n15\t-200.0\n20\t-200.0\n"
    for name in ("control", "repeat"):
        (tmp_path / f"{name}.tsv").write_text(header + prefix + suffix)
    (tmp_path / "split.tsv").write_text(header + prefix)
    (tmp_path / "split.part001.tsv").write_text(header + suffix)
    assert _check_logs(tmp_path, args) == [5, 10, 15, 20]
    args.save_at = 16
    with pytest.raises(ValueError, match="later observation"):
        window(args)


def test_metrics_scale_extensive_quantities_and_mass():
    state = dict(r=np.zeros((2, 3)), m=np.array([12., 28.]))
    expected = dict(energy=-10., virial=np.eye(3), p=np.zeros((2, 3)))
    actual = dict(state, energy=-10.002, virial=1.006 * np.eye(3),
                  p=np.array([[.024, 0., 0.], [0., .028, 0.]]))
    assert _diff(actual, expected) == pytest.approx({
        "energy": .001, "virial": .003, "p": .028, "p_velocity": .002,
    })


def test_timestep_order_and_negative_energy_slope_are_checked():
    # Second-order global error decreases by four when dt is halved.
    convergence = _order(np.array([16.]), np.array([4.]), np.array([1.]))
    assert convergence["observed_order"] == pytest.approx(2.)
    zero = np.zeros(3)
    floor = _order(zero, zero, zero)
    assert floor["observed_order"] is None
    drift = _drift([[0., -4.], [.01, -4.0001], [.02, -4.0002]])
    assert drift == pytest.approx({"slope_eV_atom_ps": -.01, "max_deviation_eV_atom": .0002})
    report = {
        "errors": {"oracle": {1: {"p": .002, "p_velocity": .0002}},
                   "restart": {9: {"p": .02, "p_velocity": .002}}},
        "drift": {"dt": drift}, "convergence": {"r": convergence, "p": floor},
    }
    limits = {"oracle": {"p": .001}, "same_route": {"p_velocity": .005},
              "drift": {key: .001 for key in drift}, "order": [1.5, 2.5]}
    assert _issues(report, limits) == [
        "oracle step 1 p", "dt slope_eV_atom_ps", "p convergence unresolved",
    ]


def test_incomplete_user_limits_rejected_before_collection(tmp_path):
    path = tmp_path / "bounds.json"
    path.write_text(json.dumps({"same_route": {"energy": 1e-5}, "order": [1.5, 2.5]}))
    with pytest.raises(ValueError, match="same_route"):
        _limits(path)


def test_reduction_diagnostic_separates_model_total_from_site_precision():
    # Near-equivalent carbon sites have a large common energy offset.
    site = np.full(1728, -158.27254, dtype=np.float32)
    total = np.cumsum(site)[-1:]
    result = _sums(total, site, len(site), np.float32)
    assert result["total_eV"] == float(total[0])
    assert result["sequential_sum_eV"] == result["total_eV"]
    assert result["double_sum_eV"] == float(site[0]) * len(site)
    assert result["reduction_eV_atom"] > 1e-3


def test_reduction_diagnostic_requires_scalar_energy_per_site():
    # A model exporting several energy channels needs explicit selection.
    with pytest.raises(ValueError, match="one site energy per atom"):
        _sums(np.array([-12.]), np.array([[-2., -4.], [-2., -4.]]), 2, np.float64)
