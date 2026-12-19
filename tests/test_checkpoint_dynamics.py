"""Restart the public MD algorithms in independent processes."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


CASES = (
    "optimized", "berendsen", "nhc", "npt_ramp", "npt_pressure_edit", "nph", "llg", "spin_nvt",
    "spin_npt", "tspin_nve", "tspin_nvt", "pimd_nve", "pimd_nvt_seeded",
    "pimd_nvt_default", "pimd_nvt_explicit_rng", "pimd_nvt_numpy_rng", "pimd_npt",
    "pimd_nvt_temperature_edit", "pimd_npt_temperature_edit", "pimd_nph",
)


@pytest.mark.parametrize("kind", CASES)
def test_md_checkpoint_continues_in_fresh_process(tmp_path, kind):
    root = Path(__file__).resolve().parents[1]
    for leg in ("continuous", "prefix", "resume"):
        result = subprocess.run(
            [sys.executable, "-m", "tests.checkpoint_workers.dynamics", kind, leg, str(tmp_path)],
            cwd=root, capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, f"{kind}/{leg}\n{result.stdout}{result.stderr}"

    with (
        np.load(tmp_path / "continuous.npz", allow_pickle=False) as control,
        np.load(tmp_path / "prefix.npz", allow_pickle=False) as prefix,
        np.load(tmp_path / "resume.npz", allow_pickle=False) as resume,
    ):
        count = len(prefix["step"])
        assert set(control.files) == set(prefix.files)
        np.testing.assert_array_equal(control["step"], np.arange(1, 8))
        if kind.endswith("_temperature_edit"):
            assert resume["restored_ring_polymer.T_ref"] == 300.0
            assert resume["restored_target_temp"] == 350.0
        for field in control.files:
            expected = control[field]
            restored = resume[f"restored_{field}"]
            assert restored.dtype == expected.dtype, field
            assert restored.shape == expected.shape[1:], field
            assert restored.tobytes() == expected[count - 1].tobytes(), f"restored {field}"
            joined = np.concatenate((prefix[field], resume[field]))
            assert joined.dtype == expected.dtype, field
            assert joined.shape == expected.shape, field
            for step, (actual, reference) in enumerate(zip(joined, expected), 1):
                assert actual.tobytes() == reference.tobytes(), f"step {step}, {field}"


def test_npt_restore_preserves_thermostat_aliases_across_registration_order(tmp_path):
    """Two names for the same bath must stay shared after a staged restart."""
    from tests.checkpoint_workers.dynamics import make

    def configured(*names):
        warm = make("nhc")
        warm.run(1)
        bath = warm.state.nh_thermostat.copy()
        warm.finalize()
        sim = make("npt_pressure_edit")
        for name in names:
            sim.state.register_extension(bath, name=name)
        return sim, bath

    original, _ = configured("nh_thermostat", "particle_bath")
    original.run(2)
    path = original.save_checkpoint(tmp_path / "aliased.npz")
    restored, bath = configured("particle_bath", "nh_thermostat")
    restored.restore_checkpoint(path)
    assert restored.state.particle_bath is restored.state.nh_thermostat is bath
    original.step()
    restored.step()
    np.testing.assert_array_equal(bath.eta.get(), original.state.nh_thermostat.eta.get())
    np.testing.assert_array_equal(restored.state.local.p.get(), original.state.local.p.get())

    # An omitted registration in the restart script must fail before writes.
    missing, _ = configured("nh_thermostat")
    before = missing.state.local.r.get()
    with pytest.raises(ValueError, match="component layout"):
        missing.restore_checkpoint(path)
    assert missing.step_count == 0 and not missing.state.has_extension("mttk_barostat")
    np.testing.assert_array_equal(missing.state.local.r.get(), before)


def test_piston_inertia_survives_bath_changes_and_republication(tmp_path):
    """Cooling, reheating and pre-filled ring jobs can restart twice without new masses."""
    root = Path(__file__).resolve().parents[1]
    for leg in ("continuous", "save", "resume", "again"):
        result = subprocess.run(
            [sys.executable, "-m", "tests.checkpoint_workers.piston", leg, str(tmp_path)],
            cwd=root, capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, f"{leg}\n{result.stdout}{result.stderr}"


def test_resume_rejects_incompatible_bound_piston_before_writes(tmp_path):
    """A separately initialized piston may have the wrong applied pressure."""
    from pydyn.dynamics import Simulation
    from tests.checkpoint_workers.dynamics import make

    original = make("nph")
    original.run(1)
    original.context.target_temp = 0.0
    original.run(1)
    path = original.save_checkpoint(tmp_path / "hold.npz")
    original.finalize()

    warm = make("nph")
    warm.context.update_target_stress({"x": 0.5}, unit="GPa")
    warm.initialize()
    state = warm.state.copy()
    warm.finalize()
    config = make("nph")
    config.context.target_temp = 0.0
    driver = Simulation(state, config.context, config.dt, [], config.ensemble)
    before = state.local.r.get()
    piston = state.mttk_barostat
    with pytest.raises(ValueError, match="pressure differs"):
        driver.restore_checkpoint(path)
    assert driver.step_count == 0 and state.mttk_barostat is piston
    np.testing.assert_array_equal(before, state.local.r.get())


def test_pimd_ring_and_initializer_identity_checked_before_restore(tmp_path):
    """The startup sampler cannot mask a conflicting ring on the fresh driver."""
    from pydyn.dynamics import RingPolymerInitializer, Simulation
    from pydyn.state import RingPolymerExtension
    from tests.checkpoint_workers.dynamics import make

    def configured(reference, sampling):
        sim = make("pimd_npt")
        sim.context.target_temp = 375.0
        sim.state.register_extension(RingPolymerExtension(P=4, T_ref=reference))
        return Simulation(sim.state, sim.context, sim.dt,
                          [RingPolymerInitializer(target_temp=sampling)], sim.ensemble,
                          trajectory_seed=246)

    source = configured(300., 375.)
    source.run(2)
    path = source.save_checkpoint(tmp_path / "ring.npz")
    assert source.state.ring_polymer.T_ref == 375.
    for reference, sampling in ((300., 375.), (375., 300.)):
        fresh = configured(reference, sampling)
        before = fresh.state.local.r.get()
        ring = fresh.state.ring_polymer
        with pytest.raises(ValueError, match="T_ref"):
            fresh.restore_checkpoint(path)
        assert fresh.step_count == 0 and fresh.time == 0
        np.testing.assert_array_equal(fresh.state.local.r.get(), before)
        assert fresh.state.ring_polymer is ring and ring.T_ref == reference
        assert ring.bead_r is None and ring.bead_p is None
        assert not fresh.state.has_extension("mttk_barostat")

    source.step()
    for reference in (None, 375.):
        fresh = configured(reference, 375.)
        fresh.restore_checkpoint(path)
        assert fresh.state.ring_polymer.T_ref == 375.
        fresh.step()
        np.testing.assert_array_equal(fresh.state.ring_polymer.bead_r.get(),
                                      source.state.ring_polymer.bead_r.get())
        np.testing.assert_array_equal(fresh.state.local.p.get(), source.state.local.p.get())
        fresh.finalize()
    source.finalize()
