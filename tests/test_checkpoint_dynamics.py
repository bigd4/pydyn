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
    np.testing.assert_array_equal(restored.state.p.get(), original.state.p.get())

    # An omitted registration in the restart script must fail before writes.
    missing, _ = configured("nh_thermostat")
    before = missing.state.r.get()
    with pytest.raises(ValueError, match="component layout"):
        missing.restore_checkpoint(path)
    assert missing.step_count == 0 and not missing.state.has_extension("mttk_barostat")
    np.testing.assert_array_equal(missing.state.r.get(), before)
