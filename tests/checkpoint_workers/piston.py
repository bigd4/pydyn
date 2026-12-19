"""Resume already-bound classical and ring-polymer pistons across two job cuts."""

from pathlib import Path
import sys

import cupy as cp
import numpy as np

from pydyn.constants import Constants
from pydyn.dynamics import Simulation
from pydyn.schedules import LinearRamp
from pydyn.state import RingPolymerExtension
from tests.checkpoint_workers.dynamics import DT, frame, make


def configured(case, leg):
    if case.startswith("pimd"):
        kind, reference = case.rsplit("-", 1)
        sim = make(kind)
        # Pre-filled beads without an initializer are a supported alternative
        # to drawing a new ring, with or without an explicit mass temperature.
        state = sim.state
        state.register_extension(RingPolymerExtension(
            bead_r=cp.repeat(state.local.r[None], 4, axis=0),
            bead_p=cp.repeat(state.local.p[None], 4, axis=0),
            T_ref=375.0 if reference == "explicit" else None,
        ))
        sim = Simulation(state, sim.context, DT, [], sim.ensemble)
        if leg in ("continuous", "save"):
            sim.step()
        sim.context.target_temp = 600.0
        return sim

    sim = make("nph")
    if case == "numpy":
        sim.context.target_temp = np.float32(300)
        return sim
    if leg in ("continuous", "save"):
        sim.context.target_temp = LinearRamp(300.0, 0.0, 0.0, 2 * DT)
        sim.run(3)
        assert sim.conditions.target_temp == 0.0
    if case == "copied" and leg != "again":
        # A copied production start and a fresh reader with a compatible
        # independently initialized piston. The second reader starts bare.
        if leg == "resume":
            sim.initialize()
        state = sim.state.copy()
        sim.finalize()
        sim = make("nph")
        sim = Simulation(state, sim.context, DT, [], sim.ensemble)
    sim.context.target_temp = (LinearRamp(0.0, 300.0, 3 * DT, 11 * DT)
                               if case == "reheat" else 0.0)
    return sim


def snapshot(sim, case):
    piston = sim.state.mttk_barostat
    assert piston.chain_reference_temp == 300.0
    np.testing.assert_allclose(piston.R[:-1].get(), Constants.kB * 300.0 * .15**2, rtol=1e-14)
    assert (float(piston.R[-1]), float(piston.xi[-1]), float(piston.p_xi[-1])) == (1., 0., 0.)
    values = frame(sim)
    if case.startswith("pimd"):
        reference = 375.0 if case.endswith("explicit") else None
        assert sim.state.ring_polymer.T_ref == reference
        assert sim.conditions.target_temp == 600.0
        assert piston.ring_inertia == (4, 4, reference or 300.0)
        expected_w = 4 * 4 * Constants.kB * (reference or 300.0) * .15**2
        if reference is None:
            values["ring_polymer.T_ref"] = np.asarray("unset")
    else:
        assert piston.ring_inertia is None
        if case == "numpy":
            assert sim.conditions.target_temp == 300.0
        elif case == "reheat":
            assert sim.conditions.reference_target_temp == 0.0
            assert sim.conditions.target_temp > 0.0
        else:
            assert sim.conditions.target_temp == 0.0 and np.isfinite(values["run_energy"])
        expected_w = (4 + 1) * Constants.kB * 300.0 * .15**2
    np.testing.assert_allclose(piston.W.get(), expected_w, rtol=1e-14)
    return values


def run(case, leg, directory):
    sim = configured(case, leg)
    boundary = 5 if case in ("hold", "reheat") else 2
    path = directory / f"{case}.npz"
    if leg in ("continuous", "save"):
        if leg == "save":
            sim.checkpoint_every(boundary, path)
        sim.run(boundary - sim.step_count)
    else:
        sim.restore_checkpoint(path)
    assert sim.step_count == boundary + int(leg == "again")
    end = {"continuous": 2, "save": 0, "resume": 1, "again": 2}[leg]
    while True:
        data = snapshot(sim, case)
        control = directory / f"{case}-{sim.step_count}.npz"
        if leg == "continuous":
            np.savez(control, **data)
        else:
            with np.load(control, allow_pickle=False) as expected:
                assert set(data) == set(expected)
                for key, value in data.items():
                    np.testing.assert_array_equal(value, expected[key], err_msg=f"{case}: {key}")
        if sim.step_count == boundary + end:
            break
        sim.step()
    if leg == "resume":
        sim.save_checkpoint(path)
    sim.finalize()


if __name__ == "__main__":
    for name in ("hold", "reheat", "copied", "numpy", "pimd_npt-implicit", "pimd_nph-implicit",
                 "pimd_npt-explicit", "pimd_nph-explicit"):
        run(name, sys.argv[1], Path(sys.argv[2]))
