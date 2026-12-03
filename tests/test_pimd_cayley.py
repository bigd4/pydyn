"""Forced highest-frequency ring mode at the resonance of two half Cayley maps."""

import numpy as np
import pytest
from ase import Atoms

from pydyn import SimulationContext, State, TargetStress
from pydyn.constants import Constants
from pydyn.dynamics import (
    BarostatConfig, BeadForceEvaluator, PIMDMTKNPH, PIMDMTKNPT,
    PIMDNPT, PIMDNVE, PIMDNVT, Simulation,
)
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension, use_backend
from tests.gpu_checks.pimd_mtk.test_mtk import numpy_mtk
from tests.test_pimd_ops import HarmonicProvider


P = 64
TEMPERATURE = 300.0
OMEGA_RING = 2 * P * Constants.kB * TEMPERATURE / Constants.hbar
OMEGA_EXTERNAL = 700.0  # ps^-1, for a particle of mass 1 amu
DT = 3.96 / OMEGA_RING
ALTERNATING = (-1.0) ** np.arange(P)


def _harmonic_driver(ensemble_type, kind, amplitude, *, moving_centroid=False):
    state = State().from_atoms(Atoms("H", positions=[[0., 0., 0.]], masses=[1.],
                                    cell=8.0 * np.eye(3), pbc=True))
    bead_r = np.zeros((P, 1, 3))
    bead_p = np.zeros_like(bead_r)
    bead_r[:, 0, 0] = amplitude * ALTERNATING
    if moving_centroid:
        bead_r[:, 0, 1] = 0.03
        bead_p[:, 0, 1] = 0.25
    beads = RingPolymerExtension(P=P, T_ref=TEMPERATURE, bead_r=bead_r, bead_p=bead_p)
    state.register_extension(beads)
    beads.sync_from_beads(state)
    evaluator = BeadForceEvaluator(
        HarmonicProvider(OMEGA_EXTERNAL**2 / Constants.e_to_mv2),
        (FORCES, POTENTIAL_ENERGY, VIRIAL),
    )
    if ensemble_type in (PIMDMTKNPT, PIMDMTKNPH):
        ensemble = ensemble_type(evaluator, BarostatConfig.iso(0.5), seed=7, kind=kind)
    elif ensemble_type is PIMDNPT:
        ensemble = ensemble_type(evaluator, pressure=0., seed=7, kind=kind)
    elif ensemble_type is PIMDNVT:
        ensemble = ensemble_type(evaluator, seed=7, kind=kind)
    else:
        ensemble = ensemble_type(evaluator, kind=kind)
    stress = TargetStress.constant(dict.fromkeys("xyz", 0.), unit="GPa")
    return Simulation(state, SimulationContext(TEMPERATURE, stress), DT, [], ensemble)


def _step_matrix(angle):
    kick = np.array([[1., 0.], [-DT * OMEGA_EXTERNAL**2 / 2, 1.]])
    cosine, sine = np.cos(angle), np.sin(angle)
    free_ring = np.array([[cosine, sine / OMEGA_RING], [-OMEGA_RING * sine, cosine]])
    return kick @ free_ring @ kick


def _highest_mode(sim):
    beads = sim.state.ring_polymer
    return np.array([ALTERNATING @ field[:, 0, 0] / P
                     for field in (beads.bead_r, beads.bead_p)])


@pytest.mark.parametrize("prepared", [False, True])
def test_forced_cayley_mode_matches_stable_full_step(prepared):
    angle = 2 * np.arctan(OMEGA_RING * DT / 2)
    step = _step_matrix(angle)
    old_step = _step_matrix(4 * np.arctan(OMEGA_RING * DT / 4))
    assert max(abs(np.linalg.eigvals(old_step))) > 1.03
    assert max(abs(np.linalg.eigvals(step))) == pytest.approx(1., abs=1e-14)

    with use_backend("numpy"):
        sim = _harmonic_driver(PIMDNVE, "cayley", 0.02)
        sim.initialize()
        if prepared:
            sim.prepare()
        initial_energy = sim.ensemble.get_conserved_energy(sim.state, sim.conditions)
        for t in (1, 40, 80, 120, 160):
            sim.run(t - sim.step_count)
            expected = np.linalg.matrix_power(step, t) @ [0.02, 0.]
            np.testing.assert_allclose(_highest_mode(sim), expected, rtol=5e-12, atol=1e-12)
        q, v = expected
        omega_squared = OMEGA_RING**2 + OMEGA_EXTERNAL**2
        ratio = (v**2 + omega_squared * q**2) / (omega_squared * 0.02**2)
        assert 0.93 < ratio < 0.95
        energy = sim.ensemble.get_conserved_energy(sim.state, sim.conditions)
        assert energy / initial_energy == pytest.approx(ratio, rel=5e-12)


@pytest.mark.parametrize("ensemble_type", [PIMDNVT, PIMDNPT, PIMDMTKNPT, PIMDMTKNPH])
@pytest.mark.parametrize("kind", ["exact", "cayley"])
def test_forced_mode_with_thermostat_and_cell_flows(numpy_mtk, ensemble_type, kind):
    # With identical bath draws, the difference between trajectories obeys the
    # homogeneous mode equation, even under separately evolving centroids and cells.
    drivers = [_harmonic_driver(ensemble_type, kind, amplitude, moving_centroid=True)
               for amplitude in (0.02, 0.)]
    for sim in drivers:
        sim.prepare()
        initial_box = sim.state.box.copy()
        initial_centroid = sim.state.r.copy()
        sim.step()
        assert not np.array_equal(sim.state.r, initial_centroid)
        if ensemble_type is not PIMDNVT:
            assert not np.array_equal(sim.state.box, initial_box)

    angle = OMEGA_RING * DT
    if kind == "cayley":
        angle = 2 * np.arctan(angle / 2)
    expected = _step_matrix(angle) @ [0.02, 0.]
    if ensemble_type is not PIMDMTKNPH:
        # The initial momentum difference is zero. Only the closing PILE half
        # step contributes a damping factor (gamma = 2 * omega for pilescale 1).
        expected[1] *= np.exp(-DT * OMEGA_RING)
    np.testing.assert_allclose(_highest_mode(drivers[0]) - _highest_mode(drivers[1]),
                               expected, rtol=2e-12, atol=2e-13)
