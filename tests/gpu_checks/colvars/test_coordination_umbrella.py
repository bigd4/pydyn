"""Real-Torch checks for periodic molecular counts and fixed-cell NVT output."""

import math
from functools import partial

import cupy as cp
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.emt import EMT

from pydyn import EMTForceModel, ForceEvaluator, RingPolymerExtension, SimulationContext, State
from pydyn.bias.base.switch import LessThanCubic
from pydyn.bias.centroid import CentroidBiasBeadEvaluator
from pydyn.bias.colvar_log import ColvarLogger
from pydyn.bias.colvars import CoordinationRestraint, MolecularCount, centroid_pairs
from pydyn.dynamics import BeadForceEvaluator, PIMDNVT, Simulation
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


TARGET = 0.8
KAPPA = 0.2
D0, DMAX = 0.8, 1.1


def _reference(distance):
    # Two atoms, one neighbor per atom, with a cubic switch and a Gaussian interval.
    ratio = min(1.0, max(0.0, (distance - D0) / (DMAX - D0)))
    coordination = (2 * ratio + 1) * (ratio - 1)**2
    width = 0.2 * (1.2 - 0.8)
    lower = (coordination - 0.8) / (math.sqrt(2) * width)
    upper = (coordination - 1.2) / (math.sqrt(2) * width)
    cv = math.erf(lower) - math.erf(upper)
    energy = 0.5 * KAPPA * (cv - TARGET)**2
    dcv_dc = math.sqrt(2 / math.pi) / width * (math.exp(-lower**2) - math.exp(-upper**2))
    dc_dr = 6 * ratio * (ratio - 1) / (DMAX - D0)
    return cv, energy, KAPPA * (cv - TARGET) * dcv_dc * dc_dr


@pytest.mark.parametrize("internal_dtype", ["float32", "float64"])
def test_periodic_boundary_and_unwrapped_motion_preserve_count_and_force(internal_dtype):
    # A sheared slab with x and y periodic, and z open. Unwrapped atoms can
    # wander across the periodic faces while retaining the same local pair.
    cell = np.array([[8.0, 0.0, 0.0], [2.0, 7.0, 0.0], [0.0, 0.0, 10.0]])
    pbc = (True, True, False)
    positions = np.array([[0.35, 6.9, 3.0], [1.26, 6.9, 3.0]])
    cv = MolecularCount(2, LessThanCubic(D0, DMAX), internal_dtype=internal_dtype)
    restraint = CoordinationRestraint(cv, TARGET, KAPPA)
    expected_cv, expected_energy, expected_fx = _reference(0.91)

    reference = None
    for image in (0, -1, 128):
        shifted = positions.copy()
        shifted[1] += image * cell[1]
        pairs = centroid_pairs(shifted, cell, DMAX, pbc=pbc)
        np.testing.assert_array_equal(pairs, [[0, 1], [1, 0]])
        result = restraint.evaluate(shifted, cell, pairs, pbc=pbc)
        assert result["cv"] == pytest.approx(expected_cv, abs=2e-6)
        assert result["energy"] == pytest.approx(expected_energy, abs=5e-7)
        np.testing.assert_allclose(result["forces"], [[expected_fx, 0, 0], [-expected_fx, 0, 0]],
                                   rtol=2e-5, atol=1e-10)
        if reference is None:
            reference = result
        assert result["cv"] == pytest.approx(reference["cv"], abs=1e-11)
        assert result["energy"] == pytest.approx(reference["energy"], abs=1e-11)
        np.testing.assert_allclose(result["forces"], reference["forces"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(result["virial"], reference["virial"], rtol=0, atol=1e-9)

    open_axis = positions.copy()
    open_axis[1] += cell[2]
    pairs = centroid_pairs(open_axis, cell, DMAX, pbc=pbc)
    assert pairs.shape == (0, 2)
    result = restraint.evaluate(open_axis, cell, pairs, pbc=pbc)
    assert result["cv"] == pytest.approx(_reference(DMAX)[0])
    np.testing.assert_array_equal(result["forces"], 0.0)


@pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")
def test_four_bead_window_logs_the_completed_centroid_and_reuses_its_values(tmp_path):
    q = np.array([[[7.6, 4.0, 4.0], [x, 4.0, 4.0]] for x in (8.74, 8.44, 8.44, 8.44)])
    atoms = Atoms("H2", positions=q.mean(axis=0), cell=[8.0] * 3, pbc=True)
    state = State().from_atoms(atoms)
    ring = RingPolymerExtension(bead_r=cp.asarray(q), bead_p=cp.zeros_like(cp.asarray(q)), T_ref=300.0)
    state.register_extension(ring)
    ring.sync_from_beads(state)
    physical = BeadForceEvaluator(ForceEvaluator.from_model(EMTForceModel()),
                                  (FORCES, POTENTIAL_ENERGY, VIRIAL))

    class CountingCV(MolecularCount):
        evaluations = 0

        def forward(self, *args, **kwargs):
            self.evaluations += 1
            return super().forward(*args, **kwargs)

    cv = CountingCV(2, LessThanCubic(D0, DMAX))
    evaluator = CentroidBiasBeadEvaluator(
        physical, CoordinationRestraint(cv, TARGET, KAPPA),
        pairs_provider=partial(centroid_pairs, cutoff=DMAX),
    )
    # The first bead misses the cutoff even though the centroid has both edges.
    assert len(centroid_pairs(q[0], atoms.cell.array, DMAX, pbc=atoms.pbc)) == 0
    assert len(centroid_pairs(q.mean(axis=0), atoms.cell.array, DMAX, pbc=atoms.pbc)) == 2
    sim = Simulation(state, SimulationContext(300.0), 0.0002, [],
                     PIMDNVT(evaluator, kind="cayley"), trajectory_seed=2026)
    before, frames = [], []
    sim.attach(lambda _: before.append((cv.evaluations, physical.evaluations)), interval=2)
    path = tmp_path / "COLVAR"
    sim.attach(ColvarLogger(path, evaluator), interval=2)

    def record(driver):
        assert before[-1] == (cv.evaluations, physical.evaluations)
        frames.append((driver.step_count, cp.asnumpy(ring.bead_r), evaluator.last_evaluation(state)))

    sim.attach(record, interval=2)
    with torch.device("cuda"), torch.inference_mode():
        sim.run(4)
    assert cv.evaluations == 2 * sim.step_count
    assert path.read_text().splitlines()[0] == "#! FIELDS time cnb umb.bias"
    rows = np.loadtxt(path, comments="#")
    assert [step for step, _, _ in frames] == [2, 4]
    for (time, logged_cv, logged_bias), (step, beads, obs) in zip(rows, frames, strict=True):
        q1, q2 = beads.mean(axis=0)
        delta = np.array([math.remainder(value, 8.0) for value in q2 - q1])
        expected_cv, expected_energy, _ = _reference(np.linalg.norm(delta))
        assert time == pytest.approx(step * sim.dt)
        assert logged_cv == pytest.approx(expected_cv, abs=1e-11)
        assert logged_bias == pytest.approx(96.48533212331002 * expected_energy, abs=1e-10)
        assert obs["CV"] == pytest.approx(expected_cv, abs=1e-12)
        assert obs["U_bias"] == pytest.approx(expected_energy, abs=1e-12)
        energies = [Atoms("H2", positions=b, cell=atoms.cell, pbc=True, calculator=EMT())
                    .get_potential_energy() for b in beads]
        assert obs["PE"] == pytest.approx(np.mean(energies), abs=1e-12)
