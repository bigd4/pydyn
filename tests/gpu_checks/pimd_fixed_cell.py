"""Run the public fixed-cell PIMD driver on CuPy, with independent physical controls."""

import math

import cupy as cp
import numpy as np
from ase import Atoms

from pydyn import (
    EMTForceModel, FORCES, ForceEvaluator, ForceModel, POTENTIAL_ENERGY,
    RingPolymerExtension, SimulationContext, State, VIRIAL,
)
from pydyn.constants import Constants
from pydyn.dynamics import (
    BeadForceEvaluator, PIMDNVE, PIMDNVT, RingPolymerInitializer,
    Simulation, VelocityVerlet,
)

PROPERTIES = (FORCES, POTENTIAL_ENERGY, VIRIAL)


def check_single_bead(kind):
    atoms = Atoms("CuAg", positions=[[1, 2, 3], [3.4, 2.1, 3.2]], cell=[8, 9, 10], pbc=True)
    classical = State().from_atoms(atoms)
    classical.local.p = cp.asarray([[1.0, -1.0, 0.5], [-0.3, 2.0, 0.6]])
    quantum = classical.copy()
    quantum.register_extension(
        RingPolymerExtension(quantum.local.r[None].copy(), quantum.local.p[None].copy(), T_ref=300.0)
    )
    ctx = SimulationContext(target_temp=300.0)
    ref = Simulation(classical, ctx, 0.00025, [], VelocityVerlet(ForceEvaluator.from_model(EMTForceModel())))
    forces = BeadForceEvaluator(ForceEvaluator.from_model(EMTForceModel()), PROPERTIES)
    ensemble = PIMDNVE(forces, kind=kind)
    sim = Simulation(quantum, ctx, 0.00025, [], ensemble)
    max_r = max_p = 0.0
    for _ in range(16):
        ref.step()
        sim.step()
        max_r = max(max_r, float(cp.abs(quantum.local.r - classical.local.r).max()))
        max_p = max(max_p, float(cp.abs(quantum.local.p - classical.local.p).max()))
    print(f"P=1 {kind} vs velocity Verlet over 16 steps: max |dr|={max_r:.3g} Å, "
          f"max |dp|={max_p:.3g} amu Å/ps")
    assert max_r < 1e-11 and max_p < 1e-9
    cp.testing.assert_array_equal(quantum.box, classical.box)


class HarmonicWells(ForceModel):
    implemented_properties = PROPERTIES
    cache_state_fields = frozenset({"r"})
    cache_context_fields = frozenset()

    def __init__(self, stiffness):
        super().__init__()
        self.stiffness = stiffness

    def cache_parameter_key(self):
        return self.stiffness

    def compute(self, view, context, properties):
        properties, needed = self.begin_compute(view, context, properties)
        if needed:
            forces = -self.stiffness * view.r
            if FORCES in properties:
                self.results[FORCES] = forces
            if POTENTIAL_ENERGY in properties:
                self.results[POTENTIAL_ENERGY] = -0.5 * cp.sum(forces * view.r)
            if VIRIAL in properties:
                self.results[VIRIAL] = view.r.T @ forces


def check_harmonic_kinetic():
    # Independent isotropic wells reduce sampling error without assuming
    # that successive trajectory frames or the three estimators are independent.
    n, p, temp, mass = 512, 8, 300.0, 1.0
    beta = 1.0 / (Constants.kB * temp)
    x = 4.0  # beta * hbar * oscillator frequency
    omega = x / (Constants.hbar * beta)
    stiffness = mass * omega**2 * Constants.mv2_to_e
    atoms = Atoms(numbers=[1] * n, masses=[mass] * n, positions=np.zeros((n, 3)),
                  cell=[25.0] * 3)
    state = State().from_atoms(atoms)
    state.register_extension(RingPolymerExtension(P=p))
    model = ForceEvaluator.from_model(HarmonicWells(stiffness))
    ensemble = PIMDNVT(BeadForceEvaluator(model, PROPERTIES), tau=0.015,
                       kind="cayley", seed=472)
    sim = Simulation(state, SimulationContext(target_temp=temp), dt=0.0005,
                     initializer=[RingPolymerInitializer(rng=cp.random.default_rng(471))],
                     ensemble=ensemble)
    sim.run(256)
    samples = []
    for _ in range(128):
        sim.run(4)
        values = ensemble.get_estimators(state, sim.conditions)
        samples.append([float(values["K_cv"]) / n, float(values["K_prim"]) / n])

    # Finite-P partition function of a 3D quantum harmonic oscillator.
    u = x / (2 * p)
    expected = (3 * Constants.hbar * omega / 4
                / math.tanh(p * math.asinh(u)) / math.sqrt(1 + u**2))
    k_cv, k_prim = np.mean(samples, axis=0)
    print(f"P={p}, beta*hbar*omega={x:g}: analytic K={expected:.8f}, "
          f"sampled K_cv={k_cv:.8f}, K_prim={k_prim:.8f} eV/atom")
    np.testing.assert_allclose(k_cv, expected, rtol=0.015, atol=0)
    np.testing.assert_allclose(k_prim, expected, rtol=0.03, atol=0)


if __name__ == "__main__":
    for propagator in ("exact", "cayley"):
        check_single_bead(propagator)
    check_harmonic_kinetic()
