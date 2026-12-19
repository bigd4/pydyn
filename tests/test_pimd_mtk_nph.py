"""Pressure and extended enthalpy through the public PIMD NPH driver."""

import cupy as cp
import numpy as np
import pytest

from pydyn import ForceEvaluator, SimulationContext, State, TargetStress
from pydyn.constants import Constants
from pydyn.dynamics import (
    BarostatConfig, BeadForceEvaluator, MTTKNPH, PIMDMTKNPH, PIMDMTKNPT, Simulation,
)
from pydyn.schedules import Constant, LinearRamp
from pydyn.state import RingPolymerExtension
from tests.test_pimd_mtk_npt import BOX, CENTERS, MASSES, PROPERTIES, T, TAU, QuarticWell


pytestmark = pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")

STIFFNESS = 0.35  # eV/Å⁴
MOMENTA = np.array([[76., -20., 11.], [22., 60., -30.]])  # amu Å/ps
DT = 0.001  # ps


def _simulation(config, targets, r, p, *, dt=DT, kind="exact", classical=False,
                stiffness=STIFFNESS, pbc=(True, True, True), temperature=T):
    state = State(r=cp.asarray(r.mean(axis=0)), p=cp.asarray(p.mean(axis=0)),
                  m=cp.asarray(MASSES), box=cp.asarray(BOX), atomic_number=cp.array([1, 2]),
                  pbc=cp.asarray(pbc))
    forces = ForceEvaluator.from_model(QuarticWell(stiffness))
    if classical:
        assert len(r) == 1
        ensemble = MTTKNPH(config, forces)
    else:
        state.register_extension(RingPolymerExtension(
            bead_r=cp.asarray(r), bead_p=cp.asarray(p), T_ref=T,
        ))
        ensemble = PIMDMTKNPH(BeadForceEvaluator(forces, PROPERTIES), config, kind=kind)
    context = SimulationContext(temperature, TargetStress(targets, unit="eV/A^3"))
    return Simulation(state, context, dt, [], ensemble)


@pytest.mark.parametrize("target, direction", [(0.008, -1), (-0.008, 1)],
                         ids=["compression", "expansion"])
def test_single_bead_pressure_and_first_cell_step_match_mass_specific_reference(target, direction):
    config = BarostatConfig.iso(TAU)
    targets = dict.fromkeys("xyz", target)
    volume = np.linalg.det(BOX)
    kinetic = (MOMENTA.T @ (MOMENTA / MASSES[:, None])) * Constants.mv2_to_e
    virial = sum(-STIFFNESS * r.dot(r) * np.outer(r, r) for r in CENTERS)
    pressure = np.trace(kinetic + virial) / (3 * volume)
    correction = np.trace(kinetic) / (3 * len(MASSES))
    drive = volume * (pressure - target) + correction
    strains = {}
    for classical in (True, False):
        sim = _simulation(config, targets, CENTERS[None], MOMENTA[None], classical=classical)
        sim.initialize()
        measured_pressure = sim.ensemble.get_pressure(sim.state, sim.conditions)
        assert measured_pressure == pytest.approx(pressure * Constants.e_to_pV / 1e4, rel=2e-13)
        count = len(MASSES) + int(classical)
        mass = count * Constants.kB * T * TAU**2
        np.testing.assert_allclose(sim.state.mttk_barostat.W.get(), mass, rtol=1e-15)

        sim.step()
        # The zero piston momentum receives a half kick, then drives a full-step strain.
        strain = DT**2 * drive / (2 * mass)
        np.testing.assert_allclose(sim.state.box.get(), BOX * np.exp(strain), rtol=2e-14)
        assert np.sign(float(sim.state.volume) - volume) == direction
        length = float(sim.state.box[0, 0])
        strains["classical" if classical else "one bead"] = float(np.log(length / BOX[0, 0]))
    print(f"{target=:+.3f} eV/Å³, pressure={measured_pressure:.8g} GPa, first log strains={strains}")


@pytest.mark.parametrize("kind", ["exact", "cayley"])
def test_free_internal_mode_and_live_piston_chain(kind):
    signs = np.array([1., -1., 1., -1.])
    amplitude = 0.04
    r = np.repeat(CENTERS[None], len(signs), axis=0)
    r[:, 0, 0] += amplitude * signs
    dt = 0.002
    sim = _simulation(BarostatConfig.iso(TAU), dict.fromkeys("xyz", 0.004),
                      r, np.zeros_like(r), dt=dt, kind=kind, stiffness=0.)
    sim.run(1)
    omega = 2 * len(signs) * Constants.kB * T / Constants.hbar
    angle = omega * dt if kind == "exact" else 2 * np.arctan(omega * dt / 2)
    q = sim.state.ring_polymer.bead_r.get()[:, 0, 0]
    assert signs @ q / len(signs) == pytest.approx(amplitude * np.cos(angle), abs=3e-15)
    assert float(sim.state.volume) < np.linalg.det(BOX)
    assert float(sim.state.mttk_barostat.p_xi[0]) != 0.


def test_nph_adopts_pimd_npt_piston_from_an_in_memory_state_copy():
    config = BarostatConfig.iso(TAU)
    state = State(r=cp.asarray(CENTERS), p=cp.asarray(MOMENTA / 2),
                  m=cp.asarray(MASSES), box=cp.asarray(BOX), atomic_number=cp.array([1, 2]),
                  pbc=cp.ones(3, dtype=bool))
    state.register_extension(RingPolymerExtension(
        bead_r=cp.repeat(state.local.r[None], 4, axis=0),
        bead_p=cp.repeat(state.local.p[None], 4, axis=0),
        T_ref=T,
    ))
    pressure = TargetStress.constant(dict.fromkeys("xyz", 0.004), unit="eV/A^3")
    npt_forces = BeadForceEvaluator(ForceEvaluator.from_model(QuarticWell(STIFFNESS)), PROPERTIES)
    source = Simulation(state, SimulationContext(T, pressure), DT, [],
                        PIMDMTKNPT(npt_forces, config, seed=2026))
    source.run(2)
    copied = source.state.copy()
    piston = copied.mttk_barostat
    snapshot = piston.state_dict(copied, source.conditions)
    assert float(piston.p_xi[0]) != 0.

    nph_forces = BeadForceEvaluator(ForceEvaluator.from_model(QuarticWell(STIFFNESS)), PROPERTIES)
    sim = Simulation(copied, SimulationContext(T, pressure), DT, [], PIMDMTKNPH(nph_forces, config))
    sim.initialize()
    assert copied.mttk_barostat is piston
    np.testing.assert_equal(piston.state_dict(copied, sim.conditions), snapshot)
    sim.step()
    assert np.isfinite(sim.ensemble.get_conserved_energy(copied, sim.conditions))


def _reference_enthalpy_terms(sim, target_stress):
    """Evaluate four energy terms on the CPU directly from the observed trajectory."""
    ring = sim.state.ring_polymer
    r, p = ring.bead_r.get(), ring.bead_p.get()
    beads = len(r)
    kT = Constants.kB * T
    velocity_conversion = Constants.mv2_to_e
    kinetic = 0.5 * velocity_conversion * np.sum(p**2 / MASSES[:, None])
    potential = STIFFNESS / 4 * np.sum(np.sum(r**2, axis=2)**2)
    links = r - np.roll(r, 1, axis=0)
    spring = 0.5 * velocity_conversion * (beads * kT / Constants.hbar)**2 * np.sum(
        MASSES[:, None] * links**2
    )
    ring_energy = (kinetic + potential + spring) / beads

    piston = sim.state.mttk_barostat
    mass = beads * len(MASSES) * kT * TAU**2
    piston_energy = np.dot(piston.box_p.get(), piston.box_p.get()) / (2 * mass)
    chain_q, chain_p = piston.xi.get()[:-1], piston.p_xi.get()[:-1]
    # One coupled x/y mode, one z mode and one xy shear mode.
    chain_energy = np.dot(chain_p, chain_p) / (2 * kT * TAU**2)
    chain_energy += kT * (3 * chain_q[0] + chain_q[1:].sum())

    box = sim.state.box.get()
    volume0 = np.linalg.det(BOX)
    deformation = np.linalg.solve(BOX, box)
    pressure = np.trace(target_stress) / 3
    deviatoric = target_stress - pressure * np.eye(3)
    work = (pressure * (np.linalg.det(box) - volume0)
            + 0.5 * volume0 * np.sum(deviatoric * (deformation @ deformation.T - np.eye(3))))
    return np.array([ring_energy, piston_energy, chain_energy, work])


@pytest.mark.parametrize("kind", ["exact", "cayley"])
def test_four_bead_enthalpy_terms_and_timestep_refinement(kind):
    config = BarostatConfig(("x", "y", "z", "xy"), couple="xy", p_tau=TAU)
    targets = {"x": 0.004, "y": 0.004, "z": 0.0015, "xy": 0.001}
    target_tensor = np.diag([targets[name] for name in "xyz"])
    target_tensor[0, 1] = target_tensor[1, 0] = targets["xy"]
    rng = np.random.default_rng(2026)
    r = CENTERS + rng.normal(0., 0.055, size=(4, *CENTERS.shape))
    p = MOMENTA / 2 + rng.normal(0., 17., size=r.shape)

    errors, drifts = [], []
    for refinement in (1, 2):
        sim = _simulation(config, targets, r, p, dt=DT / refinement, kind=kind)
        steps = 120 * refinement  # Both trajectories span 0.12 ps.
        enthalpies = []

        def observe(current):
            ensemble, state, conditions = current.ensemble, current.state, current.conditions
            enthalpy = ensemble.get_conserved_energy(state, conditions)
            assert np.isfinite(enthalpy)
            enthalpies.append(enthalpy)
            if current.step_count in (0, steps // 2, steps):
                expected = _reference_enthalpy_terms(current, target_tensor)
                actual = tuple(float(term) for term in ensemble._enthalpy_terms(state, conditions))
                np.testing.assert_allclose(actual, expected, rtol=5e-13, atol=2e-14)
                assert enthalpy == pytest.approx(expected.sum(), abs=3e-14, rel=0.)
                if current.step_count == steps:
                    assert np.all(np.abs(expected) > 1e-5)
                    print(f"{kind} dt={current.dt} ps: H_RP/P, piston, chain, work (eV) = {actual}")

        sim.initialize()
        observe(sim)
        sim.attach(observe, interval=refinement)  # Sample matching physical times.
        sim.run(steps)
        assert sim.time == pytest.approx(0.12)
        deviation = np.asarray(enthalpies[1:]) - enthalpies[0]
        early, late = np.split(deviation, 2)
        errors.append(float(np.max(np.abs(deviation))))
        drifts.append(float(late.mean() - early.mean()))

    print(f"{kind}: max enthalpy errors (eV)={errors}, late minus early means (eV)={drifts}")
    assert errors[0] < 5e-4
    assert errors[1] < 0.35 * errors[0]
    assert abs(drifts[0]) < 1e-4
    assert abs(drifts[1]) < 0.35 * abs(drifts[0]) + 1e-8


@pytest.mark.parametrize("changing", ["temperature", "controlled-stress", "inactive-stress"])
def test_extended_enthalpy_follows_temperature_and_controlled_stress_schedules(changing):
    config = BarostatConfig(("x", "y"), p_tau=TAU)
    targets = {"x": 0.004, "y": 0.002, "z": 0.}
    initial_r = np.repeat(CENTERS[None], 4, axis=0)
    initial_p = np.repeat(MOMENTA[None] / 2, 4, axis=0)

    def new_slab():
        return _simulation(config, targets, initial_r, initial_p,
                           pbc=(True, True, False), temperature=Constant(T))

    sim = new_slab()
    sim.run(1)
    ensemble, state = sim.ensemble, sim.state
    assert np.isfinite(ensemble.get_conserved_energy(state, sim.conditions))
    piston = state.mttk_barostat
    mass, reference = piston.W.copy(), piston.reference_box.copy()
    ramp_end = sim.time + 2 * DT
    if changing == "temperature":
        sim.context.target_temp = LinearRamp(T, 450., sim.time, ramp_end)
    else:
        axis = "x" if changing == "controlled-stress" else "z"
        sim.context.update_target_stress({axis: LinearRamp(targets[axis], 0.008, sim.time, ramp_end)},
                                         unit="eV/A^3")

    for _ in range(3):
        sim.step()
        energy = ensemble.get_conserved_energy(state, sim.conditions)
        if changing == "inactive-stress":
            assert np.isfinite(energy)
        else:
            assert energy is None
    cp.testing.assert_array_equal(piston.W, mass)

    if changing == "temperature":
        assert sim.conditions.target_temp == pytest.approx(450.)
    else:
        assert sim.conditions.target_stress[axis] == pytest.approx(0.008)
    if changing == "inactive-stress":
        control = new_slab()
        control.run(sim.step_count)
        cp.testing.assert_array_equal(state.box, control.state.box)
        cp.testing.assert_array_equal(piston.reference_box, reference)
        assert energy == pytest.approx(
            control.ensemble.get_conserved_energy(control.state, control.conditions), abs=1e-14, rel=0.
        )
