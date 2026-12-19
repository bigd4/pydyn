"""Conserved-energy observations on real NEP trajectories with shared neighbors."""
from operator import attrgetter
import gc
import os

import cupy as cp
import numpy as np
import pytest
from ase.build import bulk

from pydyn import SimulationContext, State, TargetStress
from pydyn.constants import Constants
from pydyn.dynamics import BarostatConfig, MTTKNPT, NVTNoseHoover, Simulation
from pydyn.forces import ForceEvaluator, NEPForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.neighbors import SharedNeighborList


@pytest.fixture
def make_sim():
    model = os.getenv("PYDYN_PAIRS_MODEL")
    library = os.getenv("PYDYN_PAIRS_LIBRARY")
    if not model or not library:
        pytest.skip("Set PYDYN_PAIRS_MODEL and PYDYN_PAIRS_LIBRARY")

    def make(kind):
        physical = NEPForceModel(model, library=library, neighbor_backend="pydyn")
        if physical.symbols == ["Si"]:
            atoms = bulk("Si", "diamond", a=5.43, cubic=True) * (3, 3, 3)
        elif {"Ga", "N"}.issubset(physical.symbols):
            atoms = bulk("GaN", "wurtzite", a=3.19, c=5.19) * (5, 5, 3)
        else:
            pytest.skip("This fixture requires a Si or Ga/N NEP model")
        atoms.positions += np.random.default_rng(11).normal(0., .01, atoms.positions.shape)
        state = State().from_atoms(atoms)
        state.local.p = cp.asarray(np.random.default_rng(123).normal(0., 3., state.local.r.shape))
        SharedNeighborList.bind({"nep": physical}, skin=.3)
        evaluator = ForceEvaluator.from_model(physical)
        context = SimulationContext(target_temp=300., constraints=[])
        if kind == "npt":
            context.target_stress = TargetStress.constant(dict.fromkeys("xyz", 0.), unit="GPa")
            ensemble = MTTKNPT(.1, BarostatConfig.iso(1.), evaluator)
        else:
            ensemble = NVTNoseHoover(.1, evaluator)
        return Simulation(state, context, .0001, [], ensemble), physical

    yield make
    gc.collect()
    cp.cuda.runtime.deviceSynchronize()
    cp.get_default_memory_pool().free_all_blocks()


def _thermodynamics(state, potential):
    """Independent host sums for unconstrained chains at 300 K and zero load."""
    def kinetic(momentum, mass):
        return .5 * np.sum(cp.asnumpy(momentum)**2 / cp.asnumpy(mass))

    def chain(dof, positions, momentum, mass):
        q = cp.asnumpy(positions)
        return kinetic(momentum, mass) + 300. * Constants.kB * (dof * q[0] + q[1:].sum())

    dof = 3 * state.n_global
    ke = kinetic(state.local.p, state.local.m[:, None]) * Constants.mv2_to_e
    nh = state.nh_thermostat
    energy = float(potential) + ke + chain(dof, nh.eta, nh.p_eta, nh.Q)
    if state.has_extension("mttk_barostat"):
        b = state.mttk_barostat
        energy += kinetic(b.box_p, b.W) + chain(1, b.xi, b.p_xi, b.R)
    return energy, 2 * ke / (dof * Constants.kB)


def _compare_trajectory(sim, reference):
    assert (sim.step_count, sim.time) == (reference.step_count, reference.time)
    for name in ("local.r", "local.p", "box"):
        cp.testing.assert_allclose(attrgetter(name)(sim.state), attrgetter(name)(reference.state),
                                   rtol=0, atol=1e-10)
    for name, extension in reference.state.iter_extensions():
        current = sim.state.get_extension(name, required=True)
        for field, array in vars(extension).items():
            if isinstance(array, cp.ndarray):
                cp.testing.assert_allclose(getattr(current, field), array, rtol=0, atol=1e-10)


@pytest.mark.parametrize("kind", ["nvt", "npt"])
@pytest.mark.parametrize("backend", ["device", "auto", None], ids=["resident", "prepared", "checked"])
def test_resident_conserved_observation(make_sim, kind, backend):
    """Periodic reads preserve the next step and incur only diagnostic model calls.
    定期读取守恒量后，下一步结果保持不变，额外求值只用于诊断。
    """
    if backend == "device":
        pytest.importorskip("pydyn.dynamics._native_device")
    # The checked force packet is already complete after the last kick.
    checked, model = make_sim(kind)
    reference = {}
    for step in (2, 4, 6):
        checked.run(2)
        reference[step] = (_thermodynamics(checked.state, model.results[POTENTIAL_ENERGY]),
                           model.results[FORCES].copy(), model.results[VIRIAL].copy())

    sim, physical = make_sim(kind)
    control, unobserved = make_sim(kind)
    seen = []

    def observe(current):
        before = physical.evaluation_count
        ensemble, state, conditions = current.ensemble, current.state, current.conditions
        energy = ensemble.get_conserved_energy(state, conditions)
        temp = conditions.get_temperature(state)
        packet = ensemble.force_evaluator.compute(state, conditions, [FORCES, VIRIAL])
        thermo, forces, virial = reference[current.step_count]
        np.testing.assert_allclose([energy, temp], thermo, rtol=0, atol=1e-10)
        cp.testing.assert_allclose(packet[FORCES], forces, rtol=0, atol=1e-10)
        cp.testing.assert_allclose(packet[VIRIAL], virial, rtol=0, atol=1e-10)
        seen.append((current.step_count, physical.evaluation_count - before))

    sim.attach(observe, interval=2)
    if backend is not None:
        for trajectory in (sim, control):
            report = trajectory.prepare(backend=backend)
            if backend == "device":
                assert report["execution_type"] == "resident", report
            else:
                assert "Generated fixed operator call sequence" in report["optimized"]
    plan = sim._execution_plan
    for step in (3, 6):  # Include the first step following the initial read.
        control.run(3)
        sim.run(3)
        assert sim._execution_plan is plan
        _compare_trajectory(sim, control)
        assert unobserved.evaluation_count == step + 1
        assert physical.evaluation_count == unobserved.evaluation_count + sum(n for _, n in seen)
    _compare_trajectory(sim, checked)
    # Resident propagation and Python queries have separate NEP engines.
    assert seen == [(step, int(backend == "device")) for step in (2, 4, 6)]


@pytest.mark.parametrize("edit", ["interval", "neighbors"])
def test_read_between_runs_preserves_checks(make_sim, edit):
    """A later schedule or neighbor rebind still requires preparation.
    分段读取后再修改回调周期或更换邻居表，旧计划应在推进之前失效。
    """
    pytest.importorskip("pydyn.dynamics._native_device")
    sim, physical = make_sim("nvt")
    seen = []
    registration = sim.attach(lambda current: seen.append(current.step_count), interval=2)
    report = sim.prepare(backend="device")
    assert report["execution_type"] == "resident", report
    plan = sim._execution_plan
    sim.run(2)
    assert np.isfinite(sim.ensemble.get_conserved_energy(sim.state, sim.conditions))
    sim.step()
    assert sim._execution_plan is plan and sim.step_count == 3 and seen == [2]

    if edit == "interval":
        registration.interval = 3
    else:
        service = SharedNeighborList({"nep": physical.neighbor_request()}, skin=.5)
        physical.neighbor_list = service.view("nep")
    before = sim.state.copy()
    with pytest.raises(RuntimeError, match="prepare"):
        sim.run(1)
    assert sim.step_count == 3 and seen == [2]
    cp.testing.assert_array_equal(sim.state.local.r, before.local.r)
    cp.testing.assert_array_equal(sim.state.local.p, before.local.p)
