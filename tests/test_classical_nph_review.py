"""Regressions for the classical NPH piston measure and extended enthalpy."""

import cupy as cp
import numpy as np
import pytest
from ase import Atoms

from pydyn import ForceEvaluator, SimulationContext, State, TargetStress
from pydyn.constraints import RemoveCOMMomentum
from pydyn.dynamics import BarostatConfig, MTTKNPH, MTTKNPT, Simulation
from pydyn.dynamics.ensembles.nhc import MTTKNPTBarostatOp
from pydyn.forces.base import ForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.schedules import LinearRamp

pytestmark = pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")


class FreeParticles(ForceModel):
    implemented_properties = (FORCES, POTENTIAL_ENERGY, VIRIAL)

    def compute(self, state, context, properties=None):
        self.results = {
            FORCES: cp.zeros_like(state.r),
            POTENTIAL_ENERGY: 0.0,
            VIRIAL: cp.zeros((3, 3)),
        }


def free_gas(config, *, temperature=300.0, stress=None, constraints=(), dt=0.0005):
    atoms = Atoms("H4", positions=[[0, 0, 0], [1.6, 0, 0], [0, 1.6, 0], [0, 0, 1.6]],
                  cell=[8, 8, 8], pbc=True)
    state = State().from_atoms(atoms)
    if stress is None:
        stress = TargetStress.constant(dict.fromkeys(config.components, 0.0))
    context = SimulationContext(temperature, stress, list(constraints))
    ensemble = MTTKNPH(config, ForceEvaluator.from_model(FreeParticles()))
    sim = Simulation(state, context, dt, [], ensemble)
    sim.initialize()
    return sim


@pytest.mark.parametrize("components", [("x",), ("x", "y")])
@pytest.mark.parametrize("backend", [None, "auto", "device"])
def test_uncontrolled_momenta_and_extended_enthalpy(components, backend):
    sim = free_gas(BarostatConfig(components, p_tau=0.5))
    state = sim.state
    # This gas has transverse motion only, so the pressure force has no
    # particle work to exchange with either of the active normal axes.
    state.p[:, 2] = cp.array([100., -100., 100., -100.])
    piston = state.get_extension("mttk_barostat")
    piston.box_p[:] = 0.5 * piston.W
    transverse_p = state.p[:, 2].copy()
    enthalpy = sim.ensemble.get_conserved_energy
    initial = enthalpy(state, sim.conditions)
    if backend:
        sim.prepare(backend=backend)
    sim.run(10)
    cp.testing.assert_array_equal(state.p[:, 2], transverse_p)
    assert enthalpy(state, sim.conditions) == pytest.approx(initial, abs=1e-10, rel=0)


@pytest.mark.parametrize("components,rates,diagonal", [
    (("x",), [0.5], [0.5 + 0.5 / 4, 0.0, 0.0]),
    (("x", "z"), [0.5, -0.2], [0.5 + 0.3 / 8, 0.0, -0.2 + 0.3 / 8]),
])
def test_partial_kick_integrates_each_active_rate(components, rates, diagonal):
    sim = free_gas(BarostatConfig(components, p_tau=0.5))
    state = sim.state
    piston = state.get_extension("mttk_barostat")
    piston.box_p[:] = cp.asarray(rates) * piston.W
    initial = np.arange(1, 13, dtype=float).reshape(4, 3)
    state.p[:] = cp.asarray(initial)
    momentum, _ = sim.ensemble.op_list[2]
    dt = 0.01
    momentum.apply(state, sim.conditions, dt)
    expected = initial * np.exp(-dt * np.asarray(diagonal))
    np.testing.assert_allclose(state.p.get(), expected, rtol=2e-15, atol=0)


def test_partial_kick_preserves_a_custom_configs_borrowed_rate_tensor():
    class BorrowedTensor(BarostatConfig):
        def rate_tensor(self, rates):
            return self.tensor

    config = BorrowedTensor(("x",), p_tau=0.5)
    config.tensor = cp.diag(cp.array([0.5, 0.0, 0.0]))
    sim = free_gas(config)
    state = sim.state
    piston = state.get_extension("mttk_barostat")
    piston.box_p[:] = 0.5 * piston.W
    momentum, _ = sim.ensemble.op_list[2]
    momentum.apply(state, sim.conditions, 0.01)
    cp.testing.assert_array_equal(config.tensor, cp.diag(cp.array([0.5, 0.0, 0.0])))


def test_native_lowering_keeps_partial_momentum_as_a_checked_boundary():
    from ase.build import bulk
    from pydyn.dynamics.compiler.npt import lower_program
    from pydyn.forces.emt_force import EMTForceModel

    state = State().from_atoms(bulk("Cu", "fcc", a=3.7, cubic=True))
    context = SimulationContext(300.0, TargetStress.constant({"x": 0.0}))
    model = ForceEvaluator.from_model(EMTForceModel())
    sim = Simulation(state, context, 0.0005, [], MTTKNPH(BarostatConfig(("x",)), model))
    sim.initialize()
    program, reason = lower_program(sim)
    assert program is None
    assert "_NPHBarostatOp" in reason


@pytest.mark.parametrize("components,couple,dof", [
    (("x", "y"), "xy", 1),
    (("x", "y", "z"), "xy", 2),
    (("x", "y", "xy"), "xy", 2),
    (("x", "y", "z"), "xyz", 1),
    (("x", "y", "z"), "none", 3),
])
def test_chain_counts_independent_pistons(components, couple, dof):
    config = BarostatConfig(components, couple, 0.5)
    sim = free_gas(config, constraints=[RemoveCOMMomentum()])
    piston = sim.state.get_extension("mttk_barostat")
    assert piston.pressure_dof == dof
    sim.state.p[:, 0] = cp.array([100., -100., 100., -100.])
    sim.run(2)
    if couple != "none":
        for axis in couple:
            assert piston.box_p[components.index(axis)] == piston.box_p[components.index(couple[0])]
    # Existing component state is also checked against the NPH degree count.
    sim.ensemble.barostat_op.extend_state(sim.state, sim.conditions)
    if config.pressure_dof != dof:
        with pytest.raises(ValueError, match="does not match"):
            MTTKNPTBarostatOp(config).extend_state(sim.state, sim.conditions)


@pytest.mark.parametrize("temperature,pressure", [
    (LinearRamp(300, 600, 0, 1), 0.0),
    (300.0, LinearRamp(0, 1, 0, 1)),
])
def test_scheduled_targets_have_no_conserved_enthalpy(temperature, pressure):
    sim = free_gas(BarostatConfig(("x",), p_tau=0.5), temperature=temperature,
                   stress=TargetStress({"x": pressure}))
    for time in (0.0, 0.5, 1.0):
        conditions = sim.context.resolve(step=0, time=time)
        assert sim.ensemble.get_conserved_energy(sim.state, conditions) is None

@pytest.mark.parametrize("backend", [None, "auto", "device"])
def test_changing_coupled_axes_rejects_old_piston_before_writes(backend):
    source = free_gas(BarostatConfig(tuple("xyz"), "xy", 0.5))
    target = free_gas(BarostatConfig(tuple("xyz"), "yz", 0.5))
    if backend:
        target.prepare(backend=backend)
    wrong = source.state.get_extension("mttk_barostat").copy()
    assert wrong._nph_couple == "xy"
    target.state.register_extension(wrong)
    before = [array.copy() for array in (wrong.p_xi, wrong.box_p, target.state.r, target.state.p)]
    with pytest.raises((ValueError, RuntimeError), match="coupling|binding|changed|invalidated"):
        target.step()
    assert target.step_count == 0
    for actual, expected in zip((wrong.p_xi, wrong.box_p, target.state.r, target.state.p), before):
        cp.testing.assert_array_equal(actual, expected)
    # Reusing a populated State in a new Simulation takes the same check.
    untouched = source.state.copy()
    incompatible = Simulation(untouched, target.context, target.dt, [], target.ensemble)
    with pytest.raises(ValueError, match="coupling"):
        incompatible.initialize()


def test_component_disk_restart_requires_the_same_coupled_axes(tmp_path):
    from pydyn.checkpoint import read_component_checkpoint, restore_component_state, save_component_checkpoint

    source = free_gas(BarostatConfig(tuple("xyz"), "xy", 0.5))
    source.state.mttk_barostat.p_xi[0] = 0.125
    path = tmp_path / "nph.xyz"
    manifest = save_component_checkpoint(source, path)
    saved = read_component_checkpoint(manifest)
    copy = source.state.copy()
    assert copy.mttk_barostat._nph_couple == "xy"
    target = free_gas(BarostatConfig(tuple("xyz"), "xy", 0.5))
    restore_component_state(target, saved)
    source.run(2)
    target.run(2)
    cp.testing.assert_array_equal(target.state.mttk_barostat.xi, source.state.mttk_barostat.xi)
    cp.testing.assert_array_equal(target.state.box, source.state.box)
    wrong = free_gas(BarostatConfig(tuple("xyz"), "yz", 0.5))
    with pytest.raises(ValueError, match="configuration differs"):
        restore_component_state(wrong, saved)


@pytest.mark.parametrize("config,allowed", [
    (BarostatConfig(("x",)), True),
    (BarostatConfig(tuple("xyz"), "xyz"), True),
    (BarostatConfig(tuple("xyz"), "none", dict(x=.5, y=.8, z=1.)), True),
    (BarostatConfig(tuple("xyz"), "none", .5), False),
    (BarostatConfig(tuple("xyz"), "xy", .5), False),
])
def test_classical_nph_untagged_checkpoint_requires_unambiguous_old_coupling(config, allowed):
    from pydyn.checkpoint import collect_component_state, restore_component_state

    sim = free_gas(config)
    saved = collect_component_state(sim)
    for descriptor, payload in zip(saved["layout"], saved["payloads"]):
        if descriptor["type"].endswith("._NPHBarostatOp"):
            descriptor["type"] = "pydyn.dynamics.ensembles.nhc.MTTKNPTBarostatOp"
        elif descriptor["type"].endswith("._NPHMomentumOp"):
            descriptor["type"] = "pydyn.dynamics.ensembles.npt.MomentumOp"
        elif descriptor["slots"] == [["extension", "mttk_barostat"]]:
            del payload["_nph_couple"]
            payload["pressure_dof"] = config.pressure_dof
            payload["p_xi"][0] = 0.125
            piston_payload = payload
    # Even an otherwise unambiguous legacy layout cannot turn a PIMD
    # piston (different inertia) into a classical NPH piston.
    piston_payload["_pimd_couple"] = config.couple
    with pytest.raises(ValueError, match="layout"):
        restore_component_state(sim, saved)
    del piston_payload["_pimd_couple"]
    if allowed:
        restore_component_state(sim, saved)
        assert sim.state.mttk_barostat._nph_couple == config.couple
        assert sim.state.mttk_barostat.p_xi[0] == 0.125
    else:
        with pytest.raises(ValueError, match="legacy|layout"):
            restore_component_state(sim, saved)
        assert sim.state.mttk_barostat.p_xi[0] == 0.0

@pytest.mark.parametrize("classical_first", [False, True])
def test_classical_and_pimd_pistons_cannot_exchange_inertia(classical_first):
    from pydyn.dynamics import BeadForceEvaluator, PIMDMTKNPH, RingPolymerInitializer
    from pydyn.state import RingPolymerExtension
    from tests.gpu_checks.pimd_mtk.test_mtk import DeviceHarmonicProvider

    config = BarostatConfig.iso(0.5)
    classical = free_gas(config)
    atoms = classical.state.to_atoms()
    state = State().from_atoms(atoms)
    state.register_extension(RingPolymerExtension(P=4, T_ref=300.0))
    evaluator = BeadForceEvaluator(DeviceHarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
    pimd = Simulation(state, classical.context, classical.dt,
                      [RingPolymerInitializer(rng=cp.random.default_rng(2))],
                      PIMDMTKNPH(evaluator, config))
    pimd.run(1)
    assert not bool(cp.array_equal(pimd.state.mttk_barostat.W, classical.state.mttk_barostat.W))
    source, target = (classical, pimd) if classical_first else (pimd, classical)
    own = target.state.mttk_barostat
    foreign = source.state.mttk_barostat.copy()
    assert not own.configure_same_as(foreign)
    assert own.configure_same_as(own.copy())
    with pytest.raises(ValueError, match="fields differ"):
        own.load_state_dict(foreign.state_dict(source.state, source.conditions),
                            target.state, target.conditions)
    target.state.register_extension(foreign)
    saved_momentum = foreign.box_p.copy()
    with pytest.raises(ValueError, match="cannot reuse"):
        target.step()
    cp.testing.assert_array_equal(foreign.box_p, saved_momentum)


def test_classical_npt_binds_a_classical_piston_and_rejects_a_copied_pimd_piston():
    from pydyn.dynamics import BeadForceEvaluator, PIMDMTKNPH, RingPolymerInitializer
    from pydyn.state import RingPolymerExtension
    from tests.gpu_checks.pimd_mtk.test_mtk import DeviceHarmonicProvider

    config = BarostatConfig.iso(0.5)
    classical = free_gas(config)
    state = State().from_atoms(classical.state.to_atoms())
    state.register_extension(RingPolymerExtension(P=4, T_ref=300.0))
    evaluator = BeadForceEvaluator(DeviceHarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
    pimd = Simulation(state, classical.context, classical.dt,
                      [RingPolymerInitializer(rng=cp.random.default_rng(2))],
                      PIMDMTKNPH(evaluator, config))
    pimd.run(1)
    target = state.copy()
    target.remove_extension("ring_polymer")

    def as_classical_npt(frame):
        ensemble = MTTKNPT(0.1, config, ForceEvaluator.from_model(FreeParticles()))
        return Simulation(frame, classical.context, classical.dt, [], ensemble)

    incompatible = as_classical_npt(target)
    saved = target.mttk_barostat.box_p.copy()
    with pytest.raises(ValueError, match="cannot reuse a PIMD"):
        incompatible.initialize()
    cp.testing.assert_array_equal(target.mttk_barostat.box_p, saved)
    assert not target.has_extension("nh_thermostat")

    # Older classical NPT pistons have no coupling tag. Both those and
    # a compatible classical NPH piston use the ordinary classical inertia.
    for old_format in (False, True):
        frame = classical.state.copy()
        if old_format:
            del frame.mttk_barostat._nph_couple
        compatible = as_classical_npt(frame)
        compatible.run(1)
        cp.testing.assert_array_equal(frame.mttk_barostat.W, classical.state.mttk_barostat.W)
