"""Classical MTK pressure response and cell admission through Simulation."""

from operator import attrgetter
import cupy as cp
import numpy as np
import pytest
from ase import Atoms

from pydyn import ForceEvaluator, SimulationContext, State, TargetStress
from pydyn.checkpoint import copy_payload
from pydyn.dynamics import (
    BarostatConfig, MTTKNPT, NVTNoseHoover, Simulation, SpinMTTKNPT, VelocityVerlet,
)
from pydyn.forces.base import ForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, SPIN_TORQUES, VIRIAL
from pydyn.state import SpinExtension

pytestmark = pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")


class FreeParticles(ForceModel):
    implemented_properties = (FORCES, VIRIAL, POTENTIAL_ENERGY, SPIN_TORQUES)

    def compute(self, state, context, properties=None):
        self.results = {
            FORCES: cp.zeros_like(state.local.r),
            VIRIAL: cp.zeros((3, 3)),
            POTENTIAL_ENERGY: 0.0,
            SPIN_TORQUES: cp.zeros_like(state.local.r),
        }


def gas_state():
    return State().from_atoms(Atoms(
        "He2", positions=[[1, 1, 1], [4, 4, 4]], cell=np.eye(3) * 8, pbc=True,
    ))


def cold_gas(ensemble=MTTKNPT, *, state=None, initializers=()):
    if state is None:
        state = gas_state()
        if ensemble is SpinMTTKNPT:
            state.register_extension(SpinExtension(cp.asarray([[0., 0., 1.], [0., 1., 0.]])))
    context = SimulationContext(300.0, TargetStress(dict.fromkeys("xyz", 1.0), unit="GPa"))
    evaluator = ForceEvaluator.from_model(FreeParticles())
    return Simulation(state, context, 0.0005, initializers,
                      ensemble(0.1, BarostatConfig.iso(0.1), evaluator))


def swap_box_rows(state):
    state.box[:] = state.box[[1, 0, 2], :]


def snapshot(sim):
    state = sim.state
    return {
        "clock": (sim.step_count, sim.time),
        "particles": {name: cp.asnumpy(attrgetter(name)(state)) for name in ("local.r", "local.p", "local.m", "box")},
        "extensions": {name: copy_payload(vars(ext)) for name, ext in state.iter_extensions()},
    }


class UnexpectedInitializer:
    def initialize(self, state, conditions):
        pytest.fail("The initializer ran on an inadmissible MTK cell")


def test_positive_external_pressure_contracts_a_right_handed_cold_gas():
    sim = cold_gas()
    initial_volume = float(cp.linalg.det(sim.state.box))
    assert initial_volume == pytest.approx(512)
    sim.run(1)
    assert sim.step_count == 1
    assert 0 < float(cp.linalg.det(sim.state.box)) < initial_volume
    assert bool(cp.all(cp.diag(sim.state.box) < 8.0))
    cp.testing.assert_array_equal(sim.state.local.p, cp.zeros_like(sim.state.local.p))


@pytest.mark.parametrize("ensemble", [VelocityVerlet, NVTNoseHoover])
def test_fixed_box_dynamics_preserves_the_left_handed_free_gas_cell(ensemble):
    state = gas_state()
    swap_box_rows(state)
    box = state.box.copy()
    evaluator = ForceEvaluator.from_model(FreeParticles())
    fixed = ensemble(evaluator) if ensemble is VelocityVerlet else ensemble(0.1, evaluator)
    sim = Simulation(state, SimulationContext(300.0), 0.0005, [], fixed)
    sim.run(1)
    assert sim.step_count == 1
    cp.testing.assert_array_equal(sim.state.box, box)


@pytest.mark.parametrize("ensemble", [MTTKNPT, SpinMTTKNPT])
@pytest.mark.parametrize("entry,args", [("initialize", ()), ("run", (1,)), ("step", ())],
                         ids=["initialize", "run", "step"])
def test_left_handed_cell_rejected_before_initializers_and_piston(ensemble, entry, args):
    sim = cold_gas(ensemble, initializers=[UnexpectedInitializer()])
    swap_box_rows(sim.state)
    assert float(sim.state.volume) == pytest.approx(512)
    assert float(cp.linalg.det(sim.state.box)) == pytest.approx(-512)
    before = snapshot(sim)
    with pytest.raises(ValueError, match="right-handed"):
        getattr(sim, entry)(*args)
    np.testing.assert_equal(snapshot(sim), before)


@pytest.mark.parametrize("diagonal", [(8., 8., 0.), (8., np.nan, 8.), (1e110,) * 3],
                         ids=["singular", "nan", "det-overflow"])
def test_zero_and_nonfinite_determinants_rejected_before_initialization(diagonal):
    sim = cold_gas(initializers=[UnexpectedInitializer()])
    sim.state.box[:] = cp.diag(cp.asarray(diagonal))
    before = snapshot(sim)
    with pytest.raises(ValueError, match="right-handed"):
        sim.run(1)
    np.testing.assert_equal(snapshot(sim), before)


def assert_external_cell_swap_rejected(sim, direct_step):
    sim.run(1)
    swap_box_rows(sim.state)
    before = snapshot(sim)
    with pytest.raises(ValueError, match="right-handed"):
        if direct_step:
            sim.step()
        else:
            sim.run(1)
    np.testing.assert_equal(snapshot(sim), before)


@pytest.mark.parametrize("prepared", [False, True], ids=["generic", "auto"])
@pytest.mark.parametrize("direct_step", [False, True], ids=["run", "step"])
def test_in_place_row_swap_on_a_running_piston(prepared, direct_step):
    sim = cold_gas()
    if prepared:
        sim.prepare()
    assert_external_cell_swap_rejected(sim, direct_step)


def test_copied_piston_does_not_certify_a_new_drivers_cell():
    original = cold_gas()
    original.run(1)
    copied = cold_gas(state=original.state.copy(), initializers=[UnexpectedInitializer()])
    assert copied.state.has_extension("mttk_barostat")
    swap_box_rows(copied.state)
    before = snapshot(copied)
    with pytest.raises(ValueError, match="right-handed"):
        copied.run(1)
    np.testing.assert_equal(snapshot(copied), before)


@pytest.mark.parametrize("prepared", [False, True], ids=["generic", "auto"])
def test_one_cell_check_per_public_entry(monkeypatch, prepared):
    from pydyn.dynamics.ensembles import barostat

    validate = barostat.validate_mtk_cell
    calls = 0

    def counted(box):
        nonlocal calls
        calls += 1
        return validate(box)

    monkeypatch.setattr(barostat, "validate_mtk_cell", counted)
    sim = cold_gas()
    observed = []
    sim.attach(lambda driver: observed.append(driver.step_count))
    if prepared:
        sim.prepare()
        assert calls == 1
        calls = 0

    sim.run(3)
    assert calls == 1
    assert observed == [1, 2, 3]
    sim.step()
    assert calls == 2
