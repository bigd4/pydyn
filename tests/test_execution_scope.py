"""Scope selection and ordinary component mismatches before trajectory writes."""

from unittest.mock import patch

import cupy as cp
import pytest
from ase.build import bulk

from pydyn import SimulationContext, State
from pydyn.constraints import RemoveCOMMomentum
from pydyn.dynamics import MaxwellBoltzmannDistribution, Simulation, SimulationHook, VelocityVerlet
from pydyn.forces import EMTForceModel, ForceEvaluator, LinearCombinationForceModel
from pydyn.mc import MonteCarlo
from pydyn.minimize import AtomDOF, FIRE, Minimization
from tests.checkpoint_workers.boundaries import MomentumAdjustment
from tests.test_mc_driver import RecordingSampler


def copper():
    atoms = bulk("Cu", "fcc", a=3.70, cubic=True)
    atoms.positions[0, 0] += 0.08
    return State().from_atoms(atoms)


def driver(kind, state, **kwargs):
    context = SimulationContext(target_temp=300)
    if kind == "mc":
        return MonteCarlo(state, context, RecordingSampler(), **kwargs)
    evaluator = ForceEvaluator.from_model(EMTForceModel())
    if kind == "fire":
        return Minimization(AtomDOF(state), FIRE(), evaluator, context, **kwargs)
    return Simulation(state, context, 0.0005, [MaxwellBoltzmannDistribution()],
                      VelocityVerlet(evaluator), **kwargs)


def test_checkpoint_base_preserves_no_argument_construction():
    from pydyn._driver_checkpoint import CheckpointDriver

    assert CheckpointDriver().execution_scope == "single_gpu"
    with pytest.raises(ValueError, match="execution_scope"):
        CheckpointDriver(execution_scope=None)


@pytest.mark.parametrize("kind", ["md", "mc", "fire"])
@pytest.mark.parametrize("scope", ["partitioned", "auto", None])
def test_invalid_layout_is_never_a_backend_fallback(kind, scope):
    state = copper()
    before = state.local.r.copy(), state.local.p.copy()
    with pytest.raises(ValueError, match="execution_scope.*single_gpu"):
        driver(kind, state, execution_scope=scope)
    cp.testing.assert_array_equal(state.local.r, before[0])
    cp.testing.assert_array_equal(state.local.p, before[1])


class DistributedOutput:
    supported_execution_scopes = ("partitioned",)

    def __call__(self, driver):
        raise AssertionError("a partitioned writer must not run on a single GPU")


@pytest.mark.parametrize("kind", ["md", "mc", "fire"])
@pytest.mark.parametrize("entry", ["run", "step"])
def test_incompatible_observer_precedes_initialization_or_first_update(kind, entry):
    state = copper()
    before = state.local.r.copy(), state.local.p.copy()
    sim = driver(kind, state, observers=[DistributedOutput()])
    assert sim.execution_scope == "single_gpu"
    with pytest.raises(ValueError, match="DistributedOutput.*single_gpu"):
        if entry == "step":
            sim.step()
        else:
            sim.run(1)
    assert sim.step_count == 0
    if kind == "mc":
        assert sim.sampler.initialize_calls == sim.attempt_count == 0
    cp.testing.assert_array_equal(state.local.r, before[0])
    cp.testing.assert_array_equal(state.local.p, before[1])


@pytest.mark.parametrize("route", ["initializer", "constraint", "hook", "model"])
def test_device_request_checks_all_owners_before_velocity_draws(route):
    class CollectiveInitializer(MaxwellBoltzmannDistribution):
        supported_execution_scopes = ("partitioned",)

    class CollectiveCOM(RemoveCOMMomentum):
        supported_execution_scopes = ("partitioned",)

    class CollectiveHook(SimulationHook):
        supported_execution_scopes = ("partitioned",)

    class CollectiveModel(EMTForceModel):
        supported_execution_scopes = ("partitioned",)

    sim = driver("md", copper())
    if route == "initializer":
        sim.initializer.append(CollectiveInitializer())
    elif route == "constraint":
        sim.context.constraints.append(CollectiveCOM())
    elif route == "hook":
        sim.hooks.append(CollectiveHook())
    else:
        model = LinearCombinationForceModel({"physical": CollectiveModel()})
        sim.ensemble = VelocityVerlet(ForceEvaluator.from_model(model))
    with patch.object(cp.random, "standard_normal", wraps=cp.random.standard_normal) as draws:
        with pytest.raises(ValueError, match="Collective.*single_gpu"):
            sim.prepare(backend="device")
        draws.assert_not_called()
    assert sim.step_count == sim.time == 0
    assert sim.conditions is None


def test_custom_context_checks_resolved_constraints_before_initialization():
    from dataclasses import replace

    class DistributedCOM(RemoveCOMMomentum):
        supported_execution_scopes = ("partitioned",)

    class ProjectCOM(SimulationContext):
        def resolve(self, *, step, time):
            current = super().resolve(step=step, time=time)
            return replace(current, constraints=(DistributedCOM(),))

    sim = driver("md", copper())
    sim.context = ProjectCOM(target_temp=300)
    before = sim.state.local.p.copy()
    with pytest.raises(ValueError, match="DistributedCOM.*single_gpu"):
        sim.initialize()
    cp.testing.assert_array_equal(sim.state.local.p, before)
    assert sim.time == sim.step_count == 0


def test_late_registration_checks_callback_before_attaching():
    sim = driver("md", copper())
    sim.run(1)
    with pytest.raises(ValueError, match="DistributedOutput.*single_gpu"):
        sim.attach(DistributedOutput())
    assert not sim.observers
    sim.step()
    assert sim.step_count == 2


def test_restore_checks_configured_callback_before_loading_state_or_history(tmp_path):
    class Adjustment(MomentumAdjustment):
        def __init__(self, scope):
            super().__init__()
            self.supported_execution_scopes = (scope,)

    path = tmp_path / "driver.npz"
    source = driver("md", copper(), observers=[Adjustment("single_gpu")])
    source.step()
    source.save_checkpoint(path)

    incompatible = Adjustment("partitioned")
    target = driver("md", copper(), observers=[incompatible])
    original = target.state.local.r.copy(), target.state.local.p.copy()
    with pytest.raises(ValueError, match="Adjustment.*single_gpu"):
        target.restore_checkpoint(path)
    assert target.step_count == target.time == incompatible.loads == 0
    cp.testing.assert_array_equal(target.state.local.r, original[0])
    cp.testing.assert_array_equal(target.state.local.p, original[1])

    compatible = Adjustment("single_gpu")
    target.observers[:] = [compatible]
    target.restore_checkpoint(path)
    assert target.step_count == compatible.calls == compatible.loads == 1
    cp.testing.assert_array_equal(target.state.local.p, source.state.local.p)
