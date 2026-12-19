"""Select the trajectory layout before startup or restore."""

import cupy as cp
import pytest
from ase.build import bulk

from pydyn import SimulationContext, State
from pydyn.dynamics import MaxwellBoltzmannDistribution, Simulation, VelocityVerlet
from pydyn.forces import EMTForceModel, ForceEvaluator
from pydyn.mc import MonteCarlo
from pydyn.minimize import AtomDOF, FIRE, Minimization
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
