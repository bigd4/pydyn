"""Minimization architecture tests.
最小化模块架构测试。
"""

import cupy as cp
import pytest

from pydyn.minimize import AtomDOF, CellDOF, CompositeDOF, FIRE, Minimization, SpinDOF
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.properties import FORCES, SPIN_TORQUES, VIRIAL
from pydyn.state import SpinExtension


class PositionForceModel(ForceModel):
    """Force model that returns the current adapter position as force."""

    implemented_properties = [FORCES]

    def compute(self, state, context, properties=None):
        self.results[FORCES] = state.x.copy()


class ScalarState:
    """Minimal state object for driver/optimizer protocol tests."""

    def __init__(self, value):
        self.x = cp.asarray([value], dtype=cp.float64)

    def copy(self):
        return ScalarState(float(self.x[0]))

    def configure_same_as(self, other):
        return other is not None and bool(cp.allclose(self.x, other.x))


class ScalarAdapter:
    """Single-DOF adapter exposing ScalarState.x."""

    required_properties = [FORCES]

    def __init__(self, state):
        self.state = state

    def get_x(self):
        return self.state.x.copy()

    def set_x(self, x):
        self.state.x = x.copy()

    def project_forces(self, results):
        return results[FORCES].copy()

    def n_dof(self):
        return 1


class SpinTorqueAdapter(ScalarAdapter):
    """Adapter that requires spin_torques for validation tests."""

    required_properties = [SPIN_TORQUES]


class JumpOptimizer:
    """Optimizer that jumps to a high-force point."""

    def __init__(self):
        self.seen_forces = None

    def update(self, x, forces):
        self.seen_forces = forces.copy()
        return cp.asarray([10.0], dtype=cp.float64)


def force_evaluator(model):
    return ForceEvaluator.from_model(model)


def test_composite_dof_rejects_mixed_states(mock_state):
    other_state = mock_state.copy()

    with pytest.raises(ValueError, match="same state"):
        CompositeDOF(mock_state, [AtomDOF(mock_state), AtomDOF(other_state)])


def test_minimization_convergence_uses_updated_position_forces():
    state = ScalarState(2.0)
    adapter = ScalarAdapter(state)
    optimizer = JumpOptimizer()
    driver = Minimization(
        adapter, optimizer, force_evaluator(PositionForceModel()), context=None
    )

    steps = driver.run(max_steps=1, fmax=1.0)

    assert steps == 1
    assert not driver.converged
    assert bool(cp.allclose(driver.current_forces, cp.asarray([10.0])))


def test_minimization_rejects_missing_force_property():
    state = ScalarState(2.0)
    adapter = SpinTorqueAdapter(state)
    optimizer = JumpOptimizer()

    with pytest.raises(ValueError, match="spin_torques"):
        Minimization(
            adapter, optimizer, force_evaluator(PositionForceModel()), context=None
        )


def test_minimization_accepts_function_observer():
    state = ScalarState(2.0)
    adapter = ScalarAdapter(state)
    optimizer = JumpOptimizer()
    calls = []

    def observer(mini):
        calls.append(mini.step_count)

    driver = Minimization(
        adapter,
        optimizer,
        force_evaluator(PositionForceModel()),
        context=None,
        observers=[observer],
    )

    driver.run(max_steps=1, fmax=1.0)

    assert calls == [1]


def test_fire_update_is_independent_of_force_model(mock_state_with_momentum):
    adapter = AtomDOF(mock_state_with_momentum)
    optimizer = FIRE(dt_start=0.01)
    x = adapter.get_x().copy()
    forces = cp.ones_like(x)

    x_next = optimizer.update(x, forces)

    assert x_next.shape == x.shape
    assert not bool(cp.allclose(x_next, x))


def test_composite_dof_follows_replaced_atom_and_spin_inputs(mock_state):
    """Prepare a joint relaxation, then replace the initial geometry and spins.
    配置联合弛豫后，更换初始几何和自旋，验证读写顺序和力的投影。
    """
    state = mock_state
    original = SpinExtension(cp.eye(3))
    state.register_extension(original)
    adapter = CompositeDOF(state, [AtomDOF(state), CellDOF(state), SpinDOF(state)])
    history = adapter.get_x().copy()
    state.local.r = state.local.r + 0.1
    state.register_extension(SpinExtension(cp.roll(cp.eye(3), 1, axis=0)))

    n = 3 * state.local.n_owned
    assert adapter.n_dof() == 2 * n + 9
    coords = adapter.get_x()
    cp.testing.assert_array_equal(coords[:n], history[:n] + 0.1)
    cp.testing.assert_array_equal(coords[n:n+9], state.box.ravel())
    cp.testing.assert_array_equal(coords[n+9:], state.spin.vector.ravel())

    projected = adapter.project_forces({
        FORCES: cp.ones_like(state.local.r),
        VIRIAL: state.box.T.copy(),
        SPIN_TORQUES: cp.ones_like(state.spin.vector),
    })
    cp.testing.assert_allclose(projected[:n], 1.0)
    cp.testing.assert_allclose(projected[n:n+9], cp.eye(3).ravel())
    cp.testing.assert_allclose(projected[n+9:], (1.0 - state.spin.vector).ravel())

    coords[:n] += 0.2
    coords[n:n+9] *= 1.01
    coords[n+9:] *= -2.0
    adapter.set_x(coords)
    cp.testing.assert_array_equal(state.local.r.ravel(), coords[:n])
    cp.testing.assert_array_equal(state.box.ravel(), coords[n:n+9])
    cp.testing.assert_array_equal(state.spin.vector.ravel(), coords[n+9:] / 2.0)
    cp.testing.assert_array_equal(original.vector, cp.eye(3))
