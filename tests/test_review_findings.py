"""Regressions for verified public API findings in the September review."""

from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest
from ase import Atoms

from pydyn.context import SimulationContext
from pydyn.constants import Constants
from pydyn.constraints import RemoveCOMMomentum
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.dynamics.ensembles.spin_npt import SpinMTTKNPT
from pydyn.dynamics.initializer import MaxwellBoltzmannDistribution
from pydyn.dynamics.ensembles.nvt import BerendsenTemperatureOp
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry
from pydyn.forces.heisenberg_force import HeisenbergForceModel
from pydyn.forces.properties import FORCES, VIRIAL
from pydyn.observers import HistoryRecorder
from pydyn.state import SpinExtension, State


@pytest.mark.parametrize("temperature,error", [
    (0, ValueError), (-1, ValueError), (float("nan"), ValueError),
    (float("inf"), ValueError), (True, TypeError), ("300", TypeError),
])
@pytest.mark.parametrize("from_context", [False, True])
def test_maxwell_rejects_invalid_temperature_before_mutation(
    mock_state, temperature, error, from_context
):
    before = mock_state.local.p.copy()
    initializer = MaxwellBoltzmannDistribution(
        None if from_context else temperature
    )
    context = SimulationContext(target_temp=temperature if from_context else 300)
    with pytest.raises(error, match="target_temp"):
        initializer.initialize(mock_state, context)
    cp.testing.assert_array_equal(mock_state.local.p, before)


def test_maxwell_requires_temperature(mock_state):
    with pytest.raises(ValueError, match="target_temp"):
        MaxwellBoltzmannDistribution().initialize(mock_state, SimulationContext())


def test_maxwell_then_com_projection_has_unbiased_temperature(mock_state, monkeypatch):
    # A complete orthonormal set has the same second moment as isotropic draws.
    # This checks the ensemble average exactly without a flaky random tolerance.
    basis = cp.eye(3 * mock_state.local.n_owned).reshape(-1, mock_state.local.n_owned, 3)
    mock_state.local.m = cp.asarray([1.0, 2.0, 5.0])
    constraint = RemoveCOMMomentum()
    context = SimulationContext(target_temp=300.0, constraints=[constraint])
    temperatures = []
    for draw in basis:
        monkeypatch.setattr(cp.random, "standard_normal", lambda shape: draw.copy())
        MaxwellBoltzmannDistribution().initialize(mock_state, context)
        constraint.apply(mock_state, context)
        temperatures.append(context.get_temperature(mock_state))
    assert np.mean(temperatures) == pytest.approx(300.0)


@pytest.mark.parametrize("tau,error", [
    (0, ValueError), (-1, ValueError), (float("nan"), ValueError),
    (float("inf"), ValueError), (True, TypeError), ("0.1", TypeError),
])
def test_berendsen_rejects_invalid_relaxation_time(tau, error):
    with pytest.raises(error, match="t_tau"):
        BerendsenTemperatureOp(tau)


@pytest.mark.parametrize("temperature,error", [
    (0, ValueError), (-1, ValueError), (float("nan"), ValueError),
    (float("inf"), ValueError), (True, TypeError), (None, ValueError),
])
def test_berendsen_rejects_invalid_target_before_mutation(
    mock_state, temperature, error
):
    before = mock_state.local.p.copy()
    with pytest.raises(error, match="target_temp"):
        BerendsenTemperatureOp(0.1).apply(
            mock_state, SimulationContext(target_temp=temperature), 0.001
        )
    cp.testing.assert_array_equal(mock_state.local.p, before)


@pytest.mark.parametrize("ratio,dt,expected", [
    (0.01, 1.0, 0.9), (100.0, 1.0, 1.1),
    (0.5, 0.01, np.sqrt(0.95)), (1.0, 0.01, 1.0),
])
def test_berendsen_bounds_scale_before_sqrt(mock_state, ratio, dt, expected):
    mock_state.local.p[...] = 1.0
    context = SimulationContext()
    context.target_temp = context.get_temperature(mock_state) * ratio
    BerendsenTemperatureOp(0.1).apply(mock_state, context, dt)
    cp.testing.assert_allclose(mock_state.local.p, expected)


@pytest.mark.parametrize("name", [
    "local", "n_global", "box", "pbc", "copy", "volume", "_extensions", "__dict__",
])
def test_extension_name_collision_preserves_state(mock_state, name):
    before = getattr(mock_state, name)
    extension = SimpleNamespace(descriptor=name)
    with pytest.raises(ValueError, match="conflict|reserved"):
        mock_state.register_extension(extension)
    assert list(mock_state.iter_extensions()) == []
    after = getattr(mock_state, name)
    if name == "volume":
        cp.testing.assert_array_equal(after, before)
    else:
        assert after is before or after == before


@pytest.mark.parametrize("name", ["r", "p", "m", "atomic_number", "N"])
def test_extension_cannot_reintroduce_retired_atom_attributes(mock_state, name):
    extension = SimpleNamespace(descriptor=name)
    with pytest.raises(ValueError, match="conflict|reserved"):
        mock_state.register_extension(extension)
    assert list(mock_state.iter_extensions()) == []
    assert not hasattr(mock_state, name)


@pytest.mark.parametrize("name", [5, [], "", "  ", "_private"])
def test_invalid_extension_names_are_rejected(name):
    with pytest.raises(ValueError, match="name|descriptor"):
        State().register_extension(object(), name=name)


def test_registered_extension_can_be_replaced_and_removed():
    state = State()
    first, second = object(), object()
    state.register_extension(first, name="plugin")
    state.register_extension(second, name="plugin")
    assert state.plugin is second
    assert state.get_extension("plugin") is second
    state.remove_extension("plugin")
    assert not hasattr(state, "plugin")
    assert not state.has_extension("plugin")


@pytest.mark.parametrize("replace_existing", [False, True])
def test_failed_extension_assignment_preserves_registry(replace_existing):
    rejected = object()

    class RestrictedState(State):
        def __setattr__(self, name, value):
            if name == "plugin" and value is rejected:
                raise ValueError("plugin assignment rejected")
            super().__setattr__(name, value)

    state = RestrictedState()
    original = object()
    if replace_existing:
        state.register_extension(original, name="plugin")
    with pytest.raises(ValueError, match="assignment rejected"):
        state.register_extension(rejected, name="plugin")
    if replace_existing:
        assert state.plugin is original
        assert state.get_extension("plugin") is original
    else:
        assert not hasattr(state, "plugin")
        assert not state.has_extension("plugin")


@pytest.mark.parametrize("name", [
    "local", "n_global", "box", "pbc", "_extensions", "copy", "absent",
])
def test_removing_unregistered_extension_does_not_remove_core_state(mock_state, name):
    before = dict(vars(mock_state))
    mock_state.remove_extension(name)
    assert vars(mock_state).keys() == before.keys()
    for key, value in before.items():
        assert vars(mock_state)[key] is value


@pytest.mark.parametrize("handedness", [1, -1])
def test_volume_is_nonnegative_device_scalar(handedness):
    state = State(box=cp.diag(cp.asarray([2.0, 3.0, handedness * 4.0])))
    assert isinstance(state.volume, cp.ndarray)
    assert state.volume.shape == ()
    assert float(state.volume) == pytest.approx(24.0)


def test_force_registry_checks_inherited_declarations():
    class Parent(ForceModel):
        implemented_properties = [FORCES]

    class Middle(Parent):
        pass

    class Child(Middle):
        pass

    model = Child()
    registry = ForceRegistry.from_model(model)
    registry.validate_properties([FORCES])
    with pytest.raises(ValueError, match=VIRIAL):
        registry.validate_properties([VIRIAL])
    model.implemented_properties = [VIRIAL]
    registry.validate_properties([VIRIAL])
    with pytest.raises(ValueError, match=FORCES):
        registry.validate_properties([FORCES])


def test_force_registry_preserves_unknown_and_explicit_empty_declarations():
    class Undeclared(ForceModel):
        pass

    class Empty(ForceModel):
        implemented_properties = []

    class InheritsEmpty(Empty):
        pass

    ForceRegistry.from_model(Undeclared()).validate_properties([FORCES])
    with pytest.raises(ValueError, match=FORCES):
        ForceRegistry.from_model(InheritsEmpty()).validate_properties([FORCES])
    model = InheritsEmpty()
    model.implemented_properties = None
    ForceRegistry.from_model(model).validate_properties([FORCES])


@pytest.mark.parametrize("interval,error", [
    (0, ValueError), (-1, ValueError), (True, TypeError),
    (np.bool_(True), TypeError), (1.0, TypeError), ("2", TypeError),
])
def test_observer_rejects_invalid_interval(interval, error):
    with pytest.raises(error, match="interval"):
        HistoryRecorder({}, interval=interval)


def test_observer_accepts_numpy_integer_interval():
    recorder = HistoryRecorder({}, interval=np.int64(2))
    for step in range(1, 5):
        recorder(SimpleNamespace(step_count=step, time=0.0))
    assert [row["Step"] for row in recorder.records] == [2, 4]


def test_missing_spin_metadata_has_actionable_error():
    with pytest.raises(ValueError, match=r"info.*spin"):
        SpinExtension().from_atoms(Atoms("Fe"))


def test_magnetic_moment_is_normalized_by_total_magnitude():
    spin = SpinExtension(cp.asarray([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]))
    cp.testing.assert_allclose(spin.magnetic_moment, [0.4, 0.6, 0.0])


def test_nonmagnetic_state_has_zero_normalized_moment():
    spin = SpinExtension(cp.zeros((2, 3)))
    cp.testing.assert_array_equal(spin.magnetic_moment, cp.zeros(3))


@pytest.mark.parametrize("magnitude,J", [(1.0, 0.01), (2.5, 0.01), (2.5, 0.0)])
def test_spin_npt_temperature_matches_direction_hamiltonian(magnitude, J):
    state = State(
        r=cp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        extensions=[SpinExtension(magnitude * cp.asarray([
            [1.0, 0.0, 0.0], [0.5, np.sqrt(3) / 2, 0.0],
        ]))],
    )
    context = SimulationContext()
    evaluator = ForceEvaluator.from_model(HeisenbergForceModel(J=J, cutoff=2.0))
    ensemble = SpinMTTKNPT(0.1, BarostatConfig.iso(1.0), evaluator)
    # Two directions at 60 degrees: sum|n x B|²=1.5 J², sum(n.B)=J.
    expected = 0.75 * J / Constants.kB
    assert state.spin.get_spin_temperature(state, context, evaluator) == pytest.approx(expected)
    assert float(ensemble.get_spin_temperature(state, context)) == pytest.approx(expected)
