"""Physical cache validity, independent of integration trajectories."""
from types import SimpleNamespace

import cupy as cp
import pytest

from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


class CountingForceModel(ForceModel):
    implemented_properties = [FORCES, POTENTIAL_ENERGY, VIRIAL]
    cache_state_fields = frozenset(('r', 'box', 'atomic_number', 'pbc'))
    cache_context_fields = frozenset()
    geometry_only = True

    def __init__(self):
        super().__init__()
        self.calls = []
        self.stiffness = 1.0

    def cache_parameter_key(self):
        return (self.stiffness,)

    def compute(self, state, context, properties=None):
        props, needed = self.begin_compute(state, context, properties)
        if not needed:
            return
        self.calls.append(frozenset(props))
        values = {
            FORCES: -self.stiffness * state.local.r.copy(),
            POTENTIAL_ENERGY: 0.5 * self.stiffness * cp.sum(state.local.r ** 2),
            VIRIAL: -self.stiffness * (state.local.r.T @ state.local.r),
        }
        self.results.update({p: values[p] for p in props})


@pytest.mark.parametrize('field', ['r', 'box'])
def test_tiny_geometry_changes_recompute(mock_state, field):
    model = CountingForceModel()
    model.compute(mock_state, None, [FORCES])
    array = mock_state.local.r if field == "r" else mock_state.box
    array.flat[0] += 1e-12
    model.compute(mock_state, None, [FORCES])
    assert len(model.calls) == 2


def test_parameters_and_context_are_cache_inputs(mock_state):
    model = CountingForceModel()
    model.cache_context_fields = frozenset(('target_temp',))
    context = SimpleNamespace(target_temp=300.0)
    model.compute(mock_state, context, [FORCES])
    model.stiffness = 2.0
    model.compute(mock_state, context, [FORCES])
    cp.testing.assert_array_equal(model.results[FORCES], -2 * mock_state.local.r)
    context.target_temp = 301.0
    model.compute(mock_state, context, [FORCES])
    assert len(model.calls) == 3


def test_unrelated_momenta_and_partial_properties(mock_state):
    model = CountingForceModel()
    model.compute(mock_state, None, [FORCES])
    mock_state.local.p += 1
    model.compute(mock_state, None, [FORCES])
    assert len(model.calls) == 1
    model.compute(mock_state, None, [POTENTIAL_ENERGY])
    model.compute(mock_state, None, [FORCES, POTENTIAL_ENERGY])
    assert len(model.calls) == 2


def test_undeclared_provider_does_not_assume_context_independence(mock_state):
    model = CountingForceModel()
    model.cache_context_fields = None
    model.compute(mock_state, None, [FORCES])
    model.compute(mock_state, None, [FORCES])
    assert len(model.calls) == 2


def test_failed_provider_does_not_leave_partial_results(mock_state):
    class Broken(CountingForceModel):
        def compute(self, state, context, properties=None):
            super().compute(state, context, properties)
            raise ValueError('failed after producing output')
    model = Broken()
    evaluator = ForceEvaluator.from_model(model)
    with pytest.raises(ValueError, match='failed after'):
        evaluator.compute(mock_state, None, [FORCES])
    assert not model.results


@pytest.mark.parametrize('release_fails', [False, True])
def test_partial_invalidation_continues_after_cache_match_failure(mock_state, release_fails):
    release_error = ConnectionError('force release failed')
    key_error = ConnectionError('energy parameter unavailable')
    offline = False
    notified = []

    class Provider(CountingForceModel):
        def cache_parameter_key(self):
            if offline and self is energy:
                raise key_error
            return super().cache_parameter_key()

        def invalidate_results(self):
            if offline:
                notified.append(self)
                if self is force and release_fails:
                    raise release_error
            super().invalidate_results()

    force, energy, virial = Provider(), Provider(), Provider()
    evaluator = ForceEvaluator(ForceRegistry(
        {POTENTIAL_ENERGY: energy, VIRIAL: virial}, default_model=force
    ))
    evaluator.compute(mock_state, None, [FORCES, POTENTIAL_ENERGY, VIRIAL])
    mock_state.local.r[1, 0] += 0.02
    offline = True
    with pytest.raises(ConnectionError) as caught:
        evaluator.invalidate({'local.r'}, state=mock_state, context=None)

    assert caught.value is (release_error if release_fails else key_error)
    assert notified == [force, energy, virial]
    assert not evaluator.results and all(not model.results for model in notified)


@pytest.mark.parametrize('changed, dependencies, expected', [
    (None, {'r'}, True), (set(), None, False), ({'p'}, {'r'}, False),
    ({'spin.vector'}, {'spin.spins'}, True), ({'spin.momenta'}, {'spin.spins'}, False),
    ({'spin'}, {'spin.spins'}, True), ({'unknown'}, {'r'}, True),
])
def test_field_domains(changed, dependencies, expected):
    from pydyn.forces.cache import fields_intersect
    assert fields_intersect(changed, dependencies) is expected


def test_landau_parameter_change_recomputes_energy(mock_state):
    from pydyn.state import CanonicalSpinExtension
    from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
    from pydyn.forces.properties import MAGNETIC_ENERGY
    mock_state.register_extension(CanonicalSpinExtension(cp.ones((3, 3)), inertias=1.0))
    model = LandauHeisenbergForceModel(a=1.0)
    model.compute(mock_state, None, [MAGNETIC_ENERGY])
    assert float(model.results[MAGNETIC_ENERGY]) == 4.5
    model.a = 2.0
    model.compute(mock_state, None, [MAGNETIC_ENERGY])
    assert float(model.results[MAGNETIC_ENERGY]) == 9.0


@pytest.mark.parametrize('field', ['atomic_number', 'pbc'])
def test_species_and_periodicity_changes_recompute(mock_state, field):
    model = CountingForceModel()
    model.compute(mock_state, None, [FORCES])
    if field == 'pbc':
        mock_state.pbc[0] = ~mock_state.pbc[0]
    else:
        mock_state.local.atomic_number[0] += 1
    model.compute(mock_state, None, [FORCES])
    assert len(model.calls) == 2


def test_extension_type_is_part_of_exact_key(mock_state):
    class A:
        descriptor = 'spin'
        spins = cp.ones((mock_state.local.n_owned, 3))
    class B(A):
        pass
    model = CountingForceModel()
    model.cache_state_fields = frozenset(('spin.spins',))
    mock_state.register_extension(A())
    model.compute(mock_state, None, [FORCES])
    mock_state.register_extension(B())
    model.compute(mock_state, None, [FORCES])
    assert len(model.calls) == 2


def test_emt_exact_invalidation_reaches_ase_cache(monkeypatch):
    from ase import Atoms
    from pydyn.state import State
    from pydyn.forces.emt_force import EMTForceModel
    state = State().from_atoms(Atoms('Cu2', positions=[[0., 0., 0.], [2.5, 0., 0.]],
                                    cell=[10., 10., 10.], pbc=True))
    model = EMTForceModel()
    calls = []
    calculate = model.calculator.calculate
    def recording(*args, **kwargs):
        calls.append(None)
        return calculate(*args, **kwargs)
    monkeypatch.setattr(model.calculator, 'calculate', recording)
    model.compute(state, None, [FORCES])
    state.local.r[0, 1] += 1e-16  # below ASE's default state-comparison tolerance
    model.compute(state, None, [FORCES])
    assert len(calls) == 2
    model.compute(state, None, [POTENTIAL_ENERGY])
    assert len(calls) == 2  # same-input missing properties reuse ASE outputs
    model.calculator.set(asap_cutoff=True)
    model.compute(state, None, [FORCES])
    assert len(calls) == 3
    ForceEvaluator.from_model(model).compute_fresh(state, None, [FORCES])
    assert len(calls) == 4
