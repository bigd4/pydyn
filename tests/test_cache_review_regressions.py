"""Regressions for unconditional invalidation and list-valued cache inputs."""
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest

from pydyn.context import SimulationContext
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.properties import POTENTIAL_ENERGY
from pydyn.dynamics.driver import Simulation


class ParameterEnergy(ForceModel):
    implemented_properties = [POTENTIAL_ENERGY]
    cache_state_fields = frozenset()
    cache_context_fields = frozenset()

    def __init__(self):
        super().__init__()
        self.parameter = 1.0
        self.calls = 0

    def compute(self, state, context, properties=None):
        _, needed = self.begin_compute(state, context, properties)
        if needed:
            self.calls += 1
            self.results[POTENTIAL_ENERGY] = self.parameter


@pytest.mark.parametrize('fields, expected', [
    (None, 2.0), ({'unrecognized'}, 2.0), (set(), 1.0), ({'r'}, 1.0),
])
def test_simulation_invalidation_with_no_state_dependencies(fields, expected):
    state = SimpleNamespace(N=1)
    model = ParameterEnergy()
    evaluator = ForceEvaluator.from_model(model)
    sim = Simulation(state=state,
                     ensemble=SimpleNamespace(force_evaluator=evaluator, op_list=()),
                     context=SimulationContext(), initializer=[], dt=0.001)
    assert evaluator.compute(state, None)[POTENTIAL_ENERGY] == 1.0
    # Parameters outside the key rely on the public full-invalidation escape hatch.
    model.parameter = 2.0
    sim.invalidate_caches(fields)
    assert evaluator.compute(state, None)[POTENTIAL_ENERGY] == expected
    assert model.calls == (2 if expected == 2.0 else 1)


@pytest.mark.parametrize('location', ['state', 'context', 'parameters'])
def test_list_inputs_reuse_results_and_detect_nested_mutations(location):
    payload = [{'weights': [cp.array([1., 2.]), np.array([3., 4.])]}, (0,)]
    state = SimpleNamespace(N=1, r=payload)
    context = SimpleNamespace(coefficients=payload)

    class ListEnergy(ParameterEnergy):
        cache_state_fields = frozenset(('r',)) if location == 'state' else frozenset()
        cache_context_fields = frozenset(('coefficients',)) if location == 'context' else frozenset()

        def cache_parameter_key(self):
            return payload if location == 'parameters' else ()

        def compute(self, state, context, properties=None):
            self.parameter = sum(float(array.sum()) for array in payload[0]['weights'])
            super().compute(state, context, properties)

    model = ListEnergy()
    evaluator = ForceEvaluator.from_model(model)
    assert evaluator.compute(state, context)[POTENTIAL_ENERGY] == 10.0
    assert evaluator.compute(state, context)[POTENTIAL_ENERGY] == 10.0
    assert model.calls == 1

    # Mutating either GPU or host arrays must not also mutate the saved snapshot.
    for index, expected in enumerate((11.0, 12.0)):
        payload[0]['weights'][index][0] += 1.0
        assert evaluator.compute(state, context)[POTENTIAL_ENERGY] == expected
        assert model.calls == index + 2
    # A list length change is also a new input, even with identical energy.
    payload.append('metadata')
    evaluator.compute(state, context)
    assert model.calls == 4
