"""A provider's scratch may be reused before the evaluator returns."""

import cupy as cp
import pytest

from pydyn.forces import (
    FORCES, MAGNETIC_ENERGY, POTENTIAL_ENERGY,
    ForceEvaluator, ForceRegistry, LinearCombinationForceModel,
)
from tests.test_provider_identity import HarmonicModel


class BorrowingSpring:
    """Pack only requested outputs, starting at the same address each call."""

    __hash__ = None

    def __init__(self, workspace):
        self.workspace = workspace
        self.results = {}
        self.calls = []

    def compute(self, state, context, properties=None):
        self._evaluate(state.local.r, properties, fresh=False)

    def compute_fresh(self, state, context, properties=None):
        self._evaluate(state.local.r, properties, fresh=True)

    def _evaluate(self, r, properties, fresh):
        requested = properties or (FORCES, POTENTIAL_ENERGY)
        self.calls.append((fresh, tuple(requested)))
        self.results = {}
        start = 0
        if FORCES in requested:
            f = self.workspace[:r.size].reshape(r.shape)
            f[...] = -r
            self.results[FORCES] = f
            start = r.size
        if POTENTIAL_ENERGY in requested or MAGNETIC_ENERGY in requested:
            energy = self.workspace[start:start + 1].reshape(())
            energy[...] = 0.5 * cp.sum(r**2)
            # A spin model can expose the same energy under both keys.
            self.results[POTENTIAL_ENERGY] = self.results[MAGNETIC_ENERGY] = energy


@pytest.mark.parametrize("properties", [(FORCES, POTENTIAL_ENERGY), (POTENTIAL_ENERGY, FORCES)])
def test_force_and_shifted_energy_share_a_spring(mock_state, properties):
    r = mock_state.local.r
    spring = BorrowingSpring(cp.empty(r.size + 1))
    shifted = LinearCombinationForceModel({
        "spring": spring, "shift": HarmonicModel(0.0, offset=0.375),
    })
    evaluator = ForceEvaluator(ForceRegistry({POTENTIAL_ENERGY: shifted}, default_model=spring))

    for fresh in (False, True):
        if fresh:
            r[0, 0] += 0.25
        method = evaluator.compute_fresh if fresh else evaluator.compute
        packet = method(mock_state, None, list(properties))
        assert tuple(packet) == properties
        cp.testing.assert_array_equal(packet[FORCES], -r)
        cp.testing.assert_array_equal(packet[POTENTIAL_ENERGY], 0.5 * cp.sum(r**2) + 0.375)
        assert spring.calls[-2:] == [(fresh, (prop,)) for prop in properties]
        last = properties[-1]
        assert packet[last] is evaluator.registry.model_for(last).results[last]
    assert len(spring.calls) == 4


def test_separate_providers_reuse_one_workspace(mock_state):
    r = mock_state.local.r
    work = cp.empty(r.size + 1, dtype=cp.float32)
    force = BorrowingSpring(work)
    energy = BorrowingSpring(work)
    evaluator = ForceEvaluator(ForceRegistry({FORCES: force}, default_model=energy))

    packet = evaluator.compute(mock_state, None, [FORCES])
    assert packet[FORCES] is force.results[FORCES]
    packet = evaluator.compute(mock_state, None, [POTENTIAL_ENERGY, MAGNETIC_ENERGY, FORCES])
    assert packet[POTENTIAL_ENERGY] is packet[MAGNETIC_ENERGY]
    assert packet[POTENTIAL_ENERGY].dtype == cp.float32
    cp.testing.assert_array_equal(packet[POTENTIAL_ENERGY], 0.5 * cp.sum(r**2))
    assert packet[FORCES] is force.results[FORCES]
    assert len(energy.calls) == 1 and len(force.calls) == 2


def test_backend_disconnect_during_second_group(mock_state):
    class RemoteEnergy:
        connected = True

        def compute(self, state, context, properties=None):
            if not self.connected:
                raise ConnectionError("energy service unavailable")
            self.results = {POTENTIAL_ENERGY: 0.5 * cp.sum(state.local.r**2)}

        def invalidate_results(self):
            self.results.clear()
            if not self.connected:
                raise BrokenPipeError("could not release remote result")

    service = RemoteEnergy()
    force = BorrowingSpring(cp.empty(mock_state.local.r.size + 1))
    evaluator = ForceEvaluator(ForceRegistry({FORCES: force, POTENTIAL_ENERGY: service}))
    props = [FORCES, POTENTIAL_ENERGY]
    evaluator.compute(mock_state, None, props)
    service.connected = False
    mock_state.local.r[0, 0] += 0.25
    with pytest.raises(ConnectionError, match="energy service unavailable") as failure:
        evaluator.compute(mock_state, None, props)
    assert isinstance(failure.value.__cause__, BrokenPipeError)
    assert not evaluator.results
    service.connected = True
    packet = evaluator.compute(mock_state, None, props)
    r = mock_state.local.r
    cp.testing.assert_array_equal(packet[FORCES], -r)
    cp.testing.assert_array_equal(packet[POTENTIAL_ENERGY], 0.5 * cp.sum(r**2))
