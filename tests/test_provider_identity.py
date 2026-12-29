"""Check equal providers in ordinary, fresh, prepared, spin and MC requests.
An unintended merge can change the energy and skip an invalidation. Check
numerical values and per-instance calls independently at each input change.
验证普通、fresh、预备执行、自旋与 MC 请求对相等实例的区分。误合并会改变
能量或遗漏失效通知。在每次输入变化时分别核对数值与各实例的调用记录。
"""
from dataclasses import dataclass, field

import cupy as cp
import numpy as np
import pytest

from pydyn.constants import Constants
from pydyn.dynamics import Simulation
from pydyn.dynamics.ensembles.base import Ensemble, Operator, PositionOp
from pydyn.dynamics.ensembles.spin import SIBSpinOp
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry
from pydyn.forces.properties import FORCES, MAGNETIC_ENERGY, POTENTIAL_ENERGY, SPIN_TORQUES, VIRIAL
from pydyn.mc.energy import ForceEvaluatorEnergy
from pydyn.mc.proposal import ArrayPatch, PatchProposal
from pydyn.state import SpinExtension


@dataclass(unsafe_hash=True)
class HarmonicModel(ForceModel):
    """Compare the spring constants, independent of the energy zero."""

    stiffness: float = 1.0
    offset: float = field(default=0.0, compare=False)
    implemented_properties = (FORCES, POTENTIAL_ENERGY, VIRIAL)
    cache_state_fields = frozenset({"r"})
    cache_context_fields = frozenset()

    def __post_init__(self):
        super().__init__()
        self.calls = []
        self.invalidations = 0

    def cache_parameter_key(self):
        return self.stiffness, self.offset

    def invalidate_results(self):
        self.invalidations += 1
        super().invalidate_results()

    def compute(self, state, context, properties=None):
        requested, needed = self.begin_compute(state, context, properties)
        if not needed:
            return
        self.calls.append(tuple(requested))
        self.evaluate(state, requested)

    def evaluate(self, state, requested):
        if FORCES in requested:
            self.results[FORCES] = -self.stiffness * state.local.r
        if POTENTIAL_ENERGY in requested:
            self.results[POTENTIAL_ENERGY] = 0.5 * self.stiffness * cp.sum(state.local.r**2) + self.offset
        if VIRIAL in requested:
            self.results[VIRIAL] = -self.stiffness * (state.local.r.T @ state.local.r)


def split_routes(model_type=HarmonicModel):
    default = model_type()
    shifted = model_type(offset=3.0)
    assert default == shifted and default is not shifted
    registry = ForceRegistry(default_model=default)
    registry.register(VIRIAL, default)
    registry.register(POTENTIAL_ENERGY, shifted)
    return ForceEvaluator(registry), default, shifted


def check_properties(packet, coordinates):
    np.testing.assert_array_equal(cp.asnumpy(packet[FORCES]), -coordinates)
    np.testing.assert_array_equal(cp.asnumpy(packet[VIRIAL]), -coordinates.T @ coordinates)
    assert float(packet[POTENTIAL_ENERGY]) == 0.5 * np.sum(coordinates**2) + 3.0


@pytest.mark.parametrize("method", ["compute", "compute_fresh"])
def test_explicit_and_default_routes(mock_state, mock_context, method):
    evaluator, default, shifted = split_routes()
    for count in (1, 2):
        packet = getattr(evaluator, method)(
            mock_state, mock_context, [FORCES, POTENTIAL_ENERGY, VIRIAL]
        )
        check_properties(packet, mock_state.local.r.get())
        assert default.calls == [(FORCES, VIRIAL)] * count
        assert shifted.calls == [(POTENTIAL_ENERGY,)] * count
        mock_state.local.r[0, 0] += 0.25

    before = (default.invalidations, shifted.invalidations)
    evaluator.invalidate()
    assert (default.invalidations, shifted.invalidations) == (before[0] + 1, before[1] + 1)
    assert not default.results and not shifted.results and not evaluator.results


@dataclass
class MutableModel(HarmonicModel):
    """An ordinary mutable dataclass has no hash."""


class Read(Operator):
    planning_mode = "read_then_write"
    reads = ()
    modifies = ()

    def __init__(self, evaluator, *properties):
        self.force_evaluator = evaluator
        self.required_properties = properties
        self.values = []

    def apply(self, state, context, dt):
        results = self.force_evaluator.compute(state, context, list(self.required_properties))
        self.values.append({key: value.copy() for key, value in results.items()})


def simulation(state, context, prepared, *ops):
    ensemble = Ensemble()
    ensemble.op_list = [(op, 1.0) for op in ops]
    sim = Simulation(state, context, 1 / 1024, [], ensemble)
    if prepared:
        report = sim.prepare()
        assert "Generated fixed operator call sequence" in report["optimized"]
    return sim


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("model_type", [HarmonicModel, MutableModel])
def test_planned_reads_across_position_updates(mock_state, mock_context, model_type, prepared):
    evaluator, default, shifted = split_routes(model_type)
    first = Read(evaluator, FORCES, POTENTIAL_ENERGY)
    virial = Read(evaluator, VIRIAL)
    mock_state.local.p.fill(16)
    sim = simulation(mock_state, mock_context, prepared, first, virial, PositionOp(), first, virial)
    initial = mock_state.local.r.get()
    sim.run(1)
    for index, coordinates in enumerate((initial, initial + 16 * sim.dt)):
        assert set(first.values[index]) == {FORCES, POTENTIAL_ENERGY}
        check_properties({**first.values[index], **virial.values[index]}, coordinates)
    assert default.calls == [(FORCES, VIRIAL)] * 2
    assert shifted.calls == [(POTENTIAL_ENERGY,)] * 2

    # Re-registering an equal instance is still a structural change.
    evaluator.registry.register(POTENTIAL_ENERGY, default)
    if prepared:
        with pytest.raises(RuntimeError, match="prepare"):
            sim.run(1)
        assert sim.step_count == 1
        sim.prepare()
    sim.run(1)
    assert default.calls[-1] == (FORCES, POTENTIAL_ENERGY, VIRIAL)
    assert len(shifted.calls) == 2
    assert float(first.values[-1][POTENTIAL_ENERGY]) == 0.5 * np.sum((initial + 32 * sim.dt)**2)


class SpinLatticeModel(HarmonicModel):
    """Harmonic sites with a transverse field and easy-axis anisotropy."""

    implemented_properties = (*HarmonicModel.implemented_properties, MAGNETIC_ENERGY, SPIN_TORQUES)
    cache_state_fields = frozenset({"r", "spin.vector"})

    def evaluate(self, state, requested):
        super().evaluate(state, requested)
        spin = state.spin.vector
        if MAGNETIC_ENERGY in requested:
            self.results[MAGNETIC_ENERGY] = -0.01 * cp.sum(spin[:, 1] + 0.5 * spin[:, 0]**2)
        if SPIN_TORQUES in requested:
            field = cp.zeros_like(spin)
            field[:, 0] = 0.01 * spin[:, 0]
            field[:, 1] = 0.01
            self.results[SPIN_TORQUES] = field

    def delta_energy(self, state, proposal, context, property_name):
        patch, = proposal.patches
        if patch.array is not state.local.r:
            return None
        if property_name == MAGNETIC_ENERGY:
            return 0.0
        return 0.5 * self.stiffness * (patch.new_value**2 - patch.old_value**2)


@pytest.mark.parametrize("prepared", [False, True])
def test_spin_predictor_keeps_separate_reads(mock_state, mock_context, prepared):
    evaluator, default, shifted = split_routes(SpinLatticeModel)
    mock_state.register_extension(SpinExtension(cp.eye(3)))
    energies = Read(evaluator, MAGNETIC_ENERGY, POTENTIAL_ENERGY)
    sim = simulation(mock_state, mock_context, prepared,
                     energies, SIBSpinOp(evaluator, alpha_t=0.0), energies)
    sim.run(1)

    # Solve the implicit precession equation independently at both field inputs.
    def rotate(s, field_input):
        x, y = 0.01 * sim.dt * Constants.gamma / Constants.mu_B * np.array([field_input[0], 1.0])
        cross = np.array([[0, 0, y], [0, 0, -x], [-y, x, 0]]) / 2
        return np.linalg.solve(np.eye(3) - cross, (np.eye(3) + cross) @ s)

    initial = np.eye(3)
    final = np.array([rotate(s, (s + rotate(s, s)) / 2) for s in initial])
    np.testing.assert_allclose(mock_state.spin.vector.get(), final, rtol=1e-13, atol=1e-15)
    for packet, spins in zip(energies.values, (initial, final)):
        expected = -0.01 * np.sum(spins[:, 1] + 0.5 * spins[:, 0]**2)
        assert float(packet[MAGNETIC_ENERGY]) == pytest.approx(expected, abs=1e-15)
        assert float(packet[POTENTIAL_ENERGY]) == 4.0
    assert default.calls == [(MAGNETIC_ENERGY,), (SPIN_TORQUES,), (SPIN_TORQUES,), (MAGNETIC_ENERGY,)]
    assert shifted.calls == [(POTENTIAL_ENERGY,)] * 2


def test_mc_invalidation_and_local_delta_follow_owners(mock_state, mock_context):
    evaluator, default, shifted = split_routes(SpinLatticeModel)
    mock_state.register_extension(SpinExtension(cp.eye(3)))
    energy = ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY, POTENTIAL_ENERGY])
    assert energy.total_energy(mock_state, mock_context) == pytest.approx(4.0 - 0.015)
    before = (default.invalidations, shifted.invalidations)
    energy.invalidate()
    assert (default.invalidations, shifted.invalidations) == (before[0] + 1, before[1] + 1)
    assert not default.results and not shifted.results

    proposal = PatchProposal(mock_state, [
        ArrayPatch(mock_state.local.r, (0, 0), cp.asarray(0.0), cp.asarray(0.25))
    ])
    assert energy.delta_energy(mock_state, proposal, mock_context) is None
    evaluator.registry.register(POTENTIAL_ENERGY, default)
    assert energy.delta_energy(mock_state, proposal, mock_context) == pytest.approx(
        0.5 * 0.25**2, rel=1e-15, abs=0.0
    )
