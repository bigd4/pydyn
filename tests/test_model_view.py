"""A Python periodic spring provider with distinct inputs and force destinations."""

import cupy as cp
import numpy as np
import pytest

from pydyn import SimulationContext, State
from pydyn.constants import Constants
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.forces import (
    FORCES, POTENTIAL_ENERGY, VIRIAL, ForceEvaluator, ForceModel, ModelInput, ResultScope,
)


def _state():
    return State(
        r=cp.array([[0.4, 0.2, 0.7], [1.4, 2.4, 2.6], [1.9, 0.3, 0.5], [0.7, 2.7, 1.8]]),
        p=cp.array([[0.4, -0.1, 0.8], [-0.5, 0.4, 0.2], [-0.1, 0.1, 0.1], [0.2, -0.4, -1.1]]),
        m=cp.array([28.0, 12.0, 16.0, 16.0]),
        atomic_number=cp.array([14, 6, 8, 8]),
        box=cp.array([[3.7, 0.0, 0.0], [0.5, 3.3, 0.0], [-0.3, 0.7, 3.1]]),
        pbc=np.ones(3, dtype=bool),
    )


def _topology():
    # Two central atoms. Images of the oxygen atoms occupy separate slots.
    # Return neighbor endpoint forces first, then central endpoint forces.
    return dict(
        slot_owners=cp.array([2, 1, 3, 0, 2, 3]),
        center_slots=cp.array([1, 3]),
        edge_centers=cp.array([1, 0, 0, 1, 1]),
        edge_slots=cp.array([4, 5, 0, 0, 2]),
        derivative_slots=cp.array([4, 5, 0, 0, 2, 3, 1, 1, 3, 3]),
        images=cp.array([[0, 0, 0], [0, -1, 0], [0, 0, 1], [-1, 0, 0], [0, 0, 0]]),
    )


class PeriodicSprings(ForceModel):
    implemented_properties = [FORCES, POTENTIAL_ENERGY, VIRIAL]
    result_scope = ResultScope(forces="derivative", potential_energy="center", virial="center")

    def __init__(self):
        super().__init__()
        self.topology = _topology()
        self.requests = []

    def compute(self, state, context, properties=None):
        requested, needed = self.begin_compute(state, context, properties)
        if not needed:
            return
        self.requests.append(tuple(requested))
        view = ModelInput(state, **self.topology)
        centers = view.edge_centers
        stiffness = 0.01 * view.atomic_number[view.center_slots[centers]]
        d = view.displacements
        f = stiffness[:, None] * d
        raw = {}
        if FORCES in requested:
            raw[FORCES] = cp.concatenate((-f, f))
        if POTENTIAL_ENERGY in requested:
            raw[POTENTIAL_ENERGY] = cp.zeros(view.n_centers)
            cp.add.at(raw[POTENTIAL_ENERGY], centers, 0.5 * (d * f).sum(axis=1))
        if VIRIAL in requested:
            raw[VIRIAL] = cp.zeros((view.n_centers, 3, 3))
            cp.add.at(raw[VIRIAL], centers, -d[:, :, None] * f[:, None, :])
        self.results = view.resolve(raw, self.result_scope)


def _reference(r, box):
    # Independent physical bonds in owned order. The two 0->2 springs span
    # different periodic cells. Do not consult the provider's slot maps.
    bonds = [(0, 2, np.zeros(3)), (0, 2, -box[0]), (0, 3, np.zeros(3)),
             (1, 2, box[2]), (1, 3, -box[1])]
    energy, force, virial = 0.0, np.zeros_like(r), np.zeros((3, 3))
    for i, j, shift in bonds:
        k = 0.14 if i == 0 else 0.06
        delta = r[i] - r[j] - shift
        energy += k * np.dot(delta, delta) / 2
        force[i] -= k * delta
        force[j] += k * delta
        virial -= k * np.outer(delta, delta)
    return {FORCES: force, POTENTIAL_ENERGY: energy, VIRIAL: virial}


def _check(packet, expected):
    assert packet.keys() == expected.keys()
    for key, result in packet.items():
        assert result.shape == np.shape(expected[key])
        np.testing.assert_allclose(cp.asnumpy(result), expected[key], rtol=2e-13, atol=2e-13)


def test_unequal_mappings_preserve_periodic_forces_energy_and_full_virial():
    state = _state()
    view = ModelInput(state, **_topology())
    assert (view.n_owned, view.n_centers, view.n_slots, view.n_edges, view.n_derivatives) == (
        4, 2, 6, 5, 10,
    )
    evaluator = ForceEvaluator.from_model(PeriodicSprings())
    props = [FORCES, POTENTIAL_ENERGY, VIRIAL]
    first = evaluator.compute(state, None, props)
    original = _reference(state.local.r.get(), state.box.get())
    _check(first, original)
    saved = {key: value.copy() for key, value in first.items()}

    # External geometry edits before the next evaluation require a new view.
    state.local.r[2] += cp.array([0.03, -0.02, 0.01])
    state.box = state.box * 1.01
    with pytest.raises(ValueError, match="dependencies changed"):
        view.resolve(first, ResultScope(forces="owned", potential_energy="global", virial="global"))
    current = evaluator.compute_fresh(state, None, props)
    _check(current, _reference(state.local.r.get(), state.box.get()))
    _check(saved, original)


def test_observing_center_totals_keeps_the_verlet_trajectory_and_history():
    def trajectory():
        evaluator = ForceEvaluator.from_model(PeriodicSprings())
        return Simulation(_state(), SimulationContext(), 0.0005, [], VelocityVerlet(evaluator))

    observed, quiet = trajectory(), trajectory()
    history = []
    evaluator = observed.ensemble.force_evaluator

    def observe(sim):
        packet = evaluator.compute(sim.state, sim.conditions, [POTENTIAL_ENERGY, VIRIAL])
        history.append((sim.step_count, {key: value.copy() for key, value in packet.items()}))

    observed.attach(observe)
    observed.run(1)
    observed.run(2)
    quiet.run(3)
    assert evaluator.registry.default_model.requests == [
        (FORCES,), (FORCES,), (POTENTIAL_ENERGY, VIRIAL),
    ] * 3
    assert [step for step, _ in history] == [1, 2, 3]

    initial = _state()
    r, p, m = (a.get() for a in (initial.local.r, initial.local.p, initial.local.m))
    box = initial.box.get()
    half = 0.5 * observed.dt * Constants.e_to_mv2
    ref = _reference(r, box)
    for _, snapshot in history:
        p += half * ref[FORCES]
        r += observed.dt * p / m[:, None]
        ref = _reference(r, box)
        p += half * ref[FORCES]
        _check(snapshot, {key: ref[key] for key in (POTENTIAL_ENERGY, VIRIAL)})
    for sim in (observed, quiet):
        np.testing.assert_allclose(sim.state.local.r.get(), r, rtol=2e-13, atol=2e-13)
        np.testing.assert_allclose(sim.state.local.p.get(), p, rtol=2e-13, atol=2e-13)


def test_owned_and_global_outputs_survive_reuse_of_borrowed_model_buffers():
    state = _state()
    view = ModelInput(state, **_topology())
    scope = ResultScope(forces="owned", potential_energy="global", virial="global")
    reference = _reference(state.local.r.get(), state.box.get())
    scratch = {key: cp.asarray(value) for key, value in reference.items()}
    packet = view.resolve(scratch, scope)
    for value in scratch.values():
        value.fill(0)
    _check(packet, reference)


@pytest.mark.parametrize("name, values, message", [
    ("slot_owners", [2, 1, 3, 0, 2, 4], "slot_owners"),
    ("center_slots", [0, 4], "unique owner"),
    ("edge_centers", [3, 1, 1, 3, 3], "edge_centers"),
    ("edge_slots", [4, 5, 0, 0], "same length"),
    ("derivative_slots", [1, 2, 3, 4, 5, 6], "derivative_slots"),
    ("images", [[0, 0, 0]] * 5, "duplicate directed"),
])
def test_misconfigured_physical_maps_are_rejected(name, values, message):
    topology = _topology()
    topology[name] = cp.asarray(values)
    with pytest.raises(ValueError, match=message):
        ModelInput(_state(), **topology)


def test_periodic_spring_on_a_nonperiodic_axis_is_rejected():
    state = _state()
    state.pbc[2] = False
    with pytest.raises(ValueError, match="nonperiodic"):
        ModelInput(state, **_topology())


def test_slot_force_shape_and_unreduced_virial_are_rejected_before_publication():
    view = ModelInput(_state(), **_topology())
    with pytest.raises(ValueError, match="forces"):
        view.resolve({FORCES: cp.zeros((view.n_slots, 3))}, PeriodicSprings.result_scope)
    with pytest.raises(ValueError, match="virial"):
        ResultScope(forces="owned", potential_energy="global", virial="local")
