"""Neighbor bindings must be valid before integration changes a trajectory."""
import cupy as cp
import pytest

from pydyn.dynamics import NVTBerendsen, Simulation
from pydyn.forces import (
    FORCES, POTENTIAL_ENERGY, ForceEvaluator, ForceRegistry,
    LinearCombinationForceModel, UFMForceModel, UFMParameter,
)
from pydyn.neighbors import SharedNeighborList


@pytest.fixture
def components():
    # In the three-atom fixture the short view omits the pair at sqrt(2) Å.
    short = UFMForceModel(None, {(18, 18): UFMParameter(0.01, 1.0, 1.1)})
    wide = UFMForceModel(None, {(18, 18): UFMParameter(0.01, 1.0, 2.5)})
    service = SharedNeighborList.bind({"short": short, "wide": wide})
    return short, wide, service


def _nvt(state, context, evaluator):
    # Berendsen rescales nonzero momenta *before* the first force request.
    return Simulation(state, context, 1e-4, [], NVTBerendsen(0.1, evaluator))


@pytest.mark.parametrize("setup, entry", [
    ("fresh", "initialize"), ("fresh", "run"), ("initialized", "step"),
    ("initialized", "prepare"), ("auto", "run"), ("device", "step"),
])
def test_nvt_checks_all_components_before_rescaling(
    mock_state_with_momentum, mock_context, components, setup, entry,
):
    short, wide, service = components
    model = LinearCombinationForceModel({"short": short, "wide": wide})
    sim = _nvt(mock_state_with_momentum, mock_context, ForceEvaluator.from_model(model))
    if setup == "initialized":
        sim.initialize()
    elif setup != "fresh":
        sim.prepare(backend=setup)

    wide.neighbor_list = service.view("short")
    r, p = sim.state.local.r.copy(), sim.state.local.p.copy()
    with pytest.raises(ValueError, match="cutoff"):
        if entry == "run":
            sim.run(1)
        else:
            getattr(sim, entry)()
    cp.testing.assert_array_equal(sim.state.local.r, r)
    cp.testing.assert_array_equal(sim.state.local.p, p)
    assert sim.step_count == sim.time == 0
    assert service.geometry_count == 0


def test_nvt_skips_unused_default_route(mock_state_with_momentum, mock_context, components):
    short, wide, service = components
    wide.neighbor_list = service.view("short")
    evaluator = ForceEvaluator(ForceRegistry({FORCES: short}, default_model=wide))
    sim = _nvt(mock_state_with_momentum, mock_context, evaluator)
    sim.run(1)
    assert sim.step_count == 1
    assert service.geometry_count > 0
    assert not wide.results


def test_pimd_also_checks_energy_collected_with_each_kick(mock_state, mock_context, components):
    from pydyn.bias.centroid import CentroidBiasBeadEvaluator, HarmonicUmbrella
    from pydyn.dynamics import BeadForceEvaluator, PIMDNVE, RingPolymerInitializer
    from pydyn.state import RingPolymerExtension

    short, wide, service = components
    wide.neighbor_list = service.view("short")
    evaluator = ForceEvaluator(ForceRegistry({FORCES: short}, default_model=wide))
    beads = BeadForceEvaluator(evaluator, (FORCES, POTENTIAL_ENERGY))
    biased = CentroidBiasBeadEvaluator(beads, HarmonicUmbrella(0.01))
    mock_state.register_extension(RingPolymerExtension(P=4))
    sim = Simulation(mock_state, mock_context, 1e-4, [RingPolymerInitializer()], PIMDNVE(biased))
    with pytest.raises(ValueError, match="cutoff"):
        sim.initialize()
    assert mock_state.ring_polymer.bead_p is None
    assert service.geometry_count == 0


def test_callback_rebinding_stops_before_next_thermostat(
    mock_state_with_momentum, mock_context, components,
):
    _, wide, service = components
    sim = _nvt(mock_state_with_momentum, mock_context, ForceEvaluator.from_model(wide))
    frames = []

    def switch_view(simulation):
        frames.append(simulation.state.local.p.copy())
        wide.neighbor_list = service.view("short")

    sim.attach(switch_view)
    with pytest.raises(ValueError, match="cutoff"):
        sim.run(2)
    assert sim.step_count == len(frames) == 1
    cp.testing.assert_array_equal(sim.state.local.p, frames[0])
