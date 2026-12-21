"""The legacy physical registry remains live outside prepared execution."""
import cupy as cp
import pytest
import torch

from pydyn.bias import BiasedForceEvaluator
from pydyn.dynamics import VelocityVerlet
from pydyn.dynamics.ensembles.base import MomentumOp, PositionOp
from pydyn.forces import ForceEvaluator, ForceModel, ForceRegistry
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from .engine import HarmonicPair, make_sim
from .models import PairCV, fixture_config


class PositionHarmonic(ForceModel):
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
    cache_state_fields = frozenset({'local.r'})
    cache_context_fields = frozenset()

    def compute(self, state, context, properties=None):
        _, needed = self.begin_compute(state, context, properties)
        if needed:
            r = state.local.r
            self.results = {POTENTIAL_ENERGY: .5 * cp.sum(r ** 2),
                            FORCES: -r.copy(), VIRIAL: -r.T @ r}


class MassHarmonic(PositionHarmonic):
    cache_state_fields = frozenset({'local.r', 'local.m'})

    def compute(self, state, context, properties=None):
        _, needed = self.begin_compute(state, context, properties)
        if needed:
            atoms = state.local
            weighted = atoms.m[:, None] * atoms.r
            self.results = {POTENTIAL_ENERGY: .5 * cp.sum(atoms.r * weighted),
                            FORCES: -weighted, VIRIAL: -atoms.r.T @ weighted}


def test_legacy_registry_routing_changes_do_not_retain_stale_dependency_union():
    sim, bias, _ = make_sim(PairCV(), fixture_config('cvonly'))
    old = sim.ensemble.force_evaluator
    base = ForceEvaluator.from_model(PositionHarmonic())
    evaluator = BiasedForceEvaluator(base, bias)
    sim.ensemble.force_evaluator = evaluator
    for op, _ in sim.ensemble.op_list:
        if getattr(op, 'force_evaluator', None) is old:
            op.force_evaluator = evaluator
    sim.initialize()
    evaluator.compute(sim.state, sim.conditions, [FORCES])
    base.registry.default_model = MassHarmonic()
    first = evaluator.compute(sim.state, sim.conditions, [FORCES])[FORCES].copy()
    sim.state.local.m *= 2
    second = evaluator.compute(sim.state, sim.conditions, [FORCES])[FORCES]
    cp.testing.assert_array_equal(second, 2 * first)
    sim.state.local.m *= 2
    sim.invalidate_caches({'local.m'})
    third = evaluator.compute(sim.state, sim.conditions, [FORCES])[FORCES]
    cp.testing.assert_array_equal(third, 4 * first)
    assert bias.runtime.model_calls == 1 and bias.runtime.last_step == 0


@pytest.mark.parametrize('prop', [POTENTIAL_ENERGY, VIRIAL])
@pytest.mark.parametrize('step', [0, 1], ids=['before-init', 'after-first-step'])
def test_split_verlet_reads_use_current_physical_routes(prop, step):
    """An added route makes the very first implicit read ambiguous.
    补登记第二条路径后，首次省略路径的读取就应报告歧义。
    """
    sim, bias, first_pair = make_sim(PairCV(), fixture_config('cvonly'), r0=1.1)
    first = sim.ensemble.force_evaluator
    second_pair = HarmonicPair(r0=1.35)
    registry = ForceRegistry({FORCES: second_pair})
    second = BiasedForceEvaluator(ForceEvaluator(registry), bias)
    sim.ensemble.op_list = [
        (MomentumOp(first), .25), (MomentumOp(second), .25), (PositionOp(), 1.),
        (MomentumOp(second), .25), (MomentumOp(first), .25),
    ]
    read = sim.get_potential_energy if prop == POTENTIAL_ENERGY else sim.get_virial
    if step:
        sim.run(1)
        cp.testing.assert_array_equal(read(), read(route=first))

    registry.register(prop, second_pair)
    if step:
        sim.invalidate_caches()
    else:
        sim.initialize()

    runtime = bias.runtime
    history = {key: value.clone() for key, value in runtime.state.items()}
    with pytest.raises(ValueError, match='Ambiguous'):
        read()
    assert not first_pair.results and not second_pair.results
    # CV-only monitoring leaves each physical contribution unchanged.
    cp.testing.assert_array_equal(read(route=first), first_pair.results[prop])
    cp.testing.assert_array_equal(read(route=second), second_pair.results[prop])
    with pytest.raises(ValueError, match='Ambiguous'):
        read()
    assert sim.step_count == runtime.last_step == step
    assert runtime.model_calls == runtime.revision == step + 1
    torch.testing.assert_close(runtime.state, history, rtol=0, atol=0)


def test_prepare_includes_late_energy_route():
    """Freeze the uncached energy route along with the cached force route.
    准备执行计划时应同时固定可缓存的力路径和新登记的无缓存势能路径。
    """
    class ForceOnlyPair(HarmonicPair):
        implemented_properties = [FORCES]
        cache_state_fields = frozenset({'local.r', 'box'})
        cache_context_fields = frozenset()

    sim, bias, energy = make_sim(PairCV(), fixture_config('cvonly'))
    base = ForceEvaluator.from_model(ForceOnlyPair())
    evaluator = BiasedForceEvaluator(base, bias)
    sim.ensemble = VelocityVerlet(evaluator)
    sim.initialize()
    base.registry.register(POTENTIAL_ENERGY, energy)
    sim.invalidate_caches()
    sim.prepare()

    first = sim.get_potential_energy()
    cp.testing.assert_array_equal(first, energy.results[POTENTIAL_ENERGY])
    cp.testing.assert_array_equal(sim.get_potential_energy(route=evaluator), first)
    assert bias.runtime.model_calls == bias.runtime.revision == 1
    sim.step()
    assert sim.step_count == bias.runtime.last_step == 1
    assert bias.runtime.model_calls == bias.runtime.revision == 2


def test_bias_read_checks_history_only_on_selected_physical_route():
    """An energy-only diagnostic must not choose a restraint's reference frame.
    仅读取势能不能让约束提前绑定参考构型。
    """
    from tests.checkpoint_workers.physical_state import InitialFrameRestraint

    sim, bias, pair = make_sim(PairCV(), fixture_config('cvonly'))
    restraint = InitialFrameRestraint()
    sim.ensemble.force_evaluator.base.registry.register(POTENTIAL_ENERGY, restraint)
    sim.initialize()
    cp.testing.assert_array_equal(sim.get_forces(), pair.results[FORCES])
    with pytest.raises(TypeError, match="validate_result_read"):
        sim.get_potential_energy()
    assert restraint.reference is None
    assert bias.runtime.model_calls == bias.runtime.revision == 1


def test_prepared_read_rejects_changed_physical_route():
    sim, bias, _ = make_sim(PairCV(), fixture_config('cvonly'))
    sim.prepare()
    replacement = HarmonicPair(r0=1.35)
    sim.ensemble.force_evaluator.base.registry.register(POTENTIAL_ENERGY, replacement)
    with pytest.raises(RuntimeError, match='prepare'):
        sim.get_potential_energy()
    assert not replacement.results
    assert bias.runtime.model_calls == bias.runtime.revision == 1


def test_legacy_composition_respects_custom_no_cache_policy():
    class Uncached(PositionHarmonic):
        def cache_matches(self, state, context):
            return False

        def compute(self, state, context, properties=None):
            self.calls = getattr(self, 'calls', 0) + 1
            self.invalidate_results()
            super().compute(state, context, properties)

    sim, bias, _ = make_sim(PairCV(), fixture_config('cvonly'))
    physical = Uncached()
    evaluator = BiasedForceEvaluator(ForceEvaluator.from_model(physical), bias)
    old = sim.ensemble.force_evaluator
    sim.ensemble.force_evaluator = evaluator
    for op, _ in sim.ensemble.op_list:
        if getattr(op, 'force_evaluator', None) is old:
            op.force_evaluator = evaluator
    sim.initialize()
    before = getattr(physical, 'calls', 0)
    evaluator.compute(sim.state, sim.conditions, [FORCES])
    evaluator.compute(sim.state, sim.conditions, [FORCES])
    assert physical.calls == before + 2
    assert bias.runtime.model_calls == 1
