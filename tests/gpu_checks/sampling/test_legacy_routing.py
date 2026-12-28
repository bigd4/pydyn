"""The legacy physical registry remains live outside prepared execution."""
import cupy as cp
import pytest
import torch

from pydyn.bias import BiasedForceEvaluator
from pydyn.dynamics import VelocityVerlet
from pydyn.dynamics.ensembles.base import MomentumOp, PositionOp
from pydyn.forces import ForceEvaluator, ForceModel, ForceRegistry, LinearCombinationForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from tests.test_provider_identity import HarmonicModel
from .engine import HarmonicPair, make_sim
from .models import PairCV, PairMetaD, fixture_config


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


@pytest.mark.parametrize('reroute', [FORCES, POTENTIAL_ENERGY])
@pytest.mark.parametrize('fresh', [False, True])
def test_legacy_split_read_preserves_physical_diagnostic_after_rerouting(reroute, fresh):
    """A diagnostic may share a provider with a selected or unselected route.
    诊断量可与本次读取的能量或未读取的力共用同一模型。
    """
    class Distance(HarmonicPair):
        implemented_properties = [*HarmonicPair.implemented_properties, "distance"]

        def __init__(self, r0):
            super().__init__(r0)
            self.buffer = cp.empty(())
            self.refreshes = []

        def compute_fresh(self, state, context, properties=None):
            self.refreshes.append(tuple(properties))
            self.compute(state, context, properties)

        def compute(self, state, context, properties=None):
            if properties == ["distance"]:
                self.buffer[...] = cp.linalg.norm(state.local.r[1] - state.local.r[0])
                self.results = {"distance": self.buffer}
            else:
                super().compute(state, context, properties)

    sim, bias, pair = make_sim(PairCV(), fixture_config('cvonly'))
    evaluator = sim.ensemble.force_evaluator
    model = Distance(r0=1.25)
    evaluator.registry.register("distance", model)
    sim.initialize()
    evaluator.base.registry.register(reroute, model)
    evaluate = evaluator.compute_fresh if fresh else evaluator.compute
    packet = evaluate(sim.state, sim.conditions, ["distance", POTENTIAL_ENERGY])
    distance = cp.linalg.norm(sim.state.local.r[1] - sim.state.local.r[0])
    assert packet["distance"] is model.buffer
    cp.testing.assert_allclose(packet["distance"], distance)
    physical = model if reroute == POTENTIAL_ENERGY else pair
    cp.testing.assert_allclose(packet[POTENTIAL_ENERGY], 0.5 * (distance - physical.r0)**2)
    expected = [("distance",)] if fresh else []
    if fresh and reroute == POTENTIAL_ENERGY:
        expected.append((POTENTIAL_ENERGY,))
    assert model.refreshes == expected
    assert bias.runtime.model_calls == 1


@pytest.mark.parametrize("fresh, first, forwarded", [
    (True, True, True), (False, True, True), (True, False, True), (True, True, False),
])
def test_legacy_energy_request_leaves_other_diagnostics_alone(fresh, first, forwarded):
    """Only an explicit reset should clear the unrelated bond diagnostic.
    刷新能量时保留独立的键长诊断量，显式全量失效仍会清除它。
    """
    class BondLength(ForceModel):
        implemented_properties = ["distance"]

        def __init__(self):
            super().__init__()
            self.total = cp.zeros(())

        def invalidate_results(self):
            super().invalidate_results()
            self.total.fill(0.)

        def compute(self, state, context, properties=None):
            if self.need_compute(state, context, properties):
                self.total += cp.linalg.norm(state.local.r[1] - state.local.r[0])
                self.results["distance"] = self.total

    sim, bias, pair = make_sim(PairCV(), fixture_config('cvonly'))
    diagnostic = BondLength()
    base = ForceEvaluator.from_model(pair)
    if forwarded:
        base.registry.register("distance", diagnostic)
    evaluator = BiasedForceEvaluator(base, bias)
    if not forwarded:
        evaluator.registry.register("distance", diagnostic)
    sim.ensemble = VelocityVerlet(evaluator)
    sim.run(1)
    distance = sim.state.to_atoms().get_distance(0, 1, mic=True)
    props = ["distance", POTENTIAL_ENERGY]
    evaluate = evaluator.compute_fresh if fresh else evaluator.compute
    packet = evaluate(sim.state, sim.conditions, props if first else props[::-1])
    cp.testing.assert_allclose(packet["distance"], distance, rtol=0, atol=1e-12)
    cp.testing.assert_allclose(packet[POTENTIAL_ENERGY], .5 * (distance - pair.r0)**2,
                               rtol=0, atol=1e-12)
    assert packet["distance"] is diagnostic.total
    assert (bias.runtime.last_step, bias.runtime.model_calls, bias.runtime.revision) == (1, 2, 2)
    evaluator.invalidate()
    assert not diagnostic.results and not pair.results
    assert diagnostic.total.item() == 0.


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


def _metad_with_optional_energy():
    sim, bias, _ = make_sim(PairMetaD(), fixture_config('metad'))
    force = HarmonicModel()
    correction = HarmonicModel(2., offset=2.)
    correction.implemented_properties = (FORCES,)
    # The weighted springs give the same force and shift the energy by 0.5 eV.
    group = LinearCombinationForceModel({'spring': correction})
    diagnostic = LinearCombinationForceModel(
        {'base': HarmonicModel(.5), 'correction': group}, {'base': 1., 'correction': .25},
    )
    base = ForceEvaluator(ForceRegistry({FORCES: force}, default_model=diagnostic))
    sim.ensemble = VelocityVerlet(BiasedForceEvaluator(base, bias))
    return sim, bias.runtime, force, correction


@pytest.mark.parametrize('mode', ['unprepared', 'prepared', 'reprepared'])
@pytest.mark.parametrize('callback', [False, True], ids=['between-steps', 'after-commit'])
def test_first_optional_energy_read_preserves_verlet(mode, callback):
    """Enable diagnostics after warmup and keep stepping across deposition.
    热身后开启诊断，首次读取势能不能打断沉积和续跑。
    """
    sim, runtime, _, correction = _metad_with_optional_energy()
    seen = []

    def record(current):
        total = current.get_potential_energy()
        step = current.step_count
        assert runtime.last_step == step
        assert runtime.model_calls == runtime.revision == step + 1
        assert runtime.state['saved_cv_nums'].item() == step // 2
        expected = .5 * cp.sum(current.state.local.r ** 2) + .5
        cp.testing.assert_allclose(total, expected + runtime.current['bias'].item(),
                                   rtol=0, atol=1e-10)
        seen.append(step)

    if callback:
        sim.attach(record, interval=2)
    if mode != 'unprepared':
        sim.prepare()
    sim.step()
    correction.implemented_properties = (FORCES, POTENTIAL_ENERGY)
    sim.invalidate_caches()
    if mode == 'reprepared':
        sim.prepare()
    if not callback:
        record(sim)
    sim.step()
    assert seen == [2 if callback else 1]
    assert correction.calls == [(POTENTIAL_ENERGY,)]

    correction.implemented_properties = (FORCES,)
    sim.invalidate_caches()
    with pytest.raises(ValueError, match='potential_energy'):
        sim.get_potential_energy(route=sim.ensemble.force_evaluator)
    assert correction.calls == [(POTENTIAL_ENERGY,)]
    sim.step()

    correction.implemented_properties = (FORCES, POTENTIAL_ENERGY)
    sim.invalidate_caches()
    assert runtime.current['bias'].item() > 0
    record(sim)
    cp.testing.assert_allclose(sim.get_potential_energy(component='physical'),
                               .5 * cp.sum(sim.state.local.r ** 2) + .5, rtol=0, atol=1e-10)
    assert sim.step_count == runtime.last_step == 3
    assert runtime.model_calls == runtime.revision == 4


def test_momentum_notification_preserves_cached_physical_force():
    """Rescaling momenta does not change the force for the next first kick.
    仅缩放动量不应让下一步第一次动量更新重新计算物理力。
    """
    sim, runtime, force, correction = _metad_with_optional_energy()
    sim.prepare()
    sim.step()
    assert force.calls == [(FORCES,)] * 2
    sim.state.local.p *= .95
    sim.invalidate_caches({'local.p'})
    sim.step()
    assert force.calls == [(FORCES,)] * 3
    assert not correction.calls
    assert runtime.model_calls == runtime.revision == 3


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
    registry = sim.ensemble.force_evaluator.base.registry
    registry.default_model = HarmonicModel()
    registry.register(POTENTIAL_ENERGY, HarmonicModel(offset=1.))
    sim.prepare()
    first = sim.get_potential_energy()
    replacement = HarmonicModel(offset=2.)
    registry.register(POTENTIAL_ENERGY, replacement)
    sim.invalidate_caches()
    with pytest.raises(RuntimeError, match='prepare'):
        sim.get_potential_energy()
    with pytest.raises(RuntimeError, match='prepare'):
        sim.step()
    assert not replacement.calls
    assert sim.step_count == bias.runtime.last_step == 0
    assert bias.runtime.model_calls == bias.runtime.revision == 1
    sim.prepare()
    cp.testing.assert_array_equal(sim.get_potential_energy(), first + 1.)
    assert replacement.calls == [(POTENTIAL_ENERGY,)]
    sim.step()
    assert sim.step_count == bias.runtime.last_step == 1
    assert bias.runtime.model_calls == bias.runtime.revision == 2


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
