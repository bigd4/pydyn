"""Device execution follows operator routes without an ensemble force owner."""
from dataclasses import replace
from operator import attrgetter
import cupy as cp
import pytest

from pydyn.dynamics.ensembles.base import MomentumOp, PositionOp, Operator
from pydyn.dynamics.compiler.npt import lower_program
from pydyn.dynamics._resident_execution import native_support
from pydyn.forces import ForceEvaluator
from tests.test_force_cache import CountingForceModel
from tests.test_prepared_execution import make
from tests.test_native_chains import native


def routed_simulation(count):
    models = [CountingForceModel() for _ in range(count)]
    for index, model in enumerate(models):
        model.stiffness = 1.0 + 6.0 * index
    evaluators = [ForceEvaluator.from_model(model) for model in models]
    sim = make([(MomentumOp(evaluators[0]), 0.5), (PositionOp(), 1.0),
                (MomentumOp(evaluators[-1]), 0.5)])
    sim.dt = 1e-4
    sim.state.local.r[:] = 0.2
    return sim, models, evaluators


def test_force_free_resident_has_explicit_reason():
    sim = make()
    sim.initialize()
    instructions, reason = lower_program(sim)
    assert instructions is None and 'no operator force evaluator' in reason
    assert 'no operator force evaluator' in native_support(sim)
    report = sim.prepare(backend='device')
    assert any('no operator force evaluator' in entry for entry in report['fallbacks'])
    sim.run(1)
    cp.testing.assert_allclose(sim.state.local.r, 0.01)


@pytest.mark.parametrize('count', [1, 2])
def test_operator_owned_routes_match_ordinary_execution(native, count):
    reference, _, _ = routed_simulation(count)
    sim, models, _ = routed_simulation(count)
    assert not hasattr(sim.ensemble, 'force_evaluator')
    sim.initialize()
    instructions, reason = lower_program(sim)
    assert instructions is None
    resident_reason = native_support(sim)
    if count == 2:
        assert 'different force routing' in reason and 'multiple evaluators' in reason
        assert 'different force routing' in resident_reason
    else:
        assert 'different force routing' not in reason
    before = sim.state.local.r.copy()
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'hybrid', report
    if count == 2:
        assert any('different force routing' in entry for entry in report['fallbacks'])
    cp.testing.assert_array_equal(sim.state.local.r, before)
    reference.run(3)
    sim.run(3)
    for name in ("local.r", "local.p", "box"):
        cp.testing.assert_allclose(attrgetter(name)(sim.state), attrgetter(name)(reference.state),
                                   rtol=0, atol=1e-10)
    assert all(model.calls for model in models)


@pytest.mark.parametrize('adapter_index', [0, 1])
def test_hybrid_checks_each_operator_adapter(monkeypatch, adapter_index):
    from pydyn.dynamics import _execution_adapters as adapters
    monkeypatch.setattr(adapters, '_evaluators', {})
    monkeypatch.setattr(adapters, '_hooks', {})
    class OptionalEvaluator(ForceEvaluator):
        pass
    class Hook:
        pass
    adapters.register(OptionalEvaluator, trusted=lambda e: False,
                      binding=adapters.PhysicalBinding, hook_type=Hook,
                      trusted_hook=lambda h: False)
    sim, _, evaluators = routed_simulation(2)
    optional = OptionalEvaluator(evaluators[adapter_index].registry)
    sim.ensemble.op_list[adapter_index * 2][0].force_evaluator = optional
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'fallback'
    assert any('Optional force integrations' in entry for entry in report['fallbacks'])


def test_device_freezes_compatibility_evaluator_route(native):
    sim = make()
    sim.ensemble.force_evaluator = ForceEvaluator.from_model(CountingForceModel())
    sim.prepare(backend='device')
    sim.ensemble.force_evaluator = ForceEvaluator.from_model(CountingForceModel())
    with pytest.raises(RuntimeError, match='prepare'):
        sim.step()
    cp.testing.assert_array_equal(sim.state.local.r, 0)


def test_opaque_boundary_invalidates_all_unique_routes(native, monkeypatch):
    from pydyn.constants import Constants

    sim, _, evaluators = routed_simulation(2)
    compatibility = ForceEvaluator.from_model(CountingForceModel())
    sim.ensemble.force_evaluator = compatibility
    events = []
    for label, evaluator in zip(('a', 'b', 'compatibility'), [*evaluators, compatibility]):
        original = evaluator.invalidate
        def invalidate(*args, label=label, original=original, **kwargs):
            events.append(label)
            return original(*args, **kwargs)
        monkeypatch.setattr(evaluator, 'invalidate', invalidate)
    momenta = []

    class Observe(Operator):
        reads = ('atom.momentum',)
        modifies = ()

        def apply(self, state, context, dt):
            events.append(dt)
            momenta.append(state.local.p.copy())

    # Repeated operator routes invalidate once; the legacy route is supplementary.
    kick = sim.ensemble.op_list[0][0]
    sim.ensemble.op_list[:1] = [(kick, .125), (Observe(), .25), (kick, .375)]
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'hybrid'
    assert [entry['operator_indices'] for entry in report['operator_compilation']] == [
        [0], [1], [2], [3], [4]
    ]
    plan = sim._execution_plan
    assert plan.program[0].operator is plan.program[2].operator is kick
    for node, item in zip(plan.hybrid_execution.nodes, plan.program, strict=True):
        assert node.source is item
    events.clear()
    sim.step()
    routes = ['a', 'b', 'compatibility']
    assert events == [*routes, .25 * sim.dt, *routes]
    cp.testing.assert_allclose(momenta[0], 1. - .125 * sim.dt * Constants.e_to_mv2 * .2,
                               rtol=0., atol=1e-13)


def test_hybrid_stops_lookahead_at_an_energy_probe(native, mock_state):
    """A Python energy read splits only the first NPT virial/force pair.
    Python 能量探针只隔开第一组维里和力请求，第二组仍可合并。
    """
    from pydyn import SimulationContext, TargetStress
    from pydyn.dynamics import BarostatConfig, MTTKNPT, Simulation
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from tests.test_device_execution import require_verified_pressure_capture
    from tests.test_force_planning import ReadPropertyOp

    require_verified_pressure_capture()
    model = CountingForceModel()
    evaluator = ForceEvaluator.from_model(model)
    ensemble = MTTKNPT(.1, BarostatConfig.iso(1.), evaluator)
    probe = ReadPropertyOp(evaluator, POTENTIAL_ENERGY)
    ensemble.op_list.insert(3, (probe, 1.))
    context = SimulationContext(target_temp=300.,
                                target_stress=TargetStress.constant(dict.fromkeys('xyz', 0.)))
    sim = Simulation(mock_state, context, .0001, [], ensemble)
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'hybrid'
    assert report['operator_compilation'][3]['kind'] == 'python_operator'
    assert not model.calls and not probe.values
    sim.step()
    assert model.calls == [{VIRIAL}, {POTENTIAL_ENERGY}, {FORCES}, {FORCES, VIRIAL}]
    assert len(probe.values) == 1


@pytest.mark.parametrize('override', [None, 'instance', 'class'])
def test_device_uses_resolved_constraints(native, monkeypatch, override):
    """A delayed COM projection must leave the first step unprojected.
    延迟施加质心动量约束时，第一步必须保留总动量。
    """
    from pydyn import SimulationContext
    from pydyn.constraints import RemoveCOMMomentum

    original = SimulationContext.resolve

    def delayed(context, *, step, time):
        conditions = original(context, step=step, time=time)
        return conditions if step else replace(conditions, constraints=())

    if override == 'class':
        monkeypatch.setattr(SimulationContext, 'resolve', delayed)
    sim, _, _ = routed_simulation(2)
    sim.context.constraints.append(RemoveCOMMomentum())
    if override == 'instance':
        sim.context.resolve = delayed.__get__(sim.context)
    report = sim.prepare(backend='device')
    assert report['execution_type'] == ('fallback' if override else 'hybrid'), report
    if override:
        assert any('resolved constraints' in reason for reason in report['fallbacks'])
    sim.step()
    momentum = sim.state.local.p.sum(axis=0)
    if override:
        assert bool(cp.all(momentum > 0.))
    else:
        cp.testing.assert_allclose(momentum, 0., atol=1e-13)
    sim.run(1)
    cp.testing.assert_allclose(sim.state.local.p.sum(axis=0), 0., atol=1e-13)


def test_hybrid_berendsen_reprepare_constraints(native):
    """Rebind the thermal DOF before the first kick after a constraint change.
    更改约束并重新准备后，首次动量更新前的温控应使用新自由度。
    """
    from pydyn.constants import Constants
    from pydyn.constraints import RemoveCOMMomentum
    from pydyn.dynamics import NVTBerendsen

    sim, _, (evaluator,) = routed_simulation(1)
    sim.context.target_temp = 300.
    sim.ensemble = NVTBerendsen(.1, evaluator)
    sim.state.local.p[:] = cp.asarray([[15., -15., 15.], [-15., 15., 15.]])
    sim.initialize()
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'hybrid', report
    sim.step()

    for constraints in ([RemoveCOMMomentum()], []):
        previous = sim.conditions
        r, p = sim.state.local.r.copy(), sim.state.local.p.copy()
        sim.context.constraints[:] = constraints
        report = sim.prepare(backend='device')
        assert report['execution_type'] == 'hybrid', report
        assert sim.conditions is previous
        # Unit masses and a unit spring give an independent, unclipped Verlet step.
        dof = 3 if constraints else 6
        temperature = float((p * p).sum()) * Constants.mv2_to_e / (dof * Constants.kB)
        scale = (1 + sim.dt / .1 * (300. / temperature - 1)) ** .5
        half = p * scale - .5 * sim.dt * Constants.e_to_mv2 * r
        r += sim.dt * half
        p = half - .5 * sim.dt * Constants.e_to_mv2 * r
        if constraints:
            p -= p.mean(axis=0)
        sim.step()
        cp.testing.assert_allclose(sim.state.local.r, r, rtol=0., atol=1e-12)
        cp.testing.assert_allclose(sim.state.local.p, p, rtol=0., atol=1e-12)


@pytest.mark.parametrize('split', [False, True], ids=['full-step', 'two-half-steps'])
def test_device_berendsen_dynamic_com(native, split):
    """Enable COM removal on step three, optionally between two thermostat calls.
    第三步启用质心约束，分步温控时在两次调用之间启用。
    """
    import numpy as np
    from ase.build import bulk
    from pydyn import SimulationContext, State
    from pydyn.constants import Constants
    from pydyn.constraints import Constraint, RemoveCOMMomentum
    from pydyn.dynamics import NVTBerendsen, Simulation, SimulationHook
    from pydyn.forces.emt_force import EMTForceModel

    atoms = bulk('Cu', 'fcc', a=3.61, cubic=True)
    atoms.positions[1, 0] += .02
    mass = atoms.get_masses()[:, None]
    sigma = np.sqrt(mass * Constants.kB * 300. / Constants.mv2_to_e)
    atoms.set_momenta(np.random.default_rng(210).standard_normal((4, 3)) * sigma)

    def run(backend):
        class DelayedCOM(Constraint):
            after_drift = False

            @property
            def removed_dof(self):
                active = self.after_drift if split else sim.step_count >= 2
                return 3 if active else 0

            def apply(self, state, context):
                if self.removed_dof:
                    RemoveCOMMomentum().apply(state, context)

        class Record(SimulationHook):
            def before_step(self, sim):
                initial_dof.append(sim.conditions.particle_dof(sim.state))

            def geometry_changed(self, state, context, fields):
                if sim.step_count == 2:
                    com.after_drift = True

            def after_step(self, sim, candidate):
                assert candidate.step == len(frames) + 1
                final_dof.append(candidate.conditions.particle_dof(sim.state))
                frames.append((sim.state.local.r.get(), sim.state.local.p.get()))

        initial_dof, final_dof, frames = [], [], []
        com = DelayedCOM()
        context = SimulationContext(target_temp=300., constraints=[com])
        ensemble = NVTBerendsen(.08, ForceEvaluator.from_model(EMTForceModel()))
        if split:
            ensemble.op_list[0] = (ensemble.op_list[0][0], .5)
            ensemble.op_list.append(ensemble.op_list[0])
        state = State().from_atoms(atoms, momentum_units='pydyn')
        sim = Simulation(state, context, .001, [], ensemble, hooks=[Record()])
        report = sim.prepare(backend=backend)
        sim.run(4)
        assert sim.step_count == 4 and final_dof == [12, 12, 9, 9]
        assert initial_dof == ([12, 12, 12, 9] if split else final_dof)
        for _, p in frames[2:]:
            np.testing.assert_allclose(p.sum(axis=0), 0., atol=1e-10)
        return frames, report

    checked, _ = run('checked')
    actual, report = run('device')
    np.testing.assert_allclose(actual, checked, rtol=0., atol=1e-10)
    assert report['execution_type'] == 'fallback', report


def test_device_nhc_checks_known_inputs_without_sampling_user_code():
    """A runtime input cannot hide a known mismatch in the other input.
    仅在运行时才能确定的输入不能掩盖另一个已知的配置冲突。
    """
    from pydyn.constraints import Constraint, RemoveCOMMomentum
    from pydyn.dynamics import NVTNoseHoover

    calls = []

    class Schedule:
        def value_at(self, *, step, time):
            calls.append((step, time))
            return 300.

    class Dynamic(Constraint):
        @property
        def removed_dof(self):
            calls.append('dof')
            return 0

        def apply(self, state, context):
            pass

    sim, _, (evaluator,) = routed_simulation(1)
    sim.ensemble = NVTNoseHoover(.1, evaluator)
    sim.context.target_temp = 300.
    sim.step()
    sim.context.constraints = [Dynamic()]
    sim.context.target_temp = 450.
    with pytest.raises(ValueError, match='reference_target_temp'):
        sim.prepare(backend='device')

    sim.context.constraints = [RemoveCOMMomentum()]
    sim.context.target_temp = Schedule()
    with pytest.raises(ValueError, match='particle_dof'):
        sim.prepare(backend='device')
    sim.context.constraints.clear()
    assert sim.prepare(backend='device')['execution_type'] == 'fallback'
    assert calls == []
    sim.step()
    assert calls == [(1, sim.dt), (0, 0.)]


def test_hybrid_nhc_reference_checked_before_kick_and_hooks(native):
    """A change during before_step takes effect only at the next entry.
    步首回调更改下一步温度，下一步必须在回调和半踢前核对参考值。
    """
    from pydyn.dynamics import NVTNoseHoover, SimulationHook
    from pydyn.schedules import LinearRamp, PiecewiseConstant

    entered = []

    class Switch(SimulationHook):
        def before_step(self, sim):
            entered.append(sim.conditions.target_temp)
            sim.context.target_temp = 450.

    sim, (model,), (evaluator,) = routed_simulation(1)
    sim.ensemble = NVTNoseHoover(.1, evaluator)
    ops = sim.ensemble.op_list
    ops[:] = [ops[i] for i in (1, 0, 2, 4, 3)]
    sim.context.target_temp = 300.
    sim.step()
    sim.hooks.append(Switch())
    sim.context.target_temp = LinearRamp(200., 400., -sim.dt, sim.dt)
    assert sim.prepare(backend='device')['execution_type'] == 'hybrid'
    sim.step()
    conditions, p, calls = sim.conditions, sim.state.local.p.copy(), len(model.calls)
    with pytest.raises(ValueError, match='reference_target_temp'):
        sim.run(1)
    assert entered == [400.] and sim.step_count == 2
    assert sim.conditions is conditions and len(model.calls) == calls
    cp.testing.assert_array_equal(sim.state.local.p, p)

    sim.context.target_temp = PiecewiseConstant(((-1., 200.), (0., 300.), (sim.dt, 375.)))
    assert sim.prepare(backend='device')['execution_type'] == 'hybrid'
    sim.step()
    assert entered == [400., 375.]


def test_device_rejects_invalid_scheduled_bath_before_kick(native):
    """A zero-temperature start can be corrected before the first step.
    内置日程给出零温目标时，允许在第一步之前纠正配置。
    """
    from pydyn.dynamics import NVTBerendsen
    from pydyn.schedules import Constant, LinearRamp

    sim, (model,), (evaluator,) = routed_simulation(1)
    sim.ensemble = NVTBerendsen(.1, evaluator)
    for target in (Constant(0.), LinearRamp(0., 300., 0., .1)):
        sim.context.target_temp = target
        with pytest.raises(ValueError, match='target_temp'):
            sim.prepare(backend='device')
    assert sim.step_count == 0 and not model.calls
    # Only the current temperature matters to Berendsen.
    sim.context.target_temp = 300.
    sim.step()
    sim.context.target_temp = LinearRamp(0., 300., 0., sim.dt)
    assert sim.prepare(backend='device')['execution_type'] == 'hybrid'
    sim.step()
    assert sim.conditions.target_temp == 300.


def test_device_custom_resolver_cannot_hide_chain_change():
    """An operator's coupling time is known independently of temperature resolution.
    自定义温度解析不会改变算子指定的耦合时间。
    """
    from pydyn import SimulationContext
    from pydyn.dynamics import NVTNoseHoover

    calls = []

    class Heating(SimulationContext):
        def resolve(self, *, step, time):
            calls.append(step)
            return replace(super().resolve(step=step, time=time), target_temp=300. + step)

    sim, _, (evaluator,) = routed_simulation(1)
    sim.context = Heating(target_temp=300.)
    sim.ensemble = NVTNoseHoover(.1, evaluator)
    sim.step()
    calls.clear()
    sim.ensemble = NVTNoseHoover(.2, evaluator)
    with pytest.raises(ValueError, match='t_tau'):
        sim.prepare(backend='device')
    assert not calls
    sim.ensemble = NVTNoseHoover(.1, evaluator)
    assert sim.prepare(backend='device')['execution_type'] == 'fallback'
    sim.step()
    assert calls == [1] and sim.conditions.target_temp == 301.
