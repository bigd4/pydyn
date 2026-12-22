"""Snapshot reads at public MD boundaries. / 在公开的 MD 边界读取结果快照。"""
import cupy as cp
import pytest

from pydyn.dynamics import MaxwellBoltzmannDistribution, Simulation, VelocityVerlet
from pydyn.dynamics.ensembles.base import Ensemble, MomentumOp, PositionOp
from pydyn.forces import (
    FORCES, POTENTIAL_ENERGY, VIRIAL, ForceEvaluator, ForceRegistry, LinearCombinationForceModel,
)
from tests.checkpoint_workers.physical_state import InitialFrameRestraint
from tests.test_provider_identity import HarmonicModel, split_routes


def _split_ensemble(first, second):
    ensemble = Ensemble()
    ensemble.force_evaluator = first
    ensemble.op_list = [
        (MomentumOp(first), .5), (MomentumOp(second), .5), (PositionOp(), 1.),
        (MomentumOp(second), .5), (MomentumOp(first), .5),
    ]
    return ensemble


@pytest.mark.parametrize("use_default", [False, True])
def test_split_force_routes_and_explicit_property_mapping(mock_state, mock_context, use_default):
    """Read each kick separately. A compatibility route cannot resolve ambiguity.
    分别读取拆分的动量更新项，兼容路径不能消除歧义。
    """
    first, _, _ = split_routes()
    second_model = HarmonicModel(2.)
    second_model.implemented_properties = (FORCES, VIRIAL)
    second = ForceEvaluator.from_model(second_model)
    ensemble = _split_ensemble(first, second)
    sim = Simulation(mock_state, mock_context, .001, [], ensemble,
                     default_force_route=second if use_default else None)
    sim.step()
    r = sim.state.local.r
    if use_default:
        cp.testing.assert_array_equal(sim.get_forces(), -2 * r)
        cp.testing.assert_array_equal(sim.get_virial(), -2 * (r.T @ r))
    else:
        with pytest.raises(ValueError, match="Ambiguous"):
            sim.get_forces()
        cp.testing.assert_array_equal(sim.get_potential_energy(), .5 * cp.sum(r ** 2) + 3)
    with pytest.raises(ValueError, match="route"):
        sim.get_virial(route=ForceEvaluator.from_model(HarmonicModel()))
    with pytest.raises(ValueError, match="component"):
        sim.get_forces(route=first, component="bias")
    cp.testing.assert_array_equal(sim.get_forces(route=first), -r)
    cp.testing.assert_array_equal(sim.get_forces(route=second), -2 * r)
    cp.testing.assert_array_equal(sim.get_potential_energy(route=first), .5 * cp.sum(r ** 2) + 3)


@pytest.mark.parametrize("has_default", [False, True])
def test_split_routes_check_combination_and_outer_mapping(mock_state, mock_context, has_default):
    """A force-only group remains force-only when a separate provider supplies E/V.
    外层另行注册势能与维里后，原组合仍只能求力。
    """
    first = ForceEvaluator.from_model(HarmonicModel())
    base, delta = HarmonicModel(2.), HarmonicModel(3.)
    delta.implemented_properties = (FORCES,)
    inner = LinearCombinationForceModel({"spring": delta})
    mixed = LinearCombinationForceModel(
        {"base": base, "delta": inner}, {"base": 1., "delta": 0.},
    )
    assert mixed.implemented_properties == [FORCES]
    registry = ForceRegistry.from_model(mixed) if has_default else ForceRegistry({FORCES: mixed})
    second = ForceEvaluator(registry)
    sim = Simulation(mock_state, mock_context, .001, [], _split_ensemble(first, second))
    sim.initialize()
    r = sim.state.local.r
    cp.testing.assert_array_equal(sim.get_potential_energy(), .5 * cp.sum(r ** 2))
    cp.testing.assert_array_equal(sim.get_virial(), -(r.T @ r))
    assert not base.calls and not delta.calls

    extra = HarmonicModel(2., offset=3.)
    registry.register((POTENTIAL_ENERGY, VIRIAL), extra)
    sim.invalidate_caches()
    for read, expected in ((sim.get_potential_energy, cp.sum(r ** 2) + 3.),
                           (sim.get_virial, -2 * (r.T @ r))):
        with pytest.raises(ValueError, match="Ambiguous"):
            read()
        cp.testing.assert_array_equal(read(route=second), expected)
        with pytest.raises(ValueError, match="Ambiguous"):
            read()
    assert not base.calls and not delta.calls


class ReportingSpring(HarmonicModel):
    report_energy = False

    def checkpoint_identity(self):
        return dict(stiffness=self.stiffness, offset=self.offset, report_energy=self.report_energy)

    @property
    def implemented_properties(self):
        return (FORCES, POTENTIAL_ENERGY) if self.report_energy else (FORCES,)


def test_restart_with_outputs_enabled_after_assembly(tmp_path, mock_state, mock_context):
    """The same factory must bind the same nested outputs on startup and restore.
    组合后开启输出，首次运行和恢复必须识别相同的嵌套分量。
    """
    def make(enabled):
        spring = ReportingSpring(2.)
        inner = LinearCombinationForceModel({"spring": spring})
        route = ForceEvaluator.from_model(LinearCombinationForceModel({"group": inner}))
        spring.report_energy = enabled
        sim = Simulation(mock_state.copy(), mock_context, .001, [], VelocityVerlet(route))
        return sim, spring

    path = tmp_path / "spring.npz"
    control, _ = make(True)
    control.step()
    control.save_checkpoint(path)
    control.step()

    different, spring = make(False)
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        different.restore_checkpoint(path)
    assert not spring.calls and different.step_count == 0
    cp.testing.assert_array_equal(different.state.local.r, mock_state.local.r)

    restored, spring = make(True)
    restored.restore_checkpoint(path)
    assert not spring.calls
    cp.testing.assert_array_equal(restored.get_potential_energy(component="group"),
                                  cp.sum(restored.state.local.r ** 2))
    restored.step()
    cp.testing.assert_array_equal(restored.state.local.r, control.state.local.r)
    cp.testing.assert_array_equal(restored.state.local.p, control.state.local.p)


def test_split_reads_follow_current_component_outputs(mock_state, mock_context):
    """Enable and disable energy reporting in a nested correction between steps.
    在完整步之间开启和关闭嵌套修正项的势能输出。
    """
    first = ForceEvaluator.from_model(HarmonicModel())
    delta = ReportingSpring(2.)
    group = LinearCombinationForceModel({"spring": delta})
    mixed = LinearCombinationForceModel(
        {"base": HarmonicModel(), "delta": group}, {"base": 1., "delta": .25},
    )
    second = ForceEvaluator.from_model(mixed)
    sim = Simulation(mock_state, mock_context, .001, [], _split_ensemble(first, second))
    sim.step()
    r2 = cp.sum(sim.state.local.r ** 2)
    cp.testing.assert_array_equal(sim.get_potential_energy(), .5 * r2)

    delta.report_energy = True
    sim.invalidate_caches()
    with pytest.raises(ValueError, match="Ambiguous"):
        sim.get_potential_energy()
    cp.testing.assert_array_equal(sim.get_potential_energy(route=first), .5 * r2)
    cp.testing.assert_array_equal(sim.get_potential_energy(route=second), .75 * r2)
    cp.testing.assert_array_equal(sim.get_potential_energy(route=second, component="delta"), r2)

    delta.report_energy = False
    sim.invalidate_caches()
    calls = len(delta.calls)
    cp.testing.assert_array_equal(sim.get_potential_energy(), .5 * r2)
    with pytest.raises(ValueError, match="potential_energy"):
        sim.get_potential_energy(route=second)
    assert len(delta.calls) == calls


@pytest.mark.parametrize("replace", [False, True])
def test_first_evaluation_uses_current_group_outputs(mock_state, mock_context, replace):
    """Configure reporting after assembly, before initialization or registration.
    组合完成后，在初始化或替换注册模型之前开启势能输出。
    """
    spring = ReportingSpring(2.)
    group = LinearCombinationForceModel({"spring": spring})
    evaluator = ForceEvaluator.from_model(HarmonicModel() if replace else group)
    sim = Simulation(mock_state, mock_context, .001, [], VelocityVerlet(evaluator))
    if replace:
        sim.initialize()
        spring.report_energy = True
        evaluator.registry.default_model = group
    else:
        spring.report_energy = True
        sim.prepare()
    assert not spring.calls
    for compute in (evaluator.compute, evaluator.compute_fresh):
        value = compute(sim.state, sim.conditions, [POTENTIAL_ENERGY])
        cp.testing.assert_array_equal(value[POTENTIAL_ENERGY], cp.sum(sim.state.local.r ** 2))
    assert spring.calls == [(POTENTIAL_ENERGY,)] * 2


@pytest.mark.parametrize("initialized", [False, True])
def test_retained_energy_required_before_any_kick(mock_state, mock_context, initialized):
    """Turning off a retained energy invalidates even a zero-weight term.
    保留分量能量时，零权重项也不能关闭势能输出。
    """
    spring = ReportingSpring()
    spring.report_energy = True
    group = LinearCombinationForceModel({"spring": spring}, retain_component_energy=True)
    total = LinearCombinationForceModel(
        {"base": HarmonicModel(), "delta": group}, {"base": 1., "delta": 0.},
    )
    evaluator = ForceEvaluator(ForceRegistry({FORCES: total}))
    sim = Simulation(mock_state, mock_context, .001, [MaxwellBoltzmannDistribution()],
                     VelocityVerlet(evaluator))
    if initialized:
        sim.initialize()
    momentum = sim.state.local.p.copy()
    spring.report_energy = False
    with pytest.raises(ValueError, match="potential_energy"):
        if initialized:
            sim.invalidate_caches()
        else:
            sim.step()
    cp.testing.assert_array_equal(sim.state.local.p, momentum)
    assert not spring.calls and not total.components["base"].calls


def test_prepared_reads_freeze_outer_route(mock_state, mock_context):
    """Reprepare after replacing a registered sum, preserving its nested groups.
    整体替换已注册的组合势后须重新准备，保留内部模型分组。
    """
    def mixed(delta):
        group = LinearCombinationForceModel({"spring": delta})
        return LinearCombinationForceModel({"base": HarmonicModel(), "delta": group})

    evaluator = ForceEvaluator.from_model(mixed(HarmonicModel()))
    sim = Simulation(mock_state, mock_context, .001, [], VelocityVerlet(evaluator))
    sim.prepare()
    r = sim.state.local.r
    reads = ((sim.get_forces, -2 * r), (sim.get_potential_energy, cp.sum(r ** 2)),
             (sim.get_virial, -2 * (r.T @ r)))
    for read, expected in reads:
        cp.testing.assert_array_equal(read(), expected)

    replacement = HarmonicModel(3.)
    evaluator.registry.default_model = mixed(replacement)
    sim.invalidate_caches()
    for read, _ in reads:
        with pytest.raises(RuntimeError, match="prepare"):
            read()
    with pytest.raises(RuntimeError, match="prepare"):
        sim.run(1)
    assert not replacement.calls

    sim.prepare()
    for read, expected in reads:
        cp.testing.assert_array_equal(read(), 2 * expected)


def test_no_force_request_excludes_compatibility_evaluator(mock_state, mock_context):
    """Free drift has no force, even with a diagnostic evaluator attached.
    仅做自由漂移时没有动力学求力请求，不能返回诊断用求值器的结果。
    """
    drift = Ensemble()
    drift.op_list = [(PositionOp(), 1.)]
    drift.force_evaluator = ForceEvaluator.from_model(HarmonicModel())
    sim = Simulation(mock_state, mock_context, .001, [], drift)
    sim.step()
    with pytest.raises(ValueError, match="No dynamics route"):
        sim.get_forces()


def test_snapshot_lifetime_and_linear_weights(mock_state_with_momentum, mock_context):
    """Editing and retaining snapshots must preserve the next step and current cache.
    修改和保留总量及分量快照，不应影响下一步和当前缓存。
    """
    def make():
        model = LinearCombinationForceModel(
            {"base": HarmonicModel(2.), "delta": HarmonicModel(4.)},
            {"base": 1., "delta": -.25},
        )
        return Simulation(mock_state_with_momentum.copy(), mock_context, .001, [],
                          VelocityVerlet(ForceEvaluator.from_model(model))), model

    sim, model = make()
    quiet, reference = make()
    sim.prepare()
    r = sim.state.local.r.copy()
    expected = (-r, .5 * cp.sum(r ** 2), -(r.T @ r))
    saved = []
    for read, value in zip((sim.get_forces, sim.get_potential_energy, sim.get_virial), expected):
        total, delta = read(), read(component="delta")
        saved.append((total, delta))
        read().fill(0.)
        read(component="delta").fill(0.)
        cp.testing.assert_array_equal(read(), value)
        cp.testing.assert_array_equal(read(component="delta"), 4 * value)
    # The total force is still cached after an energy and a virial read.
    cp.testing.assert_array_equal(sim.get_forces(component="delta"), -4 * r)
    with pytest.raises(ValueError, match="component"):
        sim.get_potential_energy(component="correction")

    sim.step()
    quiet.step()
    cp.testing.assert_array_equal(sim.state.local.p, quiet.state.local.p)
    sim.prepare(False)
    for current, mixed in ((sim, model), (quiet, reference)):
        current.state.local.r[1, 0] += .125
        mixed.set_weights({"base": 1., "delta": .5})
    cp.testing.assert_array_equal(sim.get_forces(), -4 * sim.state.local.r)
    for current in (sim, quiet):
        current.state.local.r = current.state.local.r + .25
    cp.testing.assert_array_equal(sim.get_forces(), -4 * sim.state.local.r)
    sim.run(2)
    quiet.run(2)
    cp.testing.assert_array_equal(sim.state.local.p, quiet.state.local.p)
    cp.testing.assert_array_equal(sim.state.local.r, quiet.state.local.r)
    for (total, delta), value in zip(saved, expected):
        cp.testing.assert_array_equal(total, value)
        cp.testing.assert_array_equal(delta, 4 * value)


@pytest.mark.parametrize("prepared", [False, True])
def test_initial_read_preserves_first_kick_after_retuning(mock_state_with_momentum, mock_context, prepared):
    """An initial log must not leave the old stiffness in the first kick.
    首帧日志不能让调参后的首个动量半步使用旧刚度。
    """
    class AdjustableSpring(HarmonicModel):
        def cache_parameter_key(self):
            # This external parameter is updated via explicit invalidation.
            return ()

    def make(stiffness):
        spring = AdjustableSpring(stiffness)
        group = LinearCombinationForceModel({"spring": spring}, {"spring": .5})
        total = LinearCombinationForceModel(
            {"base": HarmonicModel(), "group": group}, {"base": 1., "group": .25},
        )
        sim = Simulation(mock_state_with_momentum.copy(), mock_context, .001, [],
                         VelocityVerlet(ForceEvaluator.from_model(total)))
        if prepared:
            sim.prepare()
        else:
            sim.initialize()
        return sim, spring

    sim, spring = make(1.)
    quiet, _ = make(2.)
    initial = sim.state.local.r.copy()
    saved = sim.get_forces()
    group = sim.get_forces(component="group")
    spring.stiffness = 2.
    sim.invalidate_caches()
    sim.step()
    quiet.step()
    cp.testing.assert_array_equal(sim.state.local.p, quiet.state.local.p)
    cp.testing.assert_array_equal(sim.state.local.r, quiet.state.local.r)
    cp.testing.assert_array_equal(saved, -1.125 * initial)
    cp.testing.assert_array_equal(group, -.5 * initial)
    cp.testing.assert_array_equal(sim.get_forces(component="group"), -sim.state.local.r)


def test_custom_python_reads_on_nonblocking_stream(mock_state, mock_context):
    """An uncached FP32 model can reuse storage without changing a saved result.
    无缓存的 FP32 模型复用缓冲区时，历史快照保持不变。
    """
    class Spring:
        implemented_properties = (FORCES, POTENTIAL_ENERGY)

        def __init__(self):
            self.results = {}
            self.buffer = cp.empty_like(mock_state.local.r, dtype=cp.float32)

        def compute(self, state, context, properties=None):
            self.buffer[...] = -state.local.r
            self.results.update(forces=self.buffer, potential_energy=float(.5 * cp.sum(state.local.r**2)))

    stream = cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.get_current_stream().record())
    with stream:
        sim = Simulation(mock_state, mock_context, .001, [], VelocityVerlet(ForceEvaluator.from_model(Spring())))
        sim.initialize()
        initial = sim.state.local.r.copy()
        f = sim.get_forces()
        assert f.dtype == cp.float32
        assert float(sim.get_potential_energy()) == 1.
        with pytest.raises(ValueError, match="virial"):
            sim.get_virial()
        sim.step()
        cp.testing.assert_array_equal(f, -initial)
        cp.testing.assert_array_equal(sim.get_forces(), -sim.state.local.r.astype(cp.float32))
    stream.synchronize()


@pytest.mark.parametrize("nested", [False, True], ids=["model", "group"])
def test_history_read_refused_before_reference_binding(mock_state, mock_context, nested):
    """Probing before a run must not pin a restraint to an earlier frame.
    启动前读取快照不能让约束提前绑定到旧构型。
    """
    def make():
        base = HarmonicModel()
        restraint = InitialFrameRestraint()
        correction = LinearCombinationForceModel({"anchor": restraint}) if nested else restraint
        mixed = LinearCombinationForceModel({"base": base, "restraint": correction})
        sim = Simulation(mock_state.copy(), mock_context, .001, [],
                         VelocityVerlet(ForceEvaluator.from_model(mixed)))
        sim.initialize()
        return sim, base, restraint

    sim, base, restraint = make()
    quiet, _, _ = make()
    with pytest.raises(TypeError, match="validate_result_read"):
        sim.get_forces()
    assert not base.calls and restraint.reference is None
    for current in (sim, quiet):
        current.state.local.r[1, 0] += .125
        current.invalidate_caches()
    edited = sim.state.local.r.copy()
    sim.step()
    quiet.step()
    cp.testing.assert_array_equal(restraint.reference, edited)
    cp.testing.assert_array_equal(sim.state.local.r, quiet.state.local.r)
    cp.testing.assert_array_equal(sim.state.local.p, quiet.state.local.p)


@pytest.mark.parametrize("retain_energy", [False, True])
def test_nested_read_checks_only_requested_properties(mock_state, mock_context, retain_energy):
    """Even a zero-weight component evaluates its retained energy on a force read.
    读取力时，零权重分量也会计算要求保留的势能。
    """
    class RelativeEnergySpring(HarmonicModel):
        # The first energy evaluation sets the reference for later differences.
        reference = None

        def validate_result_read(self, sim, properties):
            if POTENTIAL_ENERGY in properties and self.reference is None:
                raise RuntimeError("Uninitialized energy reference")

        def evaluate(self, state, requested):
            super().evaluate(state, requested)
            if POTENTIAL_ENERGY in requested:
                energy = self.results[POTENTIAL_ENERGY]
                if self.reference is None:
                    self.reference = energy.copy()
                self.results[POTENTIAL_ENERGY] = energy - self.reference

    base, spring = HarmonicModel(), RelativeEnergySpring(2.)
    group = LinearCombinationForceModel({"spring": spring}, retain_component_energy=retain_energy)
    mixed = LinearCombinationForceModel(
        {"base": base, "probe": group}, {"base": 1., "probe": 0.},
    )
    sim = Simulation(mock_state, mock_context, .001, [],
                     VelocityVerlet(ForceEvaluator.from_model(mixed)))
    sim.initialize()
    read = sim.get_forces if retain_energy else sim.get_potential_energy
    with pytest.raises(RuntimeError, match="energy reference"):
        read()
    assert not base.calls and not spring.calls and spring.reference is None
    if not retain_energy:
        cp.testing.assert_array_equal(sim.get_forces(component="probe"), -2 * sim.state.local.r)
        assert spring.reference is None


def test_read_requires_a_committed_boundary(mock_state, mock_context):
    """Reading inside a commit hook is too early. A failed step stays locked.
    提交钩子中尚不可读，提交失败后轨迹仍须锁定。
    """
    class PrematureLog:
        def after_step(self, sim, candidate):
            sim.get_forces()

    sim = Simulation(mock_state, mock_context, .001, [],
                     VelocityVerlet(ForceEvaluator.from_model(HarmonicModel())), hooks=[PrematureLog()])
    with pytest.raises(RuntimeError, match="initialization"):
        sim.get_forces()
    with pytest.raises(RuntimeError, match="completed MD step"):
        sim.step()
    with pytest.raises(RuntimeError, match="fresh"):
        sim.get_forces()
