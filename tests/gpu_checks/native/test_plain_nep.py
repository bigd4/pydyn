"""Real-GPU ordinary NEP trajectories; model and native library are supplied externally."""
from operator import attrgetter
import gc
import os

import cupy as cp
import numpy as np
import pytest
from ase.build import bulk

from pydyn import State, SimulationContext, TargetStress
from pydyn.dynamics import Simulation
from pydyn.dynamics.ensembles import VelocityVerlet, NVTNoseHoover
from pydyn.forces import ForceEvaluator, NEPForceModel
from pydyn.neighbors import SharedNeighborList
from pydyn.schedules import LinearRamp


@pytest.fixture
def make_plain():
    model = os.getenv("PYDYN_PAIRS_MODEL")
    library = os.getenv("PYDYN_PAIRS_LIBRARY")
    if not model or not library:
        pytest.skip("Set PYDYN_PAIRS_MODEL and PYDYN_PAIRS_LIBRARY")
    pytest.importorskip("pydyn.dynamics._native_device")

    def make(kind):
        physical = NEPForceModel(model, library=library, neighbor_backend="pydyn")
        atoms = (bulk("Si", "diamond", a=5.43, cubic=True) * (3, 3, 3)
                 if physical.symbols == ["Si"] else bulk("GaN", "wurtzite", a=3.19, c=5.19) * (5, 5, 3))
        state = State().from_atoms(atoms)
        state.local.p = cp.asarray(np.random.default_rng(123).normal(0, 3., (len(atoms), 3)))
        SharedNeighborList.bind({"nep": physical}, skin=.3)
        evaluator = ForceEvaluator.from_model(physical)
        ensemble = VelocityVerlet(evaluator) if kind == "nve" else NVTNoseHoover(.1, evaluator)
        sim = Simulation(state, SimulationContext(target_temp=300., constraints=[]), .001, [], ensemble)
        return sim, physical

    yield make
    gc.collect()
    cp.cuda.runtime.deviceSynchronize()
    cp.get_default_memory_pool().free_all_blocks()


def test_nep_reused_in_split_force_and_energy(make_plain):
    """A fresh energy evaluation recomputes valid forces in the same engine slot.
    同一输入下重新求能量时，原生力缓冲区仍提供正确的力。
    """
    from pydyn.forces import FORCES, POTENTIAL_ENERGY, ForceRegistry, LinearCombinationForceModel

    sim, model = make_plain("nve")
    reference, independent = make_plain("nve")
    total = LinearCombinationForceModel({"physical": model})
    evaluator = ForceEvaluator(ForceRegistry({POTENTIAL_ENERGY: total}, default_model=model))
    for fresh in (False, True):
        if fresh:
            for state in (sim.state, reference.state):
                state.local.r[0, 0] += 0.01
        independent.compute(reference.state)
        evaluate = evaluator.compute_fresh if fresh else evaluator.compute
        packet = evaluate(sim.state, None, [FORCES, POTENTIAL_ENERGY])
        assert model.evaluation_count == (3 if fresh else 1)
        for prop in (FORCES, POTENTIAL_ENERGY):
            cp.testing.assert_allclose(packet[prop], independent.results[prop], rtol=0, atol=1e-10)
        if not fresh:
            engine_buffer = model.results[FORCES].data.ptr
        assert packet[FORCES].data.ptr == engine_buffer


@pytest.mark.parametrize("kind", ["nve", "nhc"])
def test_plain_native_matches_unprepared_steps(make_plain, kind):
    (reference, _), (native, physical) = make_plain(kind), make_plain(kind)
    reference.initialize()
    native.initialize()
    before = native.state.copy()
    from pydyn.dynamics.compiler.npt import lower_program
    from pydyn.dynamics._resident_execution import native_support
    instructions, lowering_reason = lower_program(native)
    assert instructions is not None, lowering_reason
    assert native_support(native, instructions) is None
    report = native.prepare(backend="device")
    assert report["execution_type"] == "resident", report
    for name in ("local.r", "local.p", "box"):
        cp.testing.assert_array_equal(attrgetter(name)(before), attrgetter(name)(native.state))
    native.step = lambda: (_ for _ in ()).throw(AssertionError("Entered Python step"))
    reference.run(3)
    native.run(1)
    native.run(2)
    for name in ("local.r", "local.p", "box"):
        cp.testing.assert_allclose(attrgetter(name)(reference.state), attrgetter(name)(native.state), rtol=0, atol=1e-10)
    assert physical.evaluation_count > 0


def test_resident_berendsen_reprepare_constraints(make_plain):
    """Changing COM projection must keep resident NVT in sync with checked steps.
    增删质心投影后，常驻 NVT 的位置和动量应与受检执行一致。
    """
    from pydyn.constraints import RemoveCOMMomentum
    from pydyn.dynamics import NVTBerendsen

    reference, _ = make_plain("nve")
    device, _ = make_plain("nve")
    for sim in (reference, device):
        sim.ensemble = NVTBerendsen(.1, sim.ensemble.force_evaluator)
        # Stay away from the scaling limits so a stale DOF changes the result.
        sim.state.local.p *= (300. / sim.context.get_temperature(sim.state)) ** .5
        sim.initialize()
    for project in (False, True, False):
        for sim in (reference, device):
            sim.context.constraints[:] = [RemoveCOMMomentum()] if project else []
        reference.prepare(backend="checked")
        report = device.prepare(backend="device")
        assert report["execution_type"] == "resident", report
        reference.step()
        device.step()
        for field in ("local.r", "local.p"):
            cp.testing.assert_allclose(attrgetter(field)(device.state), attrgetter(field)(reference.state),
                                       rtol=0., atol=1e-10)


def _start_device_nhc(sim, route):
    from pydyn.dynamics import SimulationHook

    outputs = []

    class LogSteps(SimulationHook):
        def on_output(self, driver):
            outputs.append(driver.step_count)

    if route == "hybrid":
        sim.hooks.append(LogSteps())
    else:
        sim.attach(lambda driver: outputs.append(driver.step_count))
    sim.initialize()
    report = sim.prepare(backend="device")
    assert report["execution_type"] == route, report
    sim.step()
    return outputs


def _assert_nhc_reprepare_rejected(sim, physical, outputs):
    before = sim.state.copy()
    conditions, calls = sim.conditions, physical.evaluation_count
    with pytest.raises(ValueError, match="thermostat"):
        sim.prepare(backend="device")
    assert (sim.step_count, sim.time) == (1, sim.dt) and outputs == [1]
    assert sim.conditions is conditions and physical.evaluation_count == calls
    for field in ("local.r", "local.p", "box"):
        cp.testing.assert_array_equal(attrgetter(field)(sim.state), attrgetter(field)(before))
    np.testing.assert_equal(sim.state.nh_thermostat.state_dict(sim.state, conditions),
                            before.nh_thermostat.state_dict(before, conditions))


@pytest.mark.parametrize("route", ["resident", "hybrid"])
@pytest.mark.parametrize("initial_com", [False, True], ids=["add", "remove"])
def test_device_nhc_reprepare_rejects_incompatible_chain(make_plain, route, initial_com):
    """A new projection list cannot silently reuse a chain with different DOF.
    更改投影列表后，应在推进前拒绝自由度不匹配的温控链，并保留链历史。
    """
    from pydyn.constraints import RemoveCOMMomentum

    sim, physical = make_plain("nhc")
    original = [RemoveCOMMomentum()] if initial_com else []
    sim.context.constraints[:] = original
    outputs = _start_device_nhc(sim, route)
    sim.context.constraints[:] = [] if initial_com else [RemoveCOMMomentum()]
    _assert_nhc_reprepare_rejected(sim, physical, outputs)
    sim.context.constraints[:] = original
    report = sim.prepare(backend="device")
    assert report["execution_type"] == route, report
    sim.step()
    assert sim.step_count == 2 and outputs == [1, 2]


@pytest.mark.parametrize("route", ["resident", "hybrid"])
@pytest.mark.parametrize("kick_first", [False, True], ids=["thermostat-first", "kick-first"])
def test_device_nhc_reprepare_rejects_changed_reference(make_plain, route, kick_first):
    """Reject a different mass temperature before any kick, then resume or ramp.
    参考温度变化应在半踢前被拒绝。恢复原温度或沿用原参考温度升温应能续跑。
    """
    reference, _ = make_plain("nhc")
    sim, physical = make_plain("nhc")
    if kick_first:
        for driver in (reference, sim):
            ops = driver.ensemble.op_list
            ops[:] = [ops[i] for i in (1, 0, 2, 4, 3)]
    reference.prepare(backend="checked")
    reference.step()
    outputs = _start_device_nhc(sim, route)
    masses = sim.state.nh_thermostat.Q.copy()
    sim.context.target_temp = 450.
    _assert_nhc_reprepare_rejected(sim, physical, outputs)

    ramp = LinearRamp(300., 450., 0., 4 * sim.dt)
    for target, expected in ((300., 300.), (ramp, 375.)):
        reference.context.target_temp = sim.context.target_temp = target
        completed = sim.conditions
        report = sim.prepare(backend="device")
        assert report["execution_type"] == route, report
        assert sim.conditions is completed
        reference.step()
        sim.step()
        assert (sim.step_count, sim.time) == (reference.step_count, reference.time)
        assert sim.conditions.target_temp == expected
        assert sim.conditions.reference_target_temp == sim.state.nh_thermostat.reference_target_temp == 300.
        cp.testing.assert_array_equal(sim.state.nh_thermostat.Q, masses)
        for field in ("local.r", "local.p", "nh_thermostat.eta", "nh_thermostat.p_eta"):
            cp.testing.assert_allclose(attrgetter(field)(sim.state), attrgetter(field)(reference.state),
                                       rtol=0., atol=1e-10)
    assert outputs == [1, 2, 3]


@pytest.mark.parametrize("stale_device", [False, True], ids=["resident", "older-device-binary"])
def test_resident_npt_inactive_pressure_ramp_keeps_static_work(make_plain, monkeypatch, stale_device):
    from pydyn.dynamics import _native_device
    from pydyn.dynamics import BarostatConfig, MTTKNPT

    if stale_device:
        monkeypatch.delattr(_native_device, "active_axis_mtk", raising=False)
    reference, _ = make_plain("nve")
    native, _ = make_plain("nve")
    active = {"x": 1., "y": -1.}
    for sim, targets in ((reference, active),
                         (native, {**active, "z": LinearRamp(0., 1., 0., .01)})):
        config = BarostatConfig(("x", "y"), p_tau=.1)
        sim.ensemble = MTTKNPT(.1, config, sim.ensemble.force_evaluator)
        sim.context.target_stress = TargetStress(targets, unit="GPa")
    reference.initialize()
    report = native.prepare(backend="device")
    if stale_device:
        assert report["execution_type"] == "hybrid", report
        assert any("partial-axis MTK" in reason for reason in report["fallbacks"])
    else:
        assert report["execution_type"] == "resident", report
    assert native.state.mttk_barostat.static_external_work() is not None

    reference.run(4)
    native.run(4)
    for field in ("local.r", "local.p", "box"):
        cp.testing.assert_allclose(attrgetter(field)(native.state), attrgetter(field)(reference.state),
                                   rtol=0, atol=1e-10)
    cp.testing.assert_allclose(native.state.mttk_barostat.box_p, reference.state.mttk_barostat.box_p,
                               rtol=0, atol=1e-10)


@pytest.mark.parametrize("boundary", ["step", "observer", "prepare"])
def test_resident_npt_pressure_stage_matches_ordinary_steps(make_plain, boundary):
    from pydyn.dynamics import BarostatConfig, MTTKNPT

    reference, _ = make_plain("nve")
    native, _ = make_plain("nve")
    initial = TargetStress.constant({"x": 0., "y": 0.}, unit="GPa")
    fixed = TargetStress.constant({"x": 1., "y": -.5}, unit="GPa")
    ramp = TargetStress({"x": LinearRamp(.5, 2., 0., .005), "y": -.5}, unit="GPa")

    def change_target(sim):
        if sim.step_count == 1:
            sim.context.target_stress = ramp
        elif sim.step_count == 2:
            sim.context.target_stress = fixed

    for sim in (reference, native):
        sim.ensemble = MTTKNPT(.1, BarostatConfig(("x", "y"), p_tau=.1),
                               sim.ensemble.force_evaluator)
        sim.context.target_stress = initial
        if boundary == "observer":
            sim.attach(change_target)
        if boundary == "prepare":
            sim.run(1)
            sim.context.target_stress = fixed
        if sim is native:
            assert sim.prepare(backend="device")["execution_type"] == "resident"
        if boundary == "step":
            sim.step()
            sim.context.target_stress = fixed
            sim.step()
        sim.run(3 if boundary == "observer" else 2)

    assert native.step_count == reference.step_count and native.time == reference.time
    assert native.conditions.get_target_stress("x", "GPa") == pytest.approx(1.)
    assert float(native.state.mttk_barostat.reference_target_stress[0, 0]) == native.conditions.target_stress["x"]
    for field in ("local.r", "local.p", "box"):
        cp.testing.assert_allclose(attrgetter(field)(native.state), attrgetter(field)(reference.state),
                                   rtol=0, atol=1e-10)
    for name, fields in (("mttk_barostat", ("box_p", "xi", "p_xi", "reference_box")),
                         ("nh_thermostat", ("eta", "p_eta"))):
        for field in fields:
            cp.testing.assert_allclose(getattr(getattr(native.state, name), field),
                                       getattr(getattr(reference.state, name), field),
                                       rtol=0, atol=1e-10)


@pytest.mark.parametrize("y_stop", [1., 2.], ids=["equal", "different"])
def test_resident_npt_checks_live_coupled_ramps_at_prepare(make_plain, y_stop):
    from pydyn.dynamics import BarostatConfig, MTTKNPT

    sim, _ = make_plain("nve")
    sim.ensemble = MTTKNPT(.1, BarostatConfig(("x", "y"), couple="xy"),
                           sim.ensemble.force_evaluator)
    x_ramp = LinearRamp(0., 1., 0., .01)
    sim.context.target_stress = TargetStress({"x": x_ramp, "y": x_ramp}, unit="GPa")
    sim.initialize()
    sim.context.target_stress = TargetStress(
        {"x": x_ramp, "y": LinearRamp(0., y_stop, 0., .01)}, unit="GPa"
    )

    if y_stop != x_ramp.stop:
        before = sim.state.copy()
        with pytest.raises(ValueError, match="coupled|Coupled"):
            sim.prepare(backend="device")
        assert (sim.step_count, sim.time) == (0, 0.)
        for field in ("local.r", "local.p", "box"):
            cp.testing.assert_array_equal(attrgetter(field)(sim.state), attrgetter(field)(before))
        for field in ("box_p", "W", "R", "xi", "p_xi"):
            cp.testing.assert_array_equal(getattr(sim.state.mttk_barostat, field),
                                          getattr(before.mttk_barostat, field))
    else:
        report = sim.prepare(backend="device")
        assert report["execution_type"] == "resident", report
        sim.run(3)
        assert (sim.step_count, sim.time) == (3, 3 * sim.dt)
        targets = sim.conditions.target_stress
        assert targets["x"] == targets["y"] > 0.
        piston = sim.state.mttk_barostat
        cp.testing.assert_array_equal(piston.box_p[0], piston.box_p[1])


@pytest.mark.parametrize("reprepare", [False, True], ids=["continue", "prepare"])
def test_resident_npt_partial_and_full_pressure_updates(make_plain, reprepare):
    from pydyn.dynamics import BarostatConfig, MTTKNPT

    reference, _ = make_plain("nve")
    native, _ = make_plain("nve")
    y = LinearRamp(-.5, .5, 0., .01)
    x = LinearRamp(1., 2., 0., .01)
    for sim in (reference, native):
        sim.ensemble = MTTKNPT(.1, BarostatConfig(("x", "y"), p_tau=.1),
                               sim.ensemble.force_evaluator)
        sim.context.target_stress = TargetStress({"x": 1., "y": y}, unit="GPa")
    assert native.prepare(backend="device")["execution_type"] == "resident"
    reference.run(1)
    native.run(1)
    reference.context.target_stress = TargetStress({"x": x, "y": y}, unit="GPa")
    native.context.update_target_stress({"x": x}, unit="GPa")
    if reprepare:
        assert native.prepare(backend="device")["execution_type"] == "resident"
    reference.run(2)
    native.run(2)
    assert native.conditions.target_stress == reference.conditions.target_stress
    for field in ("local.r", "local.p", "box"):
        cp.testing.assert_allclose(attrgetter(field)(native.state), attrgetter(field)(reference.state),
                                   rtol=0, atol=1e-10)
    cp.testing.assert_allclose(native.state.mttk_barostat.box_p, reference.state.mttk_barostat.box_p,
                               rtol=0, atol=1e-10)

    # Replace the whole target on a resident trajectory, leaving active y unspecified.
    assert native.prepare(backend="device")["execution_type"] == "resident"
    clock = native.step_count, native.time
    accepted = native.conditions
    before = native.state.copy()
    native.context.target_stress = TargetStress({"x": x}, unit="GPa")
    with pytest.raises(ValueError, match="(?i)missing.*y"):
        if reprepare:
            native.prepare(backend="device")
        else:
            native.run(1)
    assert (native.step_count, native.time) == clock
    assert native.conditions is accepted
    for field in ("local.r", "local.p", "box"):
        cp.testing.assert_array_equal(attrgetter(field)(native.state), attrgetter(field)(before))
    for name in ("mttk_barostat", "nh_thermostat"):
        np.testing.assert_equal(getattr(native.state, name).state_dict(native.state, accepted),
                                getattr(before, name).state_dict(before, accepted))

    # Correct the incomplete input on the same simulation before any new step.
    native.context.target_stress = TargetStress({"x": x, "y": y}, unit="GPa")
    native.step()
    assert native.step_count == clock[0] + 1


def test_midstep_native_failure_locks_without_advancing_counters(make_plain):
    from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store
    from pydyn.dynamics.compiler.ir import literal
    sim, _ = make_plain('nve')
    overflow = PointwiseOp(PointwiseProgram((Store('r', literal(1e308) * literal(1e308)),)))
    sim.ensemble.op_list.insert(-1, (overflow, 1.))
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'resident', report
    with pytest.raises(ValueError, match='Geometry must be finite'):
        sim.run(1)
    assert sim._failed and sim.step_count == 0 and sim.time == 0.
    with pytest.raises(RuntimeError, match='fresh checkpoint'):
        sim.prepare(backend='device')


def test_class_evaluator_override_preserves_checked_force_composition(make_plain, monkeypatch):
    reference, _ = make_plain('nve')
    compiled, _ = make_plain('nve')
    original = ForceEvaluator.compute
    calls = []
    def doubled(self, *args, **kwargs):
        values = dict(original(self, *args, **kwargs))
        if 'forces' in values:
            values['forces'] = values['forces'] * 2.
            calls.append(1)
        return values
    monkeypatch.setattr(ForceEvaluator, 'compute', doubled)
    report = compiled.prepare(backend='device')
    assert report['execution_type'] != 'resident', report
    reference.run(3)
    compiled.run(3)
    assert calls
    for name in ("local.r", "local.p", "box"):
        cp.testing.assert_allclose(attrgetter(name)(reference.state), attrgetter(name)(compiled.state),
                                   rtol=0, atol=1e-10)


@pytest.mark.parametrize('compatibility', [False, True])
def test_operator_owned_nep_enters_resident(make_plain, compatibility):
    from pydyn.dynamics.ensembles.base import Ensemble
    reference, _ = make_plain('nve')
    sim, _ = make_plain('nve')
    evaluator = sim.ensemble.op_list[0][0].force_evaluator
    ensemble = Ensemble()
    ensemble.op_list = sim.ensemble.op_list
    sim.ensemble = ensemble
    if compatibility:
        # A valid but unused ensemble route must not replace the actual route.
        ensemble.force_evaluator = reference.ensemble.force_evaluator
    sim.initialize()
    before = sim.state.copy()
    report = sim.prepare(backend='device')
    assert report['execution_type'] == 'resident', report
    assert sim._execution_plan.resident_execution.binding.base is evaluator
    for name in ("local.r", "local.p", "box"):
        cp.testing.assert_array_equal(attrgetter(name)(sim.state), attrgetter(name)(before))
    sim.step = lambda: (_ for _ in ()).throw(AssertionError('Entered Python step'))
    reference.run(2)
    sim.run(2)
    for name in ("local.r", "local.p", "box"):
        cp.testing.assert_allclose(attrgetter(name)(sim.state), attrgetter(name)(reference.state),
                                   rtol=0, atol=1e-10)


def test_nep_guard_on_shared_views_before_device_preparation():
    """A larger master cannot substitute for the actual NEP request."""
    from pydyn.neighbors import NeighborRequest

    model = os.getenv("PYDYN_PAIRS_MODEL")
    library = os.getenv("PYDYN_PAIRS_LIBRARY")
    if not model or not library:
        pytest.skip("Set PYDYN_PAIRS_MODEL and PYDYN_PAIRS_LIBRARY")
    pytest.importorskip("pydyn.dynamics._native_device")
    physical = NEPForceModel(model, library=library, neighbor_backend="pydyn")
    atoms = (bulk("Si", "diamond", a=5.43, cubic=True) * (3, 3, 3)
             if physical.symbols == ["Si"] else bulk("GaN", "wurtzite", a=3.19, c=5.19) * (5, 5, 3))
    atoms.positions += np.random.default_rng(11).normal(0., .01, atoms.positions.shape)
    service = SharedNeighborList({
        "unguarded": physical.cutoff,
        "half": NeighborRequest(physical.neighbor_cutoff, "half"),
        "minimum": NeighborRequest(physical.neighbor_cutoff, image_mode="minimum", max_neighbors=128),
        "nep": physical.neighbor_request(),
        "other": physical.neighbor_cutoff + 1.,
    })
    state = State().from_atoms(atoms)
    state.local.p = cp.asarray(np.random.default_rng(123).normal(0, 3., (len(atoms), 3)))
    initial = state.copy()

    def simulation(current, provider):
        ensemble = NVTNoseHoover(.1, ForceEvaluator.from_model(provider))
        return Simulation(current, SimulationContext(target_temp=300., constraints=[]), .0001, [], ensemble)

    for name, reason in (("unguarded", "cutoff"), ("half", "full"), ("minimum", "images")):
        physical.neighbor_list = service.view(name)
        with pytest.raises(ValueError, match=reason):
            simulation(state, physical).prepare(backend="device")
        with pytest.raises(ValueError, match=reason):
            physical.compute_fresh(state)
        cp.testing.assert_array_equal(state.local.p, initial.local.p)
        cp.testing.assert_array_equal(state.local.r, initial.local.r)
        assert physical.evaluation_count == 0

    physical.neighbor_list = service.view("nep")
    reference = NEPForceModel(model, library=library, neighbor_backend="gpumd")
    reference.compute(initial)
    physical.compute(state)
    for prop, atol in (("potential_energy", 2e-5 * state.n_global), ("forces", 3e-4),
                       ("virial", 3e-5 * state.n_global)):
        cp.testing.assert_allclose(physical.results[prop], reference.results[prop], rtol=0, atol=atol)

    sim = simulation(state, physical)
    control = simulation(initial, NEPForceModel(model, library=library, neighbor_backend="pydyn"))
    report = sim.prepare(backend="device")
    assert report["execution_type"] == "resident", report
    sim.run(2)
    control.run(2)
    for field in ("local.r", "local.p"):
        cp.testing.assert_allclose(attrgetter(field)(state), attrgetter(field)(initial), rtol=0, atol=1e-10)


def test_enable_resident_saves_after_warmup(make_plain, tmp_path):
    """A monitor can bring a save forward inside a planned native chunk."""
    from pydyn.checkpoint import read_checkpoint_frame

    sim, _ = make_plain("nhc")
    target = tmp_path / "latest.npz"
    snapshots = []

    def monitor(current):
        if current.step_count == 2:
            current.checkpoint_every(3, target)
        else:
            snapshots.append(read_checkpoint_frame(target).step if target.exists() else None)

    def log(current):
        (tmp_path / "missing" / "temperature.tsv").write_text(str(current.time))

    sim.attach(monitor, interval=2)
    sim.attach(log, interval=7)
    assert sim.prepare(backend="device")["execution_type"] == "resident"
    with pytest.raises(FileNotFoundError):
        sim.run(7)
    assert sim.step_count == 7 and snapshots == [3, 3]
    assert read_checkpoint_frame(target).step == 6


def test_ordered_npt_native_split_and_reductions(make_plain):
    """Run a repeated thermostat and asymmetric pressure loops without Python probes."""
    from tests._ordered_npt import assert_frame, reference_frames, snapshot, split_simulation
    from pydyn.forces.properties import FORCES, VIRIAL

    source, physical = make_plain("nve")
    control, independent = make_plain("nve")
    sim = split_simulation(source.state, source.ensemble.force_evaluator)
    sim.initialize()

    def packet(r, box):
        control.state.local.r[:] = cp.asarray(r)
        control.state.box[:] = cp.asarray(box)
        independent.compute_fresh(control.state)
        return tuple(cp.asnumpy(independent.results[key]) for key in (FORCES, VIRIAL))

    expected = reference_frames(sim.state, packet)
    report = sim.prepare(backend="device")
    assert report["execution_type"] == "resident", report
    plan = sim._execution_plan
    assert plan.program[1].operator is plan.program[2].operator
    assert plan.program[1] is not plan.program[2]
    piston = ("piston_kinetic_before_scale", "piston_kinetic_after_scale")
    drive = (VIRIAL, "kinetic_virial")
    assert list(plan.reductions) == [
        (0, piston, 3), (1, ("kinetic_energy",), 6), (2, ("kinetic_energy",), 6),
        (3, drive, 1), (8, drive, 1), (9, ("kinetic_energy",), 3), (10, piston, 6),
    ]
    trace = [
        ("pressure_chain", 0, .5), ("thermostat", 1, .2), ("thermostat", 2, .3),
        ("force_request", 3, 0.), ("pressure_drive", 3, .5), ("momentum", 4, .5),
        ("position", 5, 1.), ("geometry_changed", 5, 0.), ("box", 6, 1.),
        ("geometry_changed", 6, 0.), ("force_request", 7, 0.), ("momentum", 7, .5),
        ("pressure_drive", 8, .5), ("thermostat", 9, .5), ("pressure_chain", 10, .5),
    ]
    for node, row, (kind, index, scale) in zip(
            plan.native_operator_program, report["operator_compilation"], trace, strict=True):
        assert node.source is plan.program[index]
        assert (row["kind"], row["operator_indices"], row["dt"]) == (kind, [index], sim.dt * scale)
    assert physical.evaluation_count == 0
    sim.step()
    assert physical.evaluation_count == 2
    assert_frame(snapshot(sim.state), expected[-1], atol=1e-10)
