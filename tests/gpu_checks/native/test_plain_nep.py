"""Real-GPU ordinary NEP trajectories; model and native library are supplied externally."""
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
    atoms = bulk("GaN", "wurtzite", a=3.19, c=5.19) * (5, 5, 3)

    def make(kind):
        state = State().from_atoms(atoms)
        state.p = cp.asarray(np.random.default_rng(123).normal(0, 3., (len(atoms), 3)))
        physical = NEPForceModel(model, library=library, neighbor_backend="pydyn")
        SharedNeighborList.bind({"nep": physical}, skin=.3)
        evaluator = ForceEvaluator.from_model(physical)
        ensemble = VelocityVerlet(evaluator) if kind == "nve" else NVTNoseHoover(.1, evaluator)
        sim = Simulation(state, SimulationContext(target_temp=300., constraints=[]), .001, [], ensemble)
        return sim, physical

    yield make
    gc.collect()
    cp.cuda.runtime.deviceSynchronize()
    cp.get_default_memory_pool().free_all_blocks()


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
    for name in ("r", "p", "box"):
        cp.testing.assert_array_equal(getattr(before, name), getattr(native.state, name))
    native.step = lambda: (_ for _ in ()).throw(AssertionError("Entered Python step"))
    reference.run(3)
    native.run(1)
    native.run(2)
    for name in ("r", "p", "box"):
        cp.testing.assert_allclose(getattr(reference.state, name), getattr(native.state, name), rtol=0, atol=1e-10)
    assert physical.evaluation_count > 0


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
    for field in ("r", "p", "box"):
        cp.testing.assert_allclose(getattr(native.state, field), getattr(reference.state, field),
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
    for field in ("r", "p", "box"):
        cp.testing.assert_allclose(getattr(native.state, field), getattr(reference.state, field),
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
        for field in ("r", "p", "box"):
            cp.testing.assert_array_equal(getattr(sim.state, field), getattr(before, field))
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
    for field in ("r", "p", "box"):
        cp.testing.assert_allclose(getattr(native.state, field), getattr(reference.state, field),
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
    for field in ("r", "p", "box"):
        cp.testing.assert_array_equal(getattr(native.state, field), getattr(before, field))
    for name in ("mttk_barostat", "nh_thermostat"):
        np.testing.assert_equal(getattr(native.state, name).state_dict(native.state, accepted),
                                getattr(before, name).state_dict(before, accepted))


def test_plain_packet_owns_totals_and_rechecks_displacement(make_plain):
    sim, _ = make_plain("nve")
    sim.prepare(backend="device")
    plan = sim._execution_plan.resident_execution
    assert plan.program.physical_checks and plan.program.physical_motion
    assert not plan.program.hotpp_native_bridge
    plan.refresh_at_current_step()
    builds = plan.neighbors.rebuild_count
    current = sim.state.r.copy()
    for move, rebuilds in ((.01, 0), (.149, 0), (.151, 1), (.16, 1)):
        sim.state.r[:] = current
        sim.state.r[0, 0] += move
        plan.refresh_at_current_step()
        assert plan.neighbors.rebuild_count == builds + rebuilds
        for key in ("force", "virial"):
            physical = plan.arrays["physical_" + key]
            total = plan.arrays[key]
            assert total.data.ptr != physical.data.ptr
            cp.testing.assert_array_equal(total, physical)
    sim.finalize()


def test_resident_topology_tracks_rebuilds_and_full_width_images(make_plain):
    sim, physical = make_plain("nve")
    if not hasattr(physical._lib, "pydyn_nep_topology_abi_version"):
        pytest.skip("requires the optional packed NEP library")
    _, checked = make_plain("nve")
    sim.prepare(backend="device")
    plan = sim._execution_plan.resident_execution
    if not hasattr(plan.program, "nep_topology_builds"):
        pytest.skip("requires the resident topology extension")
    origin = sim.state.r.copy()
    starts = []
    for step, displacement in enumerate((0., .025, .2, .21, .22)):
        sim.state.r[:] = origin
        sim.state.r[0, 1] += displacement
        if step >= 3:
            # This image cannot be encoded in four bits. Its original signed
            # int64 CSR shift must remain in use after a subsequent cache hit.
            sim.state.r[1] -= 21 * sim.state.box[0]
        plan.refresh_at_current_step()
        checked.compute_fresh(sim.state)
        for prop, key in (("forces", "physical_force"), ("virial", "physical_virial"),
                          ("potential_energy", "energy")):
            cp.testing.assert_allclose(plan.arrays[key], checked.results[prop], rtol=0, atol=1e-9)
        starts.append(plan.program.nep_topology_builds)
        assert starts[-1] == plan.neighbors.rebuild_count
    assert starts == [1, 1, 2, 3, 3]
    sim.finalize()


def _plain_npt(make_plain):
    from pydyn.dynamics import BarostatConfig, MTTKNPT

    sim, _ = make_plain("nve")
    sim.ensemble = MTTKNPT(.1, BarostatConfig.iso(1.), sim.ensemble.force_evaluator)
    sim.context.target_stress = TargetStress.constant(dict.fromkeys(("x", "y", "z"), 0.), unit="GPa")
    return sim


@pytest.mark.parametrize("field,committed,message", [
    ("r", 0, "Unnotified resident geometry mutation"),
    ("p", 1, "Non-finite resident momenta"),
])
def test_conditional_failure_stops_before_next_writer(make_plain, monkeypatch, field, committed, message):
    """Inject a device fault after the constraint, between the two force requests."""
    from pydyn.constraints import RemoveCOMMomentum
    from pydyn.dynamics import _resident_execution as resident

    sim = _plain_npt(make_plain)
    sim.context.constraints = [RemoveCOMMomentum()]
    original = resident.CapturedSegment
    # Only the constraint capture returns None in this plan. Append one
    # device write there without changing any public operator or schedule.
    def fault(array):
        cp.add(array, 1. if field == "r" else np.nan, out=array)

    fault(cp.zeros_like(sim.state.r))

    def capture_segment(module, warm, capture):
        def capture_with_fault():
            result = capture()
            if result is None:
                fault(getattr(sim.state, field))
            return result
        return original(module, warm, capture_with_fault)

    monkeypatch.setattr(resident, "CapturedSegment", capture_segment)
    report = sim.prepare(backend="device")
    if not report["conditional_graphs"]:
        pytest.skip("requires CUDA conditional graphs and kernel-only captures")
    plan = sim._execution_plan.resident_execution
    plan.refresh_at_current_step()
    initial_calls = plan.program.force_calls
    with pytest.raises(RuntimeError, match=message):
        sim.run(4)
    assert sim._failed
    assert sim.step_count == plan.program.committed_step == plan.program.conditional_steps == committed
    assert sim.time == committed * sim.dt
    assert plan.program.force_calls == initial_calls + 1
    with pytest.raises(RuntimeError, match="fresh"):
        sim.run(1)


@pytest.mark.parametrize("split_position", [False, True])
def test_conditional_chunk_stops_at_callbacks(make_plain, split_position):
    reference, native = _plain_npt(make_plain), _plain_npt(make_plain)
    seen = []

    def observe(current):
        if current is native:
            seen.append(current.step_count)
        current.state.r[0, 0] += .2

    for sim in (reference, native):
        if split_position:
            ops = sim.ensemble.op_list
            op, _ = ops[4]
            ops[4:5] = [(op, .4), (op, .6)]
        sim.attach(observe, interval=3)
    report = native.prepare(backend="device")
    assert report["execution_type"] == "resident", report
    reference.run(7)
    native.run(7)
    assert seen == [3, 6]
    assert native.step_count == reference.step_count == 7
    for field in ("r", "p", "box"):
        cp.testing.assert_allclose(getattr(native.state, field), getattr(reference.state, field),
                                   rtol=0, atol=1e-10)
    for (_, a), (_, b) in zip(native.state.iter_extensions(), reference.state.iter_extensions()):
        for name, value in vars(a).items():
            if isinstance(value, cp.ndarray):
                cp.testing.assert_allclose(value, getattr(b, name), rtol=0, atol=1e-10)
    plan = native._execution_plan
    program = plan.resident_execution.program
    assert program.instruction_dispatches == 7 * len(plan.native_operator_program)
    if report["conditional_graphs"]:
        # Two three-step graphs and a checked final single step.
        assert program.conditional_steps == 6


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
    for name in ('r', 'p', 'box'):
        cp.testing.assert_allclose(getattr(reference.state, name), getattr(compiled.state, name),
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
    for name in ('r', 'p', 'box'):
        cp.testing.assert_array_equal(getattr(sim.state, name), getattr(before, name))
    sim.step = lambda: (_ for _ in ()).throw(AssertionError('Entered Python step'))
    reference.run(2)
    sim.run(2)
    for name in ('r', 'p', 'box'):
        cp.testing.assert_allclose(getattr(sim.state, name), getattr(reference.state, name),
                                   rtol=0, atol=1e-10)
