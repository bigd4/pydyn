"""Real Simulation resumed from disk, on the CPU numpy backend.
在 CPU numpy 后端上，用真实的 Simulation 做磁盘续跑。

The review asked for a real disk -> fresh driver -> restore -> resume test, and the
blocker was that ``State`` was cupy-only, so no CPU test could construct a real
Simulation.  ``State`` can now switch its array module, so this walks the whole path
with the real driver: equilibrium, capture, save, rebuild, restore, continue, and
compare against a run that never stopped.

审阅要求真实的"磁盘 → 新 driver → 恢复 → 续跑"测试，而阻塞点是 ``State`` 只有 cupy 后端，
CPU 测试无法构造真实 Simulation。现在 ``State`` 可切换数组模块，因此这里用真实 driver 走完整
路径：平衡、采集、保存、重建、恢复、继续，并与一次没有中断的运行对比。
"""

import cupy as cp
import numpy as np
import pytest
from ase import Atoms

from pydyn import SimulationContext, state as pydyn_state
from pydyn.dynamics import (
    BeadForceEvaluator,
    PIMDNPT,
    PIMDNVT,
    RingPolymerInitializer,
    Simulation,
    build_signature,
    capture_checkpoint,
    capture_simulation,
    load_checkpoint,
    matching_signature,
    restore_simulation_checkpoint,
    save_checkpoint,
)
from pydyn.dynamics.pimd_verify import compare_trajectories
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension

from tests.test_pimd_ops import HarmonicProvider

STEPS_BEFORE = 6
STEPS_AFTER = 5
DT_PS = 5e-4
TOLERANCES = {
    "positions": 1e-4,
    "momenta": 1e-3,
    "centroid": 1e-4,
    "box": 1e-6,
    "clock_step": 0.0,
    "clock_time": 1e-12,
    "thermostat_draws": 0.0,
}

#: NPT additionally carries the piston's own counter and its dynamic state.
#: NPT 另带活塞自己的计数器与动态状态。
NPT_TOLERANCES = {
    "barostat_draws": 0.0,
    "barostat_velocity": 1e-6,
    "barostat_mass": 1e-6,
}


@pytest.fixture(autouse=True)
def numpy_backend():
    """Every test here uses the CPU backend and restores cupy afterwards."""
    with pydyn_state.use_backend("numpy"):
        yield


def _driver(
    atoms, *, initialize, dt_ps=DT_PS, ensemble_name="nvt", force_evaluator=None
):
    state = pydyn_state.State().from_atoms(atoms)
    xp = cp.get_array_module(state.r)
    extension = RingPolymerExtension(P=4, T_ref=300.0, nm_factor=xp.ones(4))
    state.register_extension(extension)
    context = SimulationContext(target_temp=300.0, constraints=[])
    if force_evaluator is None:
        force_evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
    if ensemble_name == "npt":
        from pydyn import TargetStress

        context = SimulationContext(
            target_temp=300.0,
            constraints=[],
            target_stress=TargetStress.constant(
                {"x": 0.0, "y": 0.0, "z": 0.0}, unit="GPa"
            ),
        )
        ensemble = PIMDNPT(
            force_evaluator, tau_t=0.1, tau_p=0.5, pressure=0.0, seed=7
        )
    else:
        ensemble = PIMDNVT(force_evaluator, tau=0.1, seed=7)
    initializer = (
        [RingPolymerInitializer(rng=xp.random.default_rng(7))] if initialize else []
    )
    simulation = Simulation(state, context, dt_ps, initializer, ensemble)
    if initialize:
        simulation.initialize()
    return simulation, ensemble, extension


def _atoms():
    return Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.9]],
                 cell=np.eye(3) * 10.0, pbc=True)


def _snapshot(simulation, ensemble, extension):
    values = {
        "positions": np.asarray(extension.bead_r),
        "momenta": np.asarray(extension.bead_p),
        "centroid": np.asarray(extension.bead_r).mean(axis=0),
        "clock_step": float(simulation.step_count),
        "clock_time": float(simulation.time),
        "thermostat_draws": float(getattr(ensemble.thermostat, "draws", 0)),
    }
    box = getattr(simulation.state, "box", None)
    if box is not None:
        values["box"] = np.asarray(box)
    barostat = getattr(ensemble, "barostat", None)
    if barostat is not None:
        values["barostat_draws"] = float(getattr(barostat, "draws", 0))
        values["barostat_velocity"] = float(getattr(barostat, "velocity", 0.0))
        mass = getattr(barostat, "mass", None)
        if mass is not None:
            values["barostat_mass"] = float(mass)
    return values


def test_a_run_resumed_from_disk_matches_one_that_never_stopped(tmp_path):
    """The end-to-end contract: the resume is a continuation, not a restart."""
    atoms = _atoms()

    reference, reference_ensemble, reference_extension = _driver(
        atoms, initialize=True
    )
    reference.run(STEPS_BEFORE + STEPS_AFTER)

    split, split_ensemble, split_extension = _driver(atoms, initialize=True)
    split.run(STEPS_BEFORE)
    signature = build_signature(split)
    payload = capture_simulation(split, signature=signature)
    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(payload, checkpoint)

    resumed, resumed_ensemble, resumed_extension = _driver(atoms, initialize=False)
    clock = restore_simulation_checkpoint(
        load_checkpoint(checkpoint), resumed,
        thermostat=resumed_ensemble.thermostat,
    )
    assert clock["step"] == STEPS_BEFORE
    resumed.run(STEPS_AFTER)

    gaps, failures = compare_trajectories(
        _snapshot(resumed, resumed_ensemble, resumed_extension),
        _snapshot(reference, reference_ensemble, reference_extension),
        TOLERANCES,
    )
    assert failures == [], (failures, gaps)
    assert gaps["clock_step"] == 0.0


def test_a_driver_with_a_different_timestep_is_refused(tmp_path):
    """Refusal must be driven by the real driver, not by a supplied dictionary."""
    atoms = _atoms()
    split, split_ensemble, split_extension = _driver(atoms, initialize=True)
    split.run(STEPS_BEFORE)
    payload = capture_checkpoint(
        split.state, split_extension,
        step=split.step_count, time=split.time,
        thermostat=split_ensemble.thermostat, signature=build_signature(split),
    )
    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(payload, checkpoint)

    wrong, wrong_ensemble, _wrong_extension = _driver(
        atoms, initialize=False, dt_ps=DT_PS * 2.0
    )
    with pytest.raises(ValueError, match="dt_ps"):
        restore_simulation_checkpoint(
            load_checkpoint(checkpoint), wrong,
            thermostat=wrong_ensemble.thermostat,
        )


def test_two_independent_builders_of_the_same_configuration_agree():
    """A source and a fresh driver must report the same signature."""
    atoms = _atoms()
    source, _ensemble, _extension = _driver(atoms, initialize=True)
    source.run(2)
    fresh, _fresh_ensemble, _fresh_extension = _driver(atoms, initialize=False)
    assert matching_signature(build_signature(source), build_signature(fresh)) == []


def test_a_different_temperature_is_refused(tmp_path):
    atoms = _atoms()
    split, split_ensemble, split_extension = _driver(atoms, initialize=True)
    split.run(STEPS_BEFORE)
    payload = capture_checkpoint(
        split.state, split_extension,
        step=split.step_count, time=split.time,
        thermostat=split_ensemble.thermostat, signature=build_signature(split),
    )
    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(payload, checkpoint)

    hot, hot_ensemble, _hot_extension = _driver(atoms, initialize=False)
    hot.context = SimulationContext(target_temp=600.0, constraints=[])
    with pytest.raises(ValueError, match="temperature"):
        restore_simulation_checkpoint(
            load_checkpoint(checkpoint), hot, thermostat=hot_ensemble.thermostat,
        )


class TestTheStrictEntryFindsTheNoiseOperatorsItself:
    """R1: a default call must not silently skip the noise stream.

    The drivers hold their random operators as attributes.  When the strict entry
    trusted a caller-supplied one instead, calling it the obvious way restored the
    arrays and the clock, reported success, and continued on a different noise
    stream.  The review measured 0.14 A in positions and 87 in momenta after five
    steps of exactly that.

    driver 自己持有随机算子。严格入口若只信调用方传的对象，按最自然方式调用会恢复数组与时钟、
    报告成功，却在另一条噪声流上继续。审阅实测五步后位置差 0.14 Å、动量差 87。
    """

    def test_a_default_call_restores_the_drivers_own_thermostat(self, tmp_path):
        atoms = _atoms()
        split, split_ensemble, split_extension = _driver(atoms, initialize=True)
        split.run(STEPS_BEFORE)
        payload = capture_simulation(split)
        save_checkpoint(payload, tmp_path / "ck")

        fresh, fresh_ensemble, _fresh_extension = _driver(atoms, initialize=False)
        assert fresh_ensemble.thermostat.draws == 0
        restore_simulation_checkpoint(load_checkpoint(tmp_path / "ck"), fresh)
        assert fresh_ensemble.thermostat.draws == split_ensemble.thermostat.draws

    def test_a_checkpoint_without_the_noise_block_is_refused(self, tmp_path):
        atoms = _atoms()
        split, _split_ensemble, split_extension = _driver(atoms, initialize=True)
        split.run(STEPS_BEFORE)
        payload = capture_checkpoint(
            split.state, split_extension,
            step=split.step_count, time=split.time,          # no thermostat
            signature=build_signature(split),
        )
        save_checkpoint(payload, tmp_path / "ck")

        fresh, _fresh_ensemble, _fresh_extension = _driver(atoms, initialize=False)
        with pytest.raises(ValueError, match="recorded no state"):
            restore_simulation_checkpoint(load_checkpoint(tmp_path / "ck"), fresh)

    def test_another_drivers_operator_is_refused(self, tmp_path):
        atoms = _atoms()
        split, split_ensemble, split_extension = _driver(atoms, initialize=True)
        split.run(STEPS_BEFORE)
        payload = capture_simulation(split)
        save_checkpoint(payload, tmp_path / "ck")

        fresh, _fresh_ensemble, _fresh_extension = _driver(atoms, initialize=False)
        bystander, bystander_ensemble, _ = _driver(atoms, initialize=False)
        with pytest.raises(ValueError, match="not the operator this driver runs"):
            restore_simulation_checkpoint(
                load_checkpoint(tmp_path / "ck"), fresh,
                thermostat=bystander_ensemble.thermostat,
            )
        assert bystander_ensemble.thermostat.draws == 0     # nothing was applied


class TestNptEndToEnd:
    """NPT cannot be covered by the NVT path: the piston has its own stream."""

    def test_an_npt_run_resumed_from_disk_matches_one_that_never_stopped(self, tmp_path):
        atoms = _atoms()
        reference, reference_ensemble, reference_extension = _driver(
            atoms, initialize=True, ensemble_name="npt"
        )
        reference.run(STEPS_BEFORE + STEPS_AFTER)

        split, split_ensemble, split_extension = _driver(
            atoms, initialize=True, ensemble_name="npt"
        )
        split.run(STEPS_BEFORE)
        payload = capture_simulation(split)
        save_checkpoint(payload, tmp_path / "ck")

        resumed, resumed_ensemble, resumed_extension = _driver(
            atoms, initialize=False, ensemble_name="npt"
        )
        restore_simulation_checkpoint(load_checkpoint(tmp_path / "ck"), resumed)

        # Both noise streams must have come back, not just the particle one.
        assert resumed_ensemble.thermostat.draws == split_ensemble.thermostat.draws
        assert resumed_ensemble.barostat.draws == split_ensemble.barostat.draws

        resumed.run(STEPS_AFTER)
        gaps, failures = compare_trajectories(
            _snapshot(resumed, resumed_ensemble, resumed_extension),
            _snapshot(reference, reference_ensemble, reference_extension),
            {**TOLERANCES, **NPT_TOLERANCES},
        )
        assert failures == [], (failures, gaps)


class TestDriverCaptureCannotOmitTheNoiseStream:
    """A3: the driver-level entry reads the operators instead of trusting the caller."""

    def test_capture_records_a_shared_thermostat_once_for_both_slots(self):
        atoms = _atoms()
        driver, ensemble, _extension = _driver(atoms, initialize=True)
        driver.run(STEPS_BEFORE)
        payload = capture_simulation(driver)
        slots = [i for i, (op, _) in enumerate(ensemble.op_list) if op is ensemble.thermostat]
        assert len(slots) == 2
        assert payload["operator_state"]["streams"] == [{
            "slots": slots,
            "state": {"seed": ensemble.thermostat.seed, "stream_id": 0, "draws": 2 * STEPS_BEFORE},
        }]

    def test_capture_simulation_derives_the_signature(self):
        from pydyn.dynamics import capture_simulation

        atoms = _atoms()
        driver, _ensemble, _extension = _driver(atoms, initialize=True)
        driver.run(2)
        payload = capture_simulation(driver)
        assert payload["signature"]["ensemble"] == "nvt"
        assert payload["signature"]["bead_count"] == 4

    def test_a_round_trip_through_the_public_entry_resumes(self, tmp_path):
        from pydyn.dynamics import capture_simulation

        atoms = _atoms()
        driver, _ensemble, _extension = _driver(atoms, initialize=True)
        driver.run(STEPS_BEFORE)
        save_checkpoint(capture_simulation(driver), tmp_path / "ck")

        fresh, _fresh_ensemble, _fresh_extension = _driver(atoms, initialize=False)
        clock = restore_simulation_checkpoint(load_checkpoint(tmp_path / "ck"), fresh)
        assert clock["step"] == STEPS_BEFORE


class TestObserverOnARealDriver:
    """The general observer path and the direct-ensemble path must agree.

    ``tests/test_pimd_ops.py`` calls the ensemble directly; the driver has its own
    cadence machinery.  A short real run is what shows the two describe the same
    numbers, and it is the connection the roadmap asks for.

    ``tests/test_pimd_ops.py`` 直接调系综；driver 有自己的节奏机制。只有一次短的真实运行能
    表明两者给出同样的数字。
    """

    def test_an_attached_callback_fires_on_its_cadence(self):
        atoms = _atoms()
        driver, _ensemble, _extension = _driver(atoms, initialize=True)
        seen = []
        driver.attach(lambda simulation: seen.append(simulation.step_count), interval=2)
        driver.run(6)
        # interval=2 over six steps: the cadence is the contract, not the exact phase.
        assert seen, "the callback never fired"
        assert len(seen) >= 3
        assert all(later > earlier for earlier, later in zip(seen, seen[1:]))

    def test_the_estimators_are_readable_from_a_callback(self):
        atoms = _atoms()
        driver, ensemble, _extension = _driver(atoms, initialize=True)
        samples = []

        def record(simulation):
            samples.append(ensemble.get_estimators(simulation.state, simulation.context))

        driver.attach(record, interval=1)
        driver.run(4)
        assert samples, "no estimator sample was taken"
        for entry in samples:
            assert "K_cv" in entry and "K_prim" in entry
            assert np.isfinite(float(np.asarray(entry["K_cv"])))

    def test_the_callback_sees_the_clock_the_driver_reports(self):
        atoms = _atoms()
        driver, _ensemble, _extension = _driver(atoms, initialize=True)
        seen = []
        driver.attach(lambda simulation: seen.append(float(simulation.time)), interval=1)
        driver.run(4)
        assert seen == sorted(seen)
        assert seen[-1] <= float(driver.time) + 1e-12


class _FailingAfter(HarmonicProvider):
    """Raises on the Nth force evaluation, to model a provider that dies mid-run."""

    def __init__(self, fail_at=10 ** 9, **kwargs):
        super().__init__(**kwargs)
        self.fail_at = fail_at

    def compute_fresh(self, state, context, properties):
        self.calls += 1
        if self.calls >= self.fail_at:
            raise RuntimeError("provider failed")
        return super().compute_fresh(state, context, properties)


class TestAFailedStepCannotBeCheckpointed:
    """必修1: a driver that failed mid-step holds a half step, not a checkpoint.

    The thermostat may already have drawn noise and moved the momenta while the clock
    still reports the previous step, so capturing it would produce a file that restores
    into a trajectory the neighbours never agreed on.

    在一步中途失败的 driver 处于"半步"：恒温器可能已抽噪声并改动动量，而时钟仍报上一步，
    采集它会产生一个恢复后与邻近步不一致的文件。
    """

    def test_a_failed_driver_is_marked_and_refuses_capture(self):
        from pydyn.dynamics import BeadForceEvaluator, capture_simulation

        atoms = _atoms()
        provider = _FailingAfter()
        state = pydyn_state.State().from_atoms(atoms)
        extension = RingPolymerExtension(P=4, T_ref=300.0, nm_factor=np.ones(4))
        state.register_extension(extension)
        evaluator = BeadForceEvaluator(
            provider, (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNVT(evaluator, tau=0.1, seed=7)
        simulation = Simulation(
            state, SimulationContext(target_temp=300.0, constraints=[]), DT_PS,
            [RingPolymerInitializer(rng=np.random.default_rng(7))], ensemble,
        )
        simulation.initialize()
        simulation.run(2)
        # Let the existing steps complete, then kill the very next force evaluation.
        provider.fail_at = provider.calls + 1
        with pytest.raises(RuntimeError, match="provider failed"):
            simulation.run(1)
        assert simulation._failed is True
        with pytest.raises(ValueError, match="has failed"):
            capture_simulation(simulation)

    def test_an_earlier_valid_record_still_restores(self, tmp_path):
        """A failure must not invalidate a checkpoint taken before it."""
        from pydyn.dynamics import capture_simulation

        atoms = _atoms()
        driver, _ensemble, _extension = _driver(atoms, initialize=True)
        driver.run(STEPS_BEFORE)
        save_checkpoint(capture_simulation(driver), tmp_path / "ck")
        driver._failed = True          # as if the next step had blown up

        fresh, _fresh_ensemble, _fresh_extension = _driver(atoms, initialize=False)
        clock = restore_simulation_checkpoint(load_checkpoint(tmp_path / "ck"), fresh)
        assert clock["step"] == STEPS_BEFORE


class TestObservedDriversAreOutsideTheCheckpointSurface:
    """An observer carries history the checkpoint does not capture."""

    def test_restore_refuses_a_driver_with_an_observer(self, tmp_path):
        from pydyn.dynamics import capture_simulation

        atoms = _atoms()
        driver, _ensemble, _extension = _driver(atoms, initialize=True)
        driver.run(STEPS_BEFORE)
        save_checkpoint(capture_simulation(driver), tmp_path / "ck")

        observed, _observed_ensemble, _observed_extension = _driver(
            atoms, initialize=False
        )
        observed.attach(lambda simulation: None, interval=1)
        with pytest.raises(ValueError, match="observers"):
            restore_simulation_checkpoint(load_checkpoint(tmp_path / "ck"), observed)


class TestTheDocumentedRecordingRecipeWorks:
    """必修3: the recipe in the example must be code that runs.

    The example told readers to call ``simulation.add_observer(recorder.observe)``, and
    neither exists, so the recipe could not work as written.

    示例让读者调用 ``simulation.add_observer(recorder.observe)``，而两者都不存在，
    因此那段配方照抄是跑不起来的。
    """

    def test_a_recorder_fed_from_a_callback_saves_what_it_sampled(self, tmp_path):
        from pydyn.dynamics import ScalarRecorder

        atoms = _atoms()
        driver, ensemble, _extension = _driver(atoms, initialize=True)
        recorder = ScalarRecorder(fields=("K_cv", "potential_energy", "p_cv"))

        def sample(simulation):
            values = ensemble.get_estimators(
                simulation.state, simulation.context
            )
            recorder.record(
                simulation.step_count, simulation.time,
                {"K_cv": values["K_cv"],
                 # The estimator calls it PE; the recorder calls it potential_energy.
                 # 估计量里叫 PE，记录器里叫 potential_energy。
                 "potential_energy": values["PE"], "p_cv": values["p_cv"]},
            )

        driver.attach(sample, interval=2)
        driver.run(6)

        assert len(recorder) >= 3
        series = recorder.series()
        assert set(series) == {"step", "time_ps", "K_cv", "potential_energy", "p_cv"}
        # The recorded clock is the driver's, not the callback's own bookkeeping.
        assert series["step"][-1] <= driver.step_count
        assert np.all(np.isfinite(series["K_cv"]))

        recorder.save(tmp_path / "series", {"run": "recipe"})
        loaded, meta = ScalarRecorder.load(tmp_path / "series")
        assert meta["complete"] is True
        assert loaded["step"].size == series["step"].size


class TestNptPressureTargetsThroughARealSimulation:
    """必修2 through the real driver, not through a declared context object."""

    def _npt(self, *, pressure=0.5, target=None):
        from pydyn import TargetStress

        atoms = _atoms()
        state = pydyn_state.State().from_atoms(atoms)
        extension = RingPolymerExtension(P=4, T_ref=300.0, nm_factor=np.ones(4))
        state.register_extension(extension)
        context_kwargs = {"target_temp": 300.0, "constraints": []}
        if target is not None:
            context_kwargs["target_stress"] = TargetStress.constant(
                target, unit="GPa"
            )
        ensemble = PIMDNPT(
            BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)),
            pressure=pressure, tau_t=0.1, tau_p=0.5, seed=7,
        )
        return Simulation(
            state, SimulationContext(**context_kwargs), DT_PS,
            [RingPolymerInitializer(rng=np.random.default_rng(7))], ensemble,
        )

    def test_no_context_target_initialises_and_steps(self):
        simulation = self._npt()
        simulation.initialize()
        simulation.run(1)
        assert simulation.step_count == 1

    def test_an_agreeing_target_initialises(self):
        simulation = self._npt(
            target={"x": 0.5, "y": 0.5, "z": 0.5}
        )
        simulation.initialize()
        assert simulation.step_count == 0

    def test_a_conflicting_target_is_refused_at_initialisation(self):
        simulation = self._npt(target={"x": 0.9, "y": 0.9, "z": 0.9})
        with pytest.raises(ValueError, match="must agree"):
            simulation.initialize()

    def test_an_anisotropic_target_is_refused_at_initialisation(self):
        simulation = self._npt(target={"x": 0.5, "y": 0.4, "z": 0.3})
        with pytest.raises(ValueError, match="anisotropic"):
            simulation.initialize()


class _FailingUpdater:
    """Writes part of a change, then raises -- a component commit failure."""

    def __init__(self):
        self.raised = False

    def update(self, state, conditions, step):
        state.r[0, 0] += 1.0
        self.raised = True
        raise RuntimeError("updater failed")


class _FailingCommitHook:
    """A hook whose after_step commit fails; records on_error calls."""

    def __init__(self, stage="after_step"):
        self.stage = stage
        self.errors = []

    def __getattr__(self, name):
        if name == self.stage:
            def fail(*args, **kwargs):
                raise RuntimeError("component commit failed")
            return fail
        raise AttributeError(name)

    def on_error(self, simulation, error):
        self.errors.append(error)


class TestComponentCommitFailuresLockTheDriver:
    """P1: the clock advancing does not mean every component has committed.

    Updaters and ``after_step`` hooks run *after* the clock advances and can change
    science state.  Their failure leaves the state half-committed, so it must lock the
    driver and call ``on_error`` -- unlike a pure observer failure, which happens after
    everything committed.

    时钟推进之后还有 updaters 与 ``after_step`` 钩子，它们能改变科学状态。它们失败会留下
    半提交状态，因此必须锁定 driver 并调用 ``on_error``——这一点与纯 observer 失败不同。
    """

    def test_a_failing_updater_locks_the_driver(self):
        atoms = _atoms()
        driver, _ensemble, _extension = _driver(atoms, initialize=True)
        updater = _FailingUpdater()
        driver.updaters.append(updater)
        with pytest.raises(RuntimeError, match="updater failed"):
            driver.step()
        assert updater.raised is True
        assert driver._failed is True
        with pytest.raises(RuntimeError, match="requires a fresh checkpoint restore"):
            driver.step()

    def test_a_failing_after_step_hook_locks_and_reports(self):
        atoms = _atoms()
        driver, _ensemble, _extension = _driver(atoms, initialize=True)
        hook = _FailingCommitHook("after_step")
        driver.hooks.append(hook)
        with pytest.raises(RuntimeError, match="component commit failed"):
            driver.step()
        assert driver._failed is True
        assert len(hook.errors) == 1, hook.errors
        with pytest.raises(RuntimeError, match="requires a fresh checkpoint restore"):
            driver.step()

    def test_a_pure_observer_failure_does_not_lock(self):
        """The step committed; only the output callback broke."""
        atoms = _atoms()
        driver, _ensemble, _extension = _driver(atoms, initialize=True)

        def broken(simulation):
            raise RuntimeError("observer failed")

        driver.attach(broken, interval=1)
        with pytest.raises(RuntimeError, match="observer failed"):
            driver.step()
        assert driver._failed is False
        assert driver.step_count == 1
