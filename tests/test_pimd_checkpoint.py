"""CPU tests for strict checkpoints.
严格检查点的 CPU 测试。

The load-bearing properties are "nothing is written until everything validates" and
"the clock and noise stream come back with the arrays".  A checkpoint that restores
coordinates but restarts the clock at zero, or that half-writes before refusing, is
worse than no checkpoint at all -- the run continues from a silent mixture.

关键性质是"校验全部通过之前不写任何东西"与"时钟和噪声流随数组一起回来"。只恢复坐标却在
零步重启时钟、或在拒绝前先写了一半的检查点，比没有检查点更糟——运行会从静默的混合物继续。
"""

from types import SimpleNamespace

import numpy as np
import pytest

from pydyn.dynamics.pimd_checkpoint import (
    FORMAT_VERSION,
    capture,
    load,
    restore,
    save,
    validate,
)

from tests.test_pimd_ops import N_ATOMS, _make_system


class _FakeThermostat:
    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed)


class _FakeBarostat:
    def __init__(self, seed=9):
        self.rng = np.random.default_rng(seed)
        self.velocity = 0.0
        self.mass = 100.0
        self.tau_p = 0.5


def _payload(P=2, step=42, time=0.021):
    """The supported surface is seeded noise sources; the opaque path is
    exercised explicitly where it is the subject of a test.
    支持面是带种子的噪声源；不透明路径只在以它为主题的测试里显式触发。
    """
    state, extension = _make_system(P)
    return capture(
        state, extension, step=step, time=time,
        thermostat=_SeededThermostat(seed=11),
        barostat=_SeededBarostat(seed=12),
        extra={"note": "round-trip"},
    ), state, extension


NVT_SIGNATURE = {
    "ensemble": "nvt",
    "bead_count": 2,
    "temperature": 300.0,
    "dt_ps": 5e-4,
    "propagator": "exact",
    "coupling": "rpmd",
    "tau": 0.1,
    # The schema now also requires the objects the configuration names; these tests
    # exercise the low-level path, so the values only have to be consistent.
    # schema 现在还要求配置所指对象的身份；这些测试走低层路径，因此取值只需自洽。
    "provider": "TestEvaluator",
    "operators": ["Kick@0.5", "Propagate:exact@0.5"],
}


class _SeededBarostat:
    """Counter-based piston, mirroring the production operator."""

    def __init__(self, seed=12):
        self.seed = int(seed)
        self.stream_id = 1
        self.draws = 0
        self.velocity = 0.0
        self.mass = 100.0
        self.tau_p = 0.5


class TestRoundTrip:
    def test_capture_and_restore_reproduce_the_state(self):
        payload, state, extension = _payload()
        before_r = np.array(extension.bead_r, copy=True)
        before_p = np.array(extension.bead_p, copy=True)

        extension.bead_r = extension.bead_r * 0.0      # disturb the target
        extension.bead_p = extension.bead_p * 0.0

        clock = restore(payload, state, extension,
                        thermostat=_SeededThermostat(seed=11),
                        barostat=_SeededBarostat(seed=12))
        assert clock == {"step": 42, "time": pytest.approx(0.021)}
        assert np.allclose(extension.bead_r, before_r)
        assert np.allclose(extension.bead_p, before_p)

    def test_the_state_and_beads_agree_after_restore(self):
        payload, state, extension = _payload()
        restore(payload, state, extension)
        assert extension.centroid_mismatch(state) == (0.0, 0.0)

    def test_a_saved_checkpoint_round_trips_through_disk(self):
        import tempfile
        payload, state, extension = _payload()
        with tempfile.TemporaryDirectory() as directory:
            save(payload, directory)
            reloaded = load(directory)
        assert reloaded["version"] == FORMAT_VERSION
        assert reloaded["clock"] == payload["clock"]
        for name in ("r", "p", "box"):
            assert np.array_equal(reloaded["state"][name], payload["state"][name])
        for name in ("bead_r", "bead_p"):
            assert np.array_equal(
                reloaded["extension"][name], payload["extension"][name]
            )

    def test_a_second_save_does_not_overwrite(self):
        import tempfile
        payload, _, _ = _payload()
        with tempfile.TemporaryDirectory() as directory:
            save(payload, directory)
            with pytest.raises(FileExistsError):
                save(payload, directory)


class TestRefusal:
    def test_a_version_mismatch_is_refused(self):
        payload, state, extension = _payload()
        payload["version"] = FORMAT_VERSION + 1
        with pytest.raises(ValueError, match="does not match"):
            restore(payload, state, extension)

    def test_a_bead_count_mismatch_is_refused(self):
        payload, state, extension = _payload(P=2)
        other_state, other_extension = _make_system(3)
        with pytest.raises(ValueError, match="beads cannot be re-interpreted"):
            restore(payload, other_state, other_extension)

    def test_a_reference_temperature_mismatch_is_refused(self):
        payload, state, extension = _payload()
        extension.T_ref = extension.T_ref * 1.5
        with pytest.raises(ValueError, match="T_ref differs"):
            restore(payload, state, extension)

    def test_a_missing_section_is_refused(self):
        payload, state, extension = _payload()
        del payload["extension"]
        with pytest.raises(ValueError, match="no 'extension' section"):
            restore(payload, state, extension)

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_a_non_finite_capture_is_refused(self, bad):
        state, extension = _make_system(2)
        extension.bead_r = extension.bead_r.copy()
        extension.bead_r[0, 0, 0] = bad
        with pytest.raises(ValueError, match="non-finite"):
            capture(state, extension, step=0, time=0.0)

    def test_nothing_is_written_when_validation_fails(self):
        """A half-restored state that looks resumable is the failure mode."""
        payload, state, extension = _payload()
        extension.bead_r = extension.bead_r * 0.0
        scrambled = extension.bead_r.copy()
        payload["extension"]["P"] = extension.P + 1       # now invalid
        with pytest.raises(ValueError):
            restore(payload, state, extension)
        assert np.array_equal(extension.bead_r, scrambled)

    def test_validate_alone_touches_nothing(self):
        payload, state, extension = _payload()
        before = np.array(state.r, copy=True)
        state.r = state.r * 0.0
        scrambled = np.array(state.r, copy=True)
        state.r = before
        validate(payload, state, extension)
        assert np.array_equal(state.r, before)
        assert not np.array_equal(state.r, scrambled)


class TestNoInstantiation:
    def test_the_payload_contains_only_arrays_and_plain_scalars(self):
        payload, _, _ = _payload()
        for section in ("state", "extension"):
            for name, value in payload[section].items():
                assert isinstance(
                    value, (np.ndarray, int, float, str)
                ), (section, name, type(value))

    def test_an_unknown_random_source_kind_is_refused(self):
        payload, state, extension = _payload()
        payload["thermostat"] = {"rng": {"kind": "something-else", "state": []}}
        target = _FakeThermostat()
        target.seed = None
        with pytest.raises(ValueError, match="opaque generator state"):
            restore(payload, state, extension, thermostat=target)
        with pytest.raises(ValueError, match="unknown random source"):
            from pydyn.dynamics.pimd_checkpoint import _check_operator_state

            _check_operator_state(target, payload["thermostat"], allow_opaque=True)


class _SeededThermostat:
    """Mirrors the PILE operator: a counter, not an opaque generator."""

    def __init__(self, seed=11, stream_id=0):
        self.seed = int(seed)
        self.stream_id = int(stream_id)
        self.draws = 0


class TestCounterBasedNoise:
    """A ``(seed, draws)`` record is what makes a resume exact.

    Serialising the generator's internal state worked on NumPy and failed on CuPy
    three different ways, and a resumed run that quietly draws fresh noise produces
    a healthy trajectory that is not the continuation.  The counter is portable and
    is the record of record when the operator has a seed.

    序列化生成器内部状态在 NumPy 上可用、在 CuPy 上以三种方式失败，而悄悄重抽噪声的续跑会
    产出看似正常却不是延续的轨迹。计数器可移植，是算子有种子时的首选记录。
    """

    def test_the_counter_is_recorded_instead_of_the_generator(self):
        state, extension = _make_system(2)
        thermostat = _SeededThermostat(seed=11)
        thermostat.draws = 7
        payload = capture(state, extension, step=3, time=0.0,
                          thermostat=thermostat)
        assert payload["thermostat"] == {"seed": 11, "stream_id": 0, "draws": 7}

    def test_restoring_sets_the_draw_index(self):
        state, extension = _make_system(2)
        payload = capture(state, extension, step=3, time=0.0,
                          thermostat=_SeededThermostat(seed=11))
        payload["thermostat"]["draws"] = 42
        target = _SeededThermostat(seed=11)
        restore(payload, state, extension, thermostat=target)
        assert target.draws == 42

    def test_a_seeded_record_needs_a_seeded_target(self):
        """Silently drawing fresh noise is the failure this exists to prevent."""
        state, extension = _make_system(2)
        payload = capture(state, extension, step=0, time=0.0,
                          thermostat=_SeededThermostat(seed=11))
        unseeded = _FakeThermostat()
        unseeded.seed = None
        with pytest.raises(ValueError, match="random mode cannot be changed"):
            restore(payload, state, extension, thermostat=unseeded)


class TestCounterSurvivesDisk:
    """The counter has to come back through ``save``/``load``, not just in memory.

    It did not: the serialiser only knew about the opaque generator form and
    dropped the ``seed``/``draws`` block, so a resumed run drew fresh noise and
    diverged while every in-memory test passed.

    计数器必须能通过 ``save``/``load`` 回来，而不只是在内存里。它当初没有：序列化器只认不透明
    生成器形式，把 ``seed``/``draws`` 块丢掉了，于是续跑重抽噪声并发散，而所有内存内测试全过。
    """

    def test_the_counter_round_trips_through_disk(self):
        import tempfile
        state, extension = _make_system(2)
        thermostat = _SeededThermostat(seed=13)
        thermostat.draws = 5
        payload = capture(state, extension, step=5, time=0.0,
                          thermostat=thermostat)
        with tempfile.TemporaryDirectory() as directory:
            save(payload, directory)
            reloaded = load(directory)
        assert reloaded["thermostat"] == {"seed": 13, "stream_id": 0, "draws": 5}

    def test_a_restored_counter_matches_after_disk(self):
        import tempfile
        state, extension = _make_system(2)
        payload = capture(state, extension, step=5, time=0.0,
                          thermostat=_SeededThermostat(seed=13))
        payload["thermostat"]["draws"] = 99
        with tempfile.TemporaryDirectory() as directory:
            save(payload, directory)
            reloaded = load(directory)
        target = _SeededThermostat(seed=13)
        restore(reloaded, state, extension, thermostat=target)
        assert target.draws == 99


class TestConfigurationIdentity:
    """R3: the same shape is not the same system."""

    @pytest.mark.parametrize(
        "field, mutate",
        [
            ("mass", lambda s: setattr(s, "m", s.m * 2.0)),
            ("atomic_number", lambda s: setattr(s, "atomic_number", s.atomic_number * 0 + 99)),
            ("pbc", lambda s: setattr(s, "pbc", ~np.asarray(s.pbc))),
        ],
    )
    def test_a_different_physical_system_is_refused(self, field, mutate):
        payload, state, extension = _payload()
        mutate(state)
        with pytest.raises(ValueError, match=field):
            restore(payload, state, extension)

    def test_a_different_virtual_mass_factor_is_refused(self):
        payload, state, extension = _payload()
        extension.nm_factor = extension.nm_factor * 3.0
        with pytest.raises(ValueError, match="nm_factor"):
            restore(payload, state, extension)

    def test_the_refusal_happens_before_any_write(self):
        payload, state, extension = _payload()
        extension.bead_r = extension.bead_r * 0.0
        scrambled = np.array(extension.bead_r, copy=True)
        state.m = state.m * 2.0
        with pytest.raises(ValueError):
            restore(payload, state, extension)
        assert np.array_equal(extension.bead_r, scrambled)


class TestLateFailuresDoNotWrite:
    """R4: everything that can fail is checked before the first write."""

    def test_a_seed_mismatch_leaves_the_arrays_untouched(self):
        state, extension = _make_system(2)
        payload = capture(state, extension, step=1, time=0.0,
                          thermostat=_SeededThermostat(seed=11))
        extension.bead_r = extension.bead_r * 0.0
        scrambled = np.array(extension.bead_r, copy=True)
        target = _SeededThermostat(seed=99)         # different seed
        with pytest.raises(ValueError, match="seed"):
            restore(payload, state, extension, thermostat=target)
        assert np.array_equal(extension.bead_r, scrambled)
        assert target.draws == 0

    @pytest.mark.parametrize("bad_step", ["bad", -1])
    def test_a_bad_clock_leaves_the_arrays_untouched(self, bad_step):
        payload, state, extension = _payload()
        payload["clock"]["step"] = bad_step
        extension.bead_r = extension.bead_r * 0.0
        scrambled = np.array(extension.bead_r, copy=True)
        with pytest.raises(ValueError, match="clock"):
            restore(payload, state, extension)
        assert np.array_equal(extension.bead_r, scrambled)

    def test_a_non_finite_clock_is_refused(self):
        payload, state, extension = _payload()
        payload["clock"]["time"] = float("nan")
        with pytest.raises(ValueError, match="clock"):
            restore(payload, state, extension)


class TestNPTNoiseIsSeeded:
    """R5: the public seed must reach both random operators."""

    def test_the_barostat_is_seeded_too(self):
        from pydyn.dynamics.beadforce import BeadForceEvaluator
        from pydyn.dynamics.ensembles.pimd import PIMDNPT
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL

        from tests.test_pimd_ops import HarmonicProvider

        state, extension = _make_system(2)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNPT(evaluator, pressure=0.0, seed=123)
        assert ensemble.thermostat.seed == 123
        assert ensemble.barostat.seed == 123


class _FakeSimulation:
    """Minimal driver-shaped object: state, clock, cache hook."""

    def __init__(self, state):
        self.state = state
        self.step_count = 0
        self.time = 0.0
        self.invalidated = 0

    def invalidate_caches(self):
        self.invalidated += 1


class TestDriverClock:
    """R6: restoring arrays and returning a clock is not resuming."""

    def test_the_driver_clock_is_applied(self):
        from pydyn.dynamics.pimd_checkpoint import restore_simulation

        payload, state, extension = _payload(step=42, time=0.021)
        state.get_extension = lambda name, required=False: extension
        simulation = _FakeSimulation(state)
        simulation.ensemble = SimpleNamespace(
            thermostat=_SeededThermostat(seed=11),
            barostat=_SeededBarostat(seed=12),
        )
        clock = restore_simulation(payload, simulation, strict=False)
        assert clock == {"step": 42, "time": pytest.approx(0.021)}
        assert simulation.step_count == 42
        assert simulation.time == pytest.approx(0.021)
        assert simulation.invalidated == 1

    def test_a_state_without_the_extension_is_refused(self):
        from pydyn.dynamics.pimd_checkpoint import restore_simulation

        payload, state, _extension = _payload()
        state.get_extension = lambda name, required=False: None
        with pytest.raises(ValueError, match="ring-polymer extension"):
            restore_simulation(payload, _FakeSimulation(state))


class TestGeneratorMismatchIsRefusedBeforeWriting:
    """R2: ``hasattr`` is not a validation.

    A PCG64 checkpoint restored into a Philox generator passed the old pre-check,
    then the state assignment raised -- after r, p and the beads had been written.
    The check now applies the recorded state for real and puts the generator back.
    一个 PCG64 检查点恢复到 Philox 目标时通过了旧的预检，随后状态赋值才抛错——而 r、p、bead
    已经写好了。现在改为真的应用一次再把生成器放回。
    """

    def test_a_cross_generator_state_is_refused(self):
        import numpy as np

        from pydyn.dynamics.pimd_checkpoint import _check_operator_state

        source = np.random.default_rng(np.random.PCG64(1))
        target = np.random.default_rng(np.random.Philox(2))
        fresh, extension = _make_system(2)
        payload = capture(fresh, extension, step=0, time=0.0)
        # Build the block by hand: capture would serialise a seeded operator.
        payload["thermostat"] = {
            "rng": {"kind": "property", "state": source.bit_generator.state}
        }
        operator = SimpleNamespace(rng=target, seed=None)
        with pytest.raises(ValueError, match="cannot be applied"):
            _check_operator_state(operator, payload["thermostat"], allow_opaque=True)

    def test_the_target_generator_is_left_untouched(self):
        import numpy as np

        from pydyn.dynamics.pimd_checkpoint import _check_operator_state

        source = np.random.default_rng(np.random.PCG64(7))
        target = np.random.default_rng(np.random.PCG64(2))
        before = target.bit_generator.state["state"]["state"]
        payload_block = {
            "rng": {"kind": "property", "state": source.bit_generator.state}
        }
        operator = SimpleNamespace(rng=target, seed=None)
        _check_operator_state(operator, payload_block, allow_opaque=True)
        after = target.bit_generator.state["state"]["state"]
        assert int(before) == int(after), "the trial must be undone"

    def test_a_negative_draw_count_is_refused(self):
        from pydyn.dynamics.pimd_checkpoint import _check_operator_state

        operator = SimpleNamespace(seed=11, stream_id=0, draws=0)
        with pytest.raises(ValueError, match="non-negative int"):
            _check_operator_state(operator, {"seed": 11, "stream_id": 0, "draws": -1})

    def test_a_bad_draw_count_does_not_touch_the_state(self):
        payload, state, extension = _payload()
        payload["thermostat"] = {"seed": 11, "stream_id": 0, "draws": -5}
        extension.bead_r = extension.bead_r * 0.0
        scrambled = np.array(extension.bead_r, copy=True)
        target = _SeededThermostat(seed=11)
        with pytest.raises(ValueError):
            restore(payload, state, extension, thermostat=target)
        assert np.array_equal(extension.bead_r, scrambled)
        assert target.draws == 0


class TestResumeLifecycle:
    """R3: restoring into a fresh driver is not enough if it will re-initialize.

    ``_initialized`` is False on a newly built Simulation, so the next step runs
    the initializer and re-draws the beads over whatever was restored.
    ``_initialized`` 在新建 Simulation 上为 False，下一步会跑初始化器并重抽 bead，覆盖恢复结果。
    """

    @staticmethod
    def _driver(state, initializer=None, initialized=False):
        driver = _FakeSimulation(state)
        driver.initializer = initializer or []
        driver._initialized = initialized
        # The core checks always run now, so the driver must carry the operator the
        # payload recorded; a driver without one is correctly refused.
        # 核心检查现在总是执行，因此 driver 必须持有载荷记录的算子；没有的会被正确拒绝。
        driver.ensemble = SimpleNamespace(
            thermostat=_SeededThermostat(seed=11),
            barostat=_SeededBarostat(seed=12),
        )
        return driver

    def test_a_fresh_driver_with_initializers_is_refused(self):
        from pydyn.dynamics.pimd_checkpoint import restore_simulation

        payload, state, extension = _payload()
        state.get_extension = lambda name, required=False: extension
        driver = self._driver(state, initializer=[object()])
        with pytest.raises(ValueError, match="initializer"):
            restore_simulation(payload, driver)

    def test_a_fresh_driver_without_initializers_is_accepted(self):
        from pydyn.dynamics.pimd_checkpoint import restore_simulation

        payload, state, extension = _payload(step=7, time=0.0035)
        state.get_extension = lambda name, required=False: extension
        driver = self._driver(state, initializer=[])
        clock = restore_simulation(payload, driver, strict=False)
        assert clock["step"] == 7
        assert driver.step_count == 7

    def test_an_already_initialized_driver_is_accepted(self):
        from pydyn.dynamics.pimd_checkpoint import restore_simulation

        payload, state, extension = _payload(step=4, time=0.002)
        state.get_extension = lambda name, required=False: extension
        driver = self._driver(state, initializer=[object()], initialized=True)
        clock = restore_simulation(payload, driver, strict=False)
        assert clock["step"] == 4

    def test_the_refusal_happens_before_any_write(self):
        from pydyn.dynamics.pimd_checkpoint import restore_simulation

        payload, state, extension = _payload()
        state.get_extension = lambda name, required=False: extension
        extension.bead_r = extension.bead_r * 0.0
        scrambled = np.array(extension.bead_r, copy=True)
        driver = self._driver(state, initializer=[object()])
        with pytest.raises(ValueError):
            restore_simulation(payload, driver)
        assert np.array_equal(extension.bead_r, scrambled)
        assert driver.step_count == 0


class TestRandomModeIdentity:
    """R1: restoring a generator state into a seeded operator does nothing.

    A seeded PILE ignores ``self.rng`` and draws from (seed, stream, draws), so an
    opaque state applied to it is accepted and never used -- the next step runs on a
    different stream while the checkpoint looked fine.
    带种子的 PILE 忽略 ``self.rng``，改用 (seed, stream, draws)；把不透明状态装进去会被接受
    且永不使用——下一步跑在另一条流上，而检查点看起来没问题。
    """

    def test_opaque_into_seeded_is_refused(self):
        import numpy as np

        from pydyn.dynamics.pimd_checkpoint import _check_operator_state

        source = np.random.default_rng(np.random.PCG64(3))
        operator = SimpleNamespace(
            rng=np.random.default_rng(5), seed=7, stream_id=0, draws=0
        )
        with pytest.raises(ValueError, match="opaque generator state"):
            _check_operator_state(
                operator,
                {"rng": {"kind": "property", "state": source.bit_generator.state}},
            )
        with pytest.raises(ValueError, match="random mode"):
            _check_operator_state(
                operator,
                {"rng": {"kind": "property", "state": source.bit_generator.state}},
                allow_opaque=True,
            )

    def test_seeded_into_opaque_is_refused(self):
        from pydyn.dynamics.pimd_checkpoint import _check_operator_state

        operator = SimpleNamespace(rng=object(), seed=None)
        with pytest.raises(ValueError, match="random mode"):
            _check_operator_state(operator, {"seed": 7, "stream_id": 0, "draws": 0})

    def test_the_same_mode_is_accepted(self):
        from pydyn.dynamics.pimd_checkpoint import _check_operator_state

        operator = SimpleNamespace(seed=7, stream_id=0, draws=0)
        _check_operator_state(operator, {"seed": 7, "stream_id": 0, "draws": 3})

    def test_the_refusal_happens_before_any_write(self):
        import numpy as np

        payload, state, extension = _payload()
        state.get_extension = lambda name, required=False: extension
        extension.bead_r = extension.bead_r * 0.0
        scrambled = np.array(extension.bead_r, copy=True)
        # A seeded record restored into an unseeded thermostat.
        payload["thermostat"] = {"seed": 11, "stream_id": 0, "draws": 0}
        target = _FakeThermostat()
        target.seed = None
        with pytest.raises(ValueError, match="random mode"):
            restore(payload, state, extension, thermostat=target)
        assert np.array_equal(extension.bead_r, scrambled)


class TestPistonFieldsPreparedBeforeCommit:
    """R2: every piston field is converted and validated before anything is written."""

    @pytest.mark.parametrize(
        "field, value",
        [("mass", "bad"), ("mass", float("nan")), ("mass", -1.0),
         ("velocity", "bad"), ("velocity", float("inf")),
         ("tau_p", 0.0)],
    )
    def test_an_invalid_piston_field_leaves_the_state_untouched(self, field, value):
        import numpy as np

        payload, state, extension = _payload()
        state.get_extension = lambda name, required=False: extension
        payload["barostat"] = {
            "velocity": 0.0, "mass": 100.0, "tau_p": 0.5,
            "rng": None,
        }
        payload["barostat"][field] = value
        extension.bead_r = extension.bead_r * 0.0
        scrambled = np.array(extension.bead_r, copy=True)

        barostat = _FakeBarostat()
        barostat.mass = 100.0
        with pytest.raises(ValueError):
            restore(payload, state, extension, barostat=barostat)
        assert np.array_equal(extension.bead_r, scrambled)
        assert barostat.mass == 100.0


class TestRunSignature:
    """A strict restore freezes everything that changes the trajectory."""

    def test_a_signature_mismatch_is_refused_before_writing(self):
        state, extension = _make_system(2)
        payload = capture(
            state, extension, step=1, time=0.0,
            thermostat=_SeededThermostat(seed=11),
            signature={"dt_ps": 5e-4, "bead_count": 2, "temperature": 300.0},
        )
        extension.bead_r = extension.bead_r * 0.0
        scrambled = np.array(extension.bead_r, copy=True)
        with pytest.raises(ValueError, match="dt_ps"):
            restore(
                payload, state, extension,
                thermostat=_SeededThermostat(seed=11),
                signature={"dt_ps": 1e-3, "bead_count": 2, "temperature": 300.0},
            )
        assert np.array_equal(extension.bead_r, scrambled)

    def test_a_missing_field_is_refused(self):
        state, extension = _make_system(2)
        payload = capture(
            state, extension, step=0, time=0.0,
            thermostat=_SeededThermostat(seed=11),
            signature={"dt_ps": 5e-4},
        )
        with pytest.raises(ValueError, match="did not freeze 'temperature'"):
            restore(
                payload, state, extension,
                thermostat=_SeededThermostat(seed=11),
                signature={"dt_ps": 5e-4, "temperature": 300.0},
            )

    def test_an_unknown_field_is_refused(self):
        state, extension = _make_system(2)
        payload = capture(
            state, extension, step=0, time=0.0,
            thermostat=_SeededThermostat(seed=11),
            signature={"dt_ps": 5e-4, "made_up_field": 1},
        )
        with pytest.raises(ValueError, match="unknown signature field"):
            restore(payload, state, extension, thermostat=_SeededThermostat(seed=11))

    def test_a_matching_signature_passes(self):
        state, extension = _make_system(2)
        signature = {"dt_ps": 5e-4, "bead_count": 2}
        payload = capture(
            state, extension, step=3, time=0.001,
            thermostat=_SeededThermostat(seed=11), signature=signature,
        )
        clock = restore(
            payload, state, extension,
            thermostat=_SeededThermostat(seed=11), signature=signature,
        )
        assert clock["step"] == 3


class TestSupportedSurface:
    """Opaque generator states are outside the supported surface."""

    def test_an_opaque_source_is_refused_by_default(self):
        import numpy as np

        from pydyn.dynamics.pimd_checkpoint import _check_operator_state

        source = np.random.default_rng(np.random.PCG64(1))
        operator = SimpleNamespace(rng=np.random.default_rng(2), seed=None)
        with pytest.raises(ValueError, match="opaque generator state"):
            _check_operator_state(
                operator,
                {"rng": {"kind": "property", "state": source.bit_generator.state}},
            )

    def test_the_supported_error_says_what_to_do(self):
        from pydyn.dynamics.pimd_checkpoint import _check_operator_state

        operator = SimpleNamespace(rng=object(), seed=None)
        with pytest.raises(ValueError, match="seeded operator"):
            _check_operator_state(operator, {"rng": {"kind": "property", "state": {}}})


class TestRollbackFailureIsLoud:
    """A failed rollback leaves the operator unknown: say so, do not swallow."""

    def test_a_failed_rollback_raises(self, monkeypatch):
        import numpy as np

        import pydyn.dynamics.pimd_checkpoint as module

        source = np.random.default_rng(np.random.PCG64(5))
        target = np.random.default_rng(np.random.Philox(6))
        operator = SimpleNamespace(rng=target, seed=None)
        block = {"rng": {"kind": "property", "state": source.bit_generator.state}}

        calls = {"n": 0}
        original = module._restore_rng_state

        def flaky(rng, payload):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("mismatched generator")   # the trial itself
            raise RuntimeError("cannot roll back")           # the rollback

        monkeypatch.setattr(module, "_restore_rng_state", flaky)
        with pytest.raises(ValueError, match="must be discarded"):
            module._check_operator_state(operator, block, allow_opaque=True)
        monkeypatch.setattr(module, "_restore_rng_state", original)


class TestSignatureSurvivesDisk:
    """A signature dropped by ``save`` makes every strict restore fail."""

    def test_the_signature_round_trips(self):
        import tempfile

        signature = dict(NVT_SIGNATURE)
        state, extension = _make_system(2)
        payload = capture(
            state, extension, step=1, time=0.0,
            thermostat=_SeededThermostat(seed=11), signature=signature,
        )
        with tempfile.TemporaryDirectory() as directory:
            save(payload, directory)
            reloaded = load(directory)
        assert reloaded["signature"] == signature

    def test_a_strict_restore_works_from_disk(self):
        import tempfile

        signature = dict(NVT_SIGNATURE)
        state, extension = _make_system(2)
        payload = capture(
            state, extension, step=5, time=0.002,
            thermostat=_SeededThermostat(seed=11), signature=signature,
        )
        with tempfile.TemporaryDirectory() as directory:
            save(payload, directory)
            fresh, fresh_extension = _make_system(2)
            clock = restore(
                load(directory), fresh, fresh_extension,
                thermostat=_SeededThermostat(seed=11), signature=signature,
            )
        assert clock["step"] == 5


class TestStrictEntryDerivesTheTargetSignature:
    """R1: the strict entry certifies the *driver*, not the caller's dictionary.

    Trusting the supplied dictionary meant a restore into a driver with a different
    timestep succeeded as long as the caller passed the source's dictionary.
    信任调用方字典意味着：只要传了源的字典，恢复进 dt 不同的 driver 也会成功。
    """

    def test_a_driver_that_cannot_report_a_signature_is_refused(self):
        from pydyn.dynamics.pimd_checkpoint import restore_simulation

        payload, state, extension = _payload()
        state.get_extension = lambda name, required=False: extension
        driver = _FakeSimulation(state)          # no ensemble/context/dt
        driver.initializer = []
        # Without an ensemble there is no operator to bind, and the core check now
        # runs before anything else -- either message is a refusal, which is the
        # behaviour that matters.
        with pytest.raises(ValueError, match="driver has none|cannot be built"):
            restore_simulation(payload, driver)

    def test_the_caller_dictionary_is_not_used_for_the_configuration(self):
        """A wrong dt on the driver must be caught even with the source's dict."""
        from types import SimpleNamespace

        from pydyn.dynamics import BeadForceEvaluator, PIMDNVT, build_signature
        from pydyn.dynamics.pimd_checkpoint import restore_simulation
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
        from tests.test_pimd_ops import HarmonicProvider

        def driver(dt):
            state, extension = _make_system(2)
            evaluator = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            ensemble = PIMDNVT(evaluator, tau=0.1, seed=7)
            state.get_extension = lambda name, required=False: extension
            simulation = SimpleNamespace(
                state=state, ensemble=ensemble,
                context=SimpleNamespace(target_temp=300.0),
                dt=dt, initializer=[], _initialized=False,
                step_count=0, time=0.0,
            )
            simulation.invalidate_caches = lambda: None
            return state, extension, ensemble, simulation

        source, source_extension, source_ensemble, source_sim = driver(5e-4)
        payload = capture(
            source, source_extension, step=1, time=5e-4,
            thermostat=source_ensemble.thermostat,
            signature=build_signature(source_sim),
        )
        target, _target_extension, target_ensemble, target_sim = driver(0.123)
        with pytest.raises(ValueError, match="dt_ps"):
            restore_simulation(
                payload, target_sim, thermostat=target_ensemble.thermostat,
                signature=build_signature(source_sim),      # the source's dict
            )

    @pytest.mark.parametrize("compare_fields", [None, set(NVT_SIGNATURE)])
    def test_a_recorded_identity_cannot_be_dropped(self, compare_fields):
        """Omitting a recorded field is a bypass, not an omission."""
        state, extension = _make_system(2)
        payload = capture(
            state, extension, step=0, time=0.0,
            thermostat=_SeededThermostat(seed=11),
            signature={**NVT_SIGNATURE, "model_fingerprint": "model-A"},
        )
        with pytest.raises(ValueError, match="omits"):
            restore(
                payload, state, extension,
                thermostat=_SeededThermostat(seed=11),
                signature=dict(NVT_SIGNATURE),               # fingerprint dropped
                compare_fields=compare_fields,
            )


class TestUninitializedResumeFromDisk:
    """The exact case the GPU example hit: a resume driver has no bead arrays yet.

    A driver built without initializers has ``bead_r = None``, so any check that uses
    those arrays as the shape reference raises AttributeError -- and the whole
    disk-to-resume path was never exercised by a CPU test before.

    用不带初始化器的 driver 构建的续跑驱动 ``bead_r = None``，任何把它当形状基准的检查都会
    抛 AttributeError——而"磁盘到续跑"的完整路径此前没有任何 CPU 测试走过。
    """

    def test_a_fresh_extension_accepts_a_strict_restore_from_disk(self):
        import tempfile

        signature = dict(NVT_SIGNATURE)
        source, source_extension = _make_system(2)
        payload = capture(
            source, source_extension, step=12, time=0.006,
            thermostat=_SeededThermostat(seed=11), signature=signature,
        )
        with tempfile.TemporaryDirectory() as directory:
            save(payload, directory)

            fresh, fresh_extension = _make_system(2)
            fresh_extension.bead_r = None
            fresh_extension.bead_p = None
            clock = restore(
                load(directory), fresh, fresh_extension,
                thermostat=_SeededThermostat(seed=11), signature=signature,
            )

        assert clock == {"step": 12, "time": pytest.approx(0.006)}
        assert fresh_extension.bead_r is not None
        assert fresh_extension.bead_r.shape == source_extension.bead_r.shape
        assert np.allclose(
            np.asarray(fresh_extension.bead_r),
            np.asarray(source_extension.bead_r),
        )


class TestRestoredArraysAreOwned:
    """A1: a restored target must own its arrays, not view the payload."""

    def test_two_targets_do_not_share_memory(self):
        import numpy as np

        payload, _source_state, _source_extension = _payload()
        first_state, first_extension = _make_system(2)
        second_state, second_extension = _make_system(2)
        restore(payload, first_state, first_extension,
                thermostat=_SeededThermostat(seed=11),
                barostat=_SeededBarostat(seed=12))
        restore(payload, second_state, second_extension,
                thermostat=_SeededThermostat(seed=11),
                barostat=_SeededBarostat(seed=12))

        stored = np.asarray(payload["extension"]["bead_p"])
        first = np.asarray(first_extension.bead_p)
        second = np.asarray(second_extension.bead_p)
        assert not np.shares_memory(first, stored)
        assert not np.shares_memory(first, second)

    def test_mutating_one_target_leaves_the_others_alone(self):
        import numpy as np

        payload, _state, _extension = _payload()
        first_state, first_extension = _make_system(2)
        second_state, second_extension = _make_system(2)
        restore(payload, first_state, first_extension,
                thermostat=_SeededThermostat(seed=11),
                barostat=_SeededBarostat(seed=12))
        restore(payload, second_state, second_extension,
                thermostat=_SeededThermostat(seed=11),
                barostat=_SeededBarostat(seed=12))

        stored_before = np.array(payload["extension"]["bead_p"], copy=True)
        np.asarray(first_extension.bead_p)[0, 0, 0] = 999.0
        assert np.array_equal(np.asarray(payload["extension"]["bead_p"]), stored_before)
        assert float(np.asarray(second_extension.bead_p)[0, 0, 0]) != 999.0


class TestRequiredPistonFields:
    """A1: a missing piston field is lost history, not an optional default."""

    def test_a_barostat_block_without_velocity_is_refused(self):
        from pydyn.dynamics.pimd_checkpoint import _prepare_barostat_state

        with pytest.raises(ValueError, match="no piston velocity"):
            _prepare_barostat_state({"seed": 1, "stream_id": 1, "draws": 0})

    def test_the_refusal_precedes_any_write(self):
        import numpy as np

        payload, state, extension = _payload()
        payload["barostat"] = {"seed": 12, "stream_id": 1, "draws": 0}   # no velocity
        extension.bead_r = extension.bead_r * 0.0
        scrambled = np.array(extension.bead_r, copy=True)
        barostat = _SeededBarostat(seed=12)
        barostat.velocity = -0.2436680491
        with pytest.raises(ValueError, match="no piston velocity"):
            restore(payload, state, extension,
                    thermostat=_SeededThermostat(seed=11), barostat=barostat)
        assert np.array_equal(extension.bead_r, scrambled)
        assert barostat.velocity == pytest.approx(-0.2436680491)


class TestSnapshotBindingAndBypassGuards:
    """Closeout regressions: JSON/NPZ binding and explicit-signature bypass prevention."""

    @pytest.mark.parametrize("legacy_directory", [False, True], ids=["snapshot", "legacy"])
    def test_swapped_json_and_npz_from_two_checkpoints_is_refused(self, tmp_path, legacy_directory):
        p1, _s1, _e1 = _payload()
        p2, _s2, e2 = _payload()
        p2["extension"]["bead_r"] = p2["extension"]["bead_r"] + 1.5
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        mixed = tmp_path / "mixed"
        save(p1, dir_a)
        save(p2, dir_b)
        layout = mixed if legacy_directory else mixed / "checkpoint.snapshot"
        layout.mkdir(parents=True)
        (layout / "checkpoint.json").write_bytes((dir_a / "checkpoint.snapshot/checkpoint.json").read_bytes())
        (layout / "checkpoint.npz").write_bytes((dir_b / "checkpoint.snapshot/checkpoint.npz").read_bytes())

        with pytest.raises(ValueError, match="same snapshot"):
            load(mixed)

    def test_explicit_signature_cannot_bypass_bias_guard_in_capture_simulation(self):
        from types import SimpleNamespace
        from pydyn.bias.centroid import CentroidBiasBeadEvaluator, HarmonicUmbrella
        from pydyn.dynamics import BeadForceEvaluator, PIMDNVT, capture_simulation
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
        from tests.test_pimd_ops import HarmonicProvider

        _payload_dict, state, _ext = _payload()
        inner = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        biased = CentroidBiasBeadEvaluator(inner, HarmonicUmbrella(k=2.0))
        ens = PIMDNVT(biased, tau=0.1, seed=7)
        sim = SimpleNamespace(
            state=state,
            ensemble=ens,
            context=SimpleNamespace(target_temp=300.0, constraints=[]),
            dt=5e-4,
            step_count=0,
            time=0.0,
        )
        with pytest.raises(ValueError, match="bias"):
            capture_simulation(sim, signature={"ensemble": "nvt"})


class TestFinalCloseoutBypasses:
    def test_list_pair_kick_only_bias_is_refused_in_capture_and_restore(self, tmp_path):
        from types import SimpleNamespace
        from pydyn.bias.centroid import CentroidBiasBeadEvaluator, HarmonicUmbrella
        from pydyn.dynamics import (
            BeadForceEvaluator,
            PIMDNVT,
            capture_simulation,
            load_checkpoint,
            save_checkpoint,
        )
        from pydyn.dynamics.pimd_checkpoint import restore_simulation
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
        from tests.test_pimd_ops import HarmonicProvider

        _p, state_bare, _e = _payload()
        inner = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        sim_bare = SimpleNamespace(
            state=state_bare,
            ensemble=PIMDNVT(inner, tau=0.1, seed=11),
            context=SimpleNamespace(target_temp=300.0, constraints=[]),
            dt=5e-4,
            step_count=1,
            time=5e-4,
        )
        ckpt_dir = tmp_path / "bare.ckpt"
        save_checkpoint(capture_simulation(sim_bare), ckpt_dir)
        payload = load_checkpoint(ckpt_dir)

        _p2, state_biased, ext_biased = _payload()
        orig_bead_p = np.array(ext_biased.bead_r, copy=True)
        orig_bead_p[:] = ext_biased.bead_p
        biased_eval = CentroidBiasBeadEvaluator(inner, HarmonicUmbrella(k=5.0))
        ens_biased = PIMDNVT(inner, tau=0.1, seed=11)
        ens_biased.op_list = [
            [type(op)(biased_eval) if hasattr(op, "force_evaluator") else op, w]
            for op, w in ens_biased.op_list
        ]
        sim_biased = SimpleNamespace(
            state=state_biased,
            ensemble=ens_biased,
            context=SimpleNamespace(target_temp=300.0, constraints=[]),
            dt=5e-4,
            step_count=7,
            time=0.0035,
            _initialized=True,
        )

        with pytest.raises(ValueError, match="bias"):
            capture_simulation(sim_biased)
        with pytest.raises(ValueError, match="bias"):
            capture_simulation(sim_biased, signature={"ensemble": "nvt"})
        for strict in (True, False):
            with pytest.raises(ValueError, match="bias"):
                restore_simulation(payload, sim_biased, strict=strict)
            assert sim_biased.step_count == 7
            assert sim_biased.time == pytest.approx(0.0035)
            assert np.array_equal(ext_biased.bead_p, orig_bead_p)

    def test_unsupported_mtk_target_refused_regardless_of_strict(self, tmp_path):
        from types import SimpleNamespace
        from pydyn.dynamics import (
            BeadForceEvaluator,
            PIMDNVT,
            capture_simulation,
            load_checkpoint,
            save_checkpoint,
        )
        from pydyn.dynamics.pimd_checkpoint import restore_simulation
        from pydyn.dynamics.ensembles.barostat import BarostatConfig
        from pydyn.dynamics.ensembles.pimd_mtk import PIMDMTKNPT
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
        from tests.test_pimd_ops import HarmonicProvider

        _p, state_bare, _e = _payload()
        inner = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        sim_bare = SimpleNamespace(
            state=state_bare,
            ensemble=PIMDNVT(inner, tau=0.1, seed=11),
            context=SimpleNamespace(target_temp=300.0, constraints=[]),
            dt=5e-4,
            step_count=1,
            time=5e-4,
        )
        ckpt_dir = tmp_path / "bare_mtk.ckpt"
        save_checkpoint(capture_simulation(sim_bare), ckpt_dir)
        payload = load_checkpoint(ckpt_dir)

        _p2, state_mtk, ext_mtk = _payload()
        orig_bead_p = np.array(ext_mtk.bead_p, copy=True)
        mtk_ens = PIMDMTKNPT(
            inner,
            BarostatConfig(("x", "y", "z"), "xyz", 0.5),
            tau_t=0.1,
            seed=11,
        )
        sim_mtk = SimpleNamespace(
            state=state_mtk,
            ensemble=mtk_ens,
            context=SimpleNamespace(target_temp=300.0, constraints=[]),
            dt=5e-4,
            step_count=9,
            time=0.0045,
            _initialized=True,
        )

        for strict in (True, False):
            with pytest.raises(ValueError):
                restore_simulation(payload, sim_mtk, strict=strict)
            assert sim_mtk.step_count == 9
            assert sim_mtk.time == pytest.approx(0.0045)
            assert np.array_equal(ext_mtk.bead_p, orig_bead_p)

    def test_explicit_empty_signature_and_provenance_round_trip(self, tmp_path):
        from types import SimpleNamespace
        from pydyn.dynamics import (
            BeadForceEvaluator,
            PIMDNVT,
            capture_simulation,
            load_checkpoint,
            save_checkpoint,
        )
        from pydyn.dynamics.pimd_checkpoint import restore_simulation
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
        from tests.test_pimd_ops import HarmonicProvider

        _p, state1, _e1 = _payload()
        inner = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        sim1 = SimpleNamespace(
            state=state1,
            ensemble=PIMDNVT(inner, tau=0.1, seed=11),
            context=SimpleNamespace(target_temp=300.0, constraints=[]),
            dt=5e-4,
            step_count=1,
            time=5e-4,
        )
        payload = capture_simulation(sim1, signature={}, provenance=True)
        assert payload["signature"]["ensemble"] == "nvt"
        assert "propagator" in payload["signature"]

        ckpt_dir = tmp_path / "sig_complete.ckpt"
        save_checkpoint(payload, ckpt_dir)
        loaded = load_checkpoint(ckpt_dir)

        _p2, state2, _e2 = _payload()
        sim2 = SimpleNamespace(
            state=state2,
            ensemble=PIMDNVT(inner, tau=0.1, seed=11),
            context=SimpleNamespace(target_temp=300.0, constraints=[]),
            dt=5e-4,
            step_count=0,
            time=0.0,
            _initialized=True,
        )
        restore_simulation(loaded, sim2, strict=True, provenance=True)
        assert sim2.step_count == 1


def test_explicit_provider_signature_is_verified_and_persisted():
    from pydyn.dynamics.pimd import build_signature, capture_simulation, restore_simulation
    from pydyn.state import use_backend
    from tests.test_pimd_resume_end_to_end import _atoms, _driver

    with use_backend("numpy"):
        source, _, _ = _driver(_atoms(), initialize=True)
        source.step()
        supplied = build_signature(source, require_weights=True)
        payload = capture_simulation(source, signature=supplied)
        assert payload["signature"] == supplied
        other, ensemble, beads = _driver(_atoms(), initialize=False)
        ensemble.force_evaluator._evaluator.k += 1.0
        with pytest.raises(ValueError, match="provider"):
            restore_simulation(payload, other)
        assert other.step_count == 0 and beads.bead_r is None


@pytest.mark.parametrize("damage", ["nonfinite_beads", "centroid", "negative_clock", "unknown_setting"])
def test_driver_restore_validates_snapshot_before_writing(damage):
    from pydyn.dynamics.pimd import capture_simulation, restore_simulation
    from pydyn.state import use_backend
    from tests.test_pimd_resume_end_to_end import _atoms, _driver

    with use_backend("numpy"):
        source, _, _ = _driver(_atoms(), initialize=True)
        source.step()
        payload = capture_simulation(source)
        if damage == "nonfinite_beads":
            payload["extension"]["bead_p"][0, 0, 0] = np.nan
        elif damage == "centroid":
            payload["state"]["r"][0, 0] += 1.0
            source.state.r[0, 0] += 1.0
            with pytest.raises(ValueError, match="bead means"):
                capture_simulation(source)
        elif damage == "negative_clock":
            payload["clock"]["time"] = -1.0
        else:
            payload["signature"]["unknown_physics"] = "unsupported"

        target, ensemble, beads = _driver(_atoms(), initialize=False)
        original_coordinates = target.state.r.copy()
        with pytest.raises(ValueError, match="non-finite|bead means|clock|unknown signature"):
            restore_simulation(payload, target)
        np.testing.assert_array_equal(target.state.r, original_coordinates)
        assert target.step_count == ensemble.thermostat.draws == 0
        assert beads.bead_r is beads.bead_p is None


def test_strong_checkpoint_follows_a_declared_adapter_around_the_bead_evaluator():
    from pydyn.dynamics.pimd import BeadForceEvaluator, capture_simulation, restore_simulation
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.state import use_backend
    from tests.test_pimd_ops import HarmonicProvider
    from tests.test_pimd_resume_end_to_end import _atoms, _driver

    class Adapter:
        bead_route_passthrough = True
        properties = (FORCES, POTENTIAL_ENERGY, VIRIAL)

        def __init__(self, gain):
            self.inner = BeadForceEvaluator(HarmonicProvider(k=gain), self.properties)

        def providers(self):
            return (self.inner,)

        def validate_properties(self, properties):
            self.inner.validate_properties(properties)

        def compute(self, *args, **kwargs):
            return self.inner.compute(*args, **kwargs)

        def invalidate(self, *args, **kwargs):
            self.inner.invalidate(*args, **kwargs)

    with use_backend("numpy"):
        source, _, _ = _driver(_atoms(), initialize=True, force_evaluator=Adapter(2.0))
        source.step()
        payload = capture_simulation(source, require_weights=True)
        for gain in (2.0, 3.0):
            target, _, beads = _driver(_atoms(), initialize=False, force_evaluator=Adapter(gain))
            if gain == 2.0:
                assert restore_simulation(payload, target)["step"] == source.step_count
            else:
                with pytest.raises(ValueError, match="provider"):
                    restore_simulation(payload, target)
                assert target.step_count == 0 and beads.bead_r is None


def test_optimized_hotpp_provenance_distinguishes_eager_weights_and_runtime_identity():
    from types import SimpleNamespace
    from pydyn.dynamics.pimd.signature import provider_routes
    from pydyn.forces import ForceEvaluator
    from pydyn.forces.hotpp_force import OptimizedMiaoForceModel
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY

    class EagerModule:
        def __init__(self, gain):
            self.gain = np.array([gain], dtype=np.float32)

        def state_dict(self):
            return {"gain": self.gain}

    def build(gain):
        # Only exercise provenance. A compiled CUDA Graph runtime cannot expose
        # the complete live model through these eager state_dict tensors.
        provider = object.__new__(OptimizedMiaoForceModel)
        provider.model = EagerModule(gain)
        provider.cutoff = 3.0
        provider.runtime_properties = (FORCES, POTENTIAL_ENERGY)
        provider.physical_id = "hotpp:optimized-v1:properties=energy,forces"
        return SimpleNamespace(force_evaluator=ForceEvaluator.from_model(provider), op_list=[])

    original = provider_routes(build(2.0))
    assert original == provider_routes(build(2.0))
    assert original != provider_routes(build(3.0))
    assert any("[input-model:" in entry and "[structural-only]" in entry for entry in original)
    with pytest.raises(ValueError, match="identify the executing model"):
        provider_routes(build(2.0), require_weights=True)

    declared = build(2.0)
    provider = declared.force_evaluator.registry.default_model
    provider.parameters = lambda: {"executed_model": np.array([2.0])}
    verified = provider_routes(declared, require_weights=True)
    assert any("[input-model:" in edge and "[p:" in edge and "[structural-only]" not in edge
               for edge in verified)
