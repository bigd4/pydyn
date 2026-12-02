"""CPU tests for the scalar series recorder.
标量序列记录器的 CPU 测试。

The recorder exists so a GPU run can be re-judged offline.  Its contract is
therefore about *reproducibility*, not about speed: the series must round-trip
exactly, a second run must not overwrite the first, and re-blocking at a different
count must be possible from the stored samples alone.

记录器用于让 GPU 运行可离线复判，因此其契约关乎**可复现性**而不是速度：序列必须精确往返、
第二次运行不得覆盖第一次、且必须能仅凭已存样本换一个块数重新分块。
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from pydyn.dynamics.pimd_record import RECORDABLE, ScalarRecorder


def _filled(fields=("K_cv", "K_prim"), samples=100, interval=1):
    recorder = ScalarRecorder(fields=fields, interval=interval)
    rng = np.random.default_rng(3)
    for index in range(samples):
        values = {name: rng.normal(20.0, 0.5) for name in fields}
        recorder.record(index * interval, index * interval * 5e-4, values)
    return recorder


class TestRecording:
    def test_interval_filters_absolute_steps_and_matches_disk_metadata(self, tmp_path):
        recorder = ScalarRecorder(("K_cv",), interval=np.int64(10))
        for step in range(1, 22):
            recorder.record(step, step * 0.01, {"K_cv": step})
        recorder.save(tmp_path, {"run": 1})
        series, meta = ScalarRecorder.load(tmp_path)
        assert meta["interval"] == 10 and meta["samples"] == 2
        np.testing.assert_array_equal(series["step"], [10, 20])
        np.testing.assert_array_equal(series["K_cv"], [10, 20])

    @pytest.mark.parametrize("interval", [True, 0.5, 1.5])
    def test_interval_requires_a_positive_integer(self, interval):
        with pytest.raises(ValueError, match="interval"):
            ScalarRecorder(interval=interval)

    def test_series_round_trips(self):
        recorder = _filled()
        series, meta = None, None
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            recorder.save(directory, {"git_rev": "abc", "beads": 8})
            series, meta = ScalarRecorder.load(directory)
        expected = recorder.series()
        for name in expected:
            assert np.array_equal(series[name], expected[name])
        assert meta["fields"] == ["K_cv", "K_prim"]
        assert meta["samples"] == len(recorder)
        assert meta["units"]["K_cv"] == "eV"
        assert meta["identity"]["beads"] == 8

    def test_a_second_run_does_not_overwrite_the_first(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            _filled().save(directory, {"run": 1})
            with pytest.raises(FileExistsError):
                _filled().save(directory, {"run": 2})
            _, meta = ScalarRecorder.load(directory)
            assert meta["identity"]["run"] == 1

    def test_unknown_fields_and_bad_intervals_are_rejected(self):
        with pytest.raises(ValueError):
            ScalarRecorder(fields=("K_cv", "not_a_quantity"))
        with pytest.raises(ValueError):
            ScalarRecorder(interval=0)

    def test_missing_or_non_finite_values_are_rejected(self):
        recorder = ScalarRecorder(fields=("K_cv",))
        with pytest.raises(ValueError):
            recorder.record(0, 0.0, {})
        with pytest.raises(ValueError):
            recorder.record(0, 0.0, {"K_cv": float("nan")})

    def test_every_recordable_field_has_a_unit(self):
        assert all(isinstance(unit, str) and unit for unit in RECORDABLE.values())


class TestFieldSelection:
    @pytest.mark.parametrize("make_fields", [list, tuple, iter], ids=["list", "tuple", "generator"])
    def test_selected_fields_round_trip(self, tmp_path, make_fields):
        names = ("volume", "K_cv")
        fields = make_fields(name for name in names)
        recorder = ScalarRecorder(fields=fields)
        assert recorder.fields == names
        recorder.record(1, 0.0005, {"volume": 9.0, "K_cv": 11.0, "K_prim": 7.0})
        recorder.record(2, 0.0010, {"volume": 10.0, "K_cv": 15.0, "K_prim": 6.0})
        recorder.save(tmp_path, {"run": "field selection"})

        series, metadata = ScalarRecorder.load(tmp_path)
        assert metadata["complete"] and metadata["fields"] == list(names)
        assert set(series) == {"step", "time_ps", *names}
        np.testing.assert_array_equal(series["step"], [1, 2])
        np.testing.assert_array_equal(series["time_ps"], [0.0005, 0.0010])
        np.testing.assert_array_equal(series["volume"], [9.0, 10.0])
        np.testing.assert_array_equal(series["K_cv"], [11.0, 15.0])

    @pytest.mark.parametrize("make_fields", [list, tuple, iter], ids=["list", "tuple", "generator"])
    def test_duplicate_fields_are_rejected_at_construction(self, make_fields):
        fields = make_fields(name for name in ("K_cv", "volume", "K_cv"))
        with pytest.raises(ValueError, match="duplicate recordable fields.*K_cv"):
            ScalarRecorder(fields=fields)


class TestSampleSnapshot:
    def test_save_captures_one_prefix_during_an_append(self, tmp_path, monkeypatch):
        recorder = ScalarRecorder(fields=("K_cv",))
        recorder.record(1, 0.001, {"K_cv": 11})
        step_copied, resume = Event(), Event()
        asarray = np.asarray

        def after_copying_step(values, *args, **kwargs):
            array = asarray(values, *args, **kwargs)
            if kwargs.get("dtype") is np.int64 and not step_copied.is_set():
                step_copied.set()
                assert resume.wait(5)
            return array

        monkeypatch.setattr("pydyn.dynamics.pimd.record.np.asarray", after_copying_step)
        with ThreadPoolExecutor(max_workers=1) as executor:
            save = executor.submit(recorder.save, tmp_path, {"run": "snapshot"})
            try:
                assert step_copied.wait(5)
                recorder.record(2, 0.002, {"K_cv": 22})
            finally:
                resume.set()
            save.result(timeout=5)

        series, metadata = ScalarRecorder.load(tmp_path)
        assert metadata["complete"] and metadata["samples"] == 1
        np.testing.assert_array_equal(series["step"], [1])
        np.testing.assert_array_equal(series["time_ps"], [0.001])
        np.testing.assert_array_equal(series["K_cv"], [11])
        np.testing.assert_array_equal(recorder.series()["K_cv"], [11, 22])

    def test_series_uses_only_complete_rows_during_an_append(self):
        recorder = ScalarRecorder(fields=("K_cv",))
        recorder.record(1, 0.001, {"K_cv": 11})
        time_pending, resume = Event(), Event()

        class PausedTimes(list):
            def append(self, value):
                time_pending.set()
                assert resume.wait(5)
                super().append(value)

        recorder._times = PausedTimes(recorder._times)
        with ThreadPoolExecutor(max_workers=1) as executor:
            append = executor.submit(recorder.record, 2, 0.002, {"K_cv": 22})
            try:
                assert time_pending.wait(5)
                series = recorder.series()
            finally:
                resume.set()
            append.result(timeout=5)

        np.testing.assert_array_equal(series["step"], [1])
        np.testing.assert_array_equal(series["time_ps"], [0.001])
        np.testing.assert_array_equal(series["K_cv"], [11])
        np.testing.assert_array_equal(recorder.series()["step"], [1, 2])


class TestReblocking:
    def test_reblocks_at_a_different_count_than_recorded(self):
        """The point of keeping samples: judge the same run another way."""
        recorder = _filled(samples=400)
        series = recorder.series()
        for blocks in (2, 8, 20):
            stats = ScalarRecorder.reblock(series, "K_cv", blocks)
            assert sum(stats["counts"]) == 400
            assert len(stats["means"]) == blocks
            assert stats["stderr"] > 0.0

    def test_longer_blocks_shrink_the_block_spread(self):
        """Shorter blocks give noisier block means, so the spread grows.

        Getting this backwards is easy and would make a re-blocking tool silently
        report more confidence where it should report less.

        块越短，块均值越噪，散布越大。写反很容易，而写反会让重分块工具在本应更不确定的地方
        报告更高的置信度。
        """
        series = _filled(samples=400).series()
        coarse = ScalarRecorder.reblock(series, "K_cv", 4)     # 100 samples each
        fine = ScalarRecorder.reblock(series, "K_cv", 40)      # 10 samples each
        assert fine["spread"] > coarse["spread"]

    def test_unusable_requests_are_rejected(self):
        series = _filled(samples=10).series()
        with pytest.raises(ValueError):
            ScalarRecorder.reblock(series, "missing", 2)
        with pytest.raises(ValueError):
            ScalarRecorder.reblock(series, "K_cv", 1)
        with pytest.raises(ValueError):
            ScalarRecorder.reblock(series, "K_cv", 11)

    def test_loading_a_directory_without_a_run_fails(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            with pytest.raises(FileNotFoundError):
                ScalarRecorder.load(directory)


class TestOfflineRejudge:
    """A saved series must be enough to re-judge a run without the GPU.

    This is the whole point of keeping scalars: the acceptance verdict was wrong
    once (it folded "not applicable" into "insufficient") and fixing it cost
    nothing because the series was on disk.

    保留标量序列的意义就在这里：验收结论曾经错过一次（把"不适用"折进"未达标"），而修它没有
    任何重算成本，因为序列就在磁盘上。
    """

    def test_a_series_can_be_reblocked_without_the_run(self):
        import tempfile
        recorder = _filled(samples=400)
        with tempfile.TemporaryDirectory() as directory:
            recorder.save(directory, {"run": 1})
            series, meta = ScalarRecorder.load(directory)
        for blocks in (4, 20, 40):
            stats = ScalarRecorder.reblock(series, "K_cv", blocks)
            assert len(stats["means"]) == blocks
            assert sum(stats["counts"]) == meta["samples"]

    def test_block_count_changes_the_reported_uncertainty(self):
        """The reason a fixed block count is not enough on its own."""
        import tempfile
        recorder = _filled(samples=400)
        with tempfile.TemporaryDirectory() as directory:
            recorder.save(directory, {})
            series, _ = ScalarRecorder.load(directory)
        coarse = ScalarRecorder.reblock(series, "K_cv", 4)["stderr"]
        fine = ScalarRecorder.reblock(series, "K_cv", 40)["stderr"]
        assert fine > coarse


class TestPartialFlush:
    """A cancelled run must still be judgeable.

    Writing only at the end meant a job killed at 75% left nothing, which defeats
    the reason the recorder exists.  A flushed directory is loadable and marked
    incomplete, so a verdict can be taken from what exists.

    只在结束时写盘意味着跑到 75% 被杀的作业什么都不留，这与记录器存在的理由相悖。
    flush 过的目录可加载且标记为未完成，因此可以从已有样本得出结论。
    """

    def test_a_partial_series_is_loadable_and_marked_incomplete(self):
        import tempfile
        recorder = _filled(samples=50)
        with tempfile.TemporaryDirectory() as directory:
            recorder.flush(directory, {"run": 1})
            series, meta = ScalarRecorder.load(directory)
            assert meta["complete"] is False
            assert meta["samples"] == 50
            assert np.array_equal(series["K_cv"], recorder.series()["K_cv"])
            assert not (Path(directory) / "finished").exists()

    def test_flushing_twice_keeps_the_later_longer_series(self):
        import tempfile
        recorder = ScalarRecorder(fields=("K_cv",))
        with tempfile.TemporaryDirectory() as directory:
            recorder.record(0, 0.0, {"K_cv": 1.0})
            recorder.flush(directory, {"run": 1})
            recorder.record(1, 1.0, {"K_cv": 2.0})
            recorder.flush(directory, {"run": 1})
            series, meta = ScalarRecorder.load(directory)
            assert meta["samples"] == 2
            assert np.array_equal(series["K_cv"], np.array([1.0, 2.0]))


class TestWholeRowAtomicity:
    """R5: the first record must be all-or-nothing too.

    Converting ``step`` after appending the values left a bad first row with its
    values written and no step, so the columns had different lengths.
    ``step`` 在数值追加之后才转换，会让一条非法首行把数值写进去而没有 step，列长因此不一致。
    """

    @pytest.mark.parametrize("bad_step", ["bad-step", None, 1.5, np.float32(1.5), True, 2**63])
    def test_a_bad_first_step_leaves_no_row(self, bad_step):
        recorder = ScalarRecorder(fields=("K_cv", "K_prim"))
        with pytest.raises(ValueError):
            recorder.record(bad_step, 0.0, {"K_cv": 1.0, "K_prim": 2.0})
        assert len(recorder) == 0
        series = recorder.series()
        assert series["K_cv"].size == 0
        assert series["step"].size == 0

    def test_recording_still_works_after_a_refusal(self):
        recorder = ScalarRecorder(fields=("K_cv",))
        with pytest.raises(ValueError):
            recorder.record("bad", 0.0, {"K_cv": 1.0})
        recorder.record(0, 0.0, {"K_cv": 5.0})
        series = recorder.series()
        assert series["step"].tolist() == [0]
        assert series["K_cv"].tolist() == [5.0]

    def test_all_columns_always_agree(self):
        recorder = ScalarRecorder(fields=("K_cv", "K_prim"))
        for index in range(5):
            recorder.record(index, index * 0.1, {"K_cv": 1.0, "K_prim": 2.0})
        with pytest.raises(ValueError):
            recorder.record(9, 0.0, {"K_cv": 1.0, "K_prim": float("nan")})
        series = recorder.series()
        sizes = {name: series[name].size for name in series}
        assert len(set(sizes.values())) == 1, sizes


class TestRunOwnership:
    """R4: a configuration fingerprint is not run ownership."""

    def test_two_recorders_with_the_same_identity_cannot_share_a_directory(self):
        import tempfile

        identity = {"run": "same-config"}
        first = ScalarRecorder(fields=("K_cv",))
        second = ScalarRecorder(fields=("K_cv",))
        first.record(0, 0.0, {"K_cv": 11.0})
        second.record(0, 0.0, {"K_cv": 99.0})
        with tempfile.TemporaryDirectory() as directory:
            first.save(directory, identity)
            with pytest.raises(FileExistsError, match="belongs to run"):
                second.save(directory, identity)
            series, _ = ScalarRecorder.load(directory)
            assert series["K_cv"].tolist() == [11.0]

    def test_a_completed_snapshot_cannot_be_replaced(self):
        import tempfile

        identity = {"run": "done"}
        first = ScalarRecorder(fields=("K_cv",))
        first.record(0, 0.0, {"K_cv": 1.0})
        with tempfile.TemporaryDirectory() as directory:
            first.save(directory, identity)
            other = ScalarRecorder(fields=("K_cv",))
            other.record(0, 0.0, {"K_cv": 2.0})
            with pytest.raises(FileExistsError):
                other.save(directory, identity)

    def test_a_legacy_directory_is_not_overwritten(self):
        """No run id means ownership cannot be established: fail closed."""
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "meta.json").write_text(json.dumps({"fields": ["K_cv"]}))
            (path / "series.npz").write_bytes(b"")
            recorder = ScalarRecorder(fields=("K_cv",))
            recorder.record(0, 0.0, {"K_cv": 1.0})
            with pytest.raises(FileExistsError, match="older format"):
                recorder.flush(path, {"run": 1})

    def test_truncation_is_refused(self):
        import tempfile

        identity = {"run": "grow"}
        recorder = ScalarRecorder(fields=("K_cv",))
        with tempfile.TemporaryDirectory() as directory:
            for index in range(4):
                recorder.record(index, index * 0.1, {"K_cv": float(index)})
            recorder.flush(directory, identity)
            shorter = ScalarRecorder(fields=("K_cv",))
            shorter._run_id = recorder._run_id          # same run, shorter data
            shorter.record(0, 0.0, {"K_cv": 0.0})
            with pytest.raises(FileExistsError, match="shorter"):
                shorter.flush(directory, identity)


class TestAtomicPublish:
    """R4: a failure must leave the previous generation readable."""

    def test_a_failed_generation_leaves_the_old_one_intact(self):
        import tempfile

        import numpy as np

        identity = {"run": "atomic"}
        recorder = ScalarRecorder(fields=("K_cv",))
        with tempfile.TemporaryDirectory() as directory:
            recorder.record(0, 0.0, {"K_cv": 1.0})
            recorder.flush(directory, identity)
            before, meta_before = ScalarRecorder.load(directory)

            recorder.record(1, 1.0, {"K_cv": 2.0})
            original = np.savez_compressed
            try:
                def boom(*args, **kwargs):
                    raise OSError("disk full")
                np.savez_compressed = boom
                with pytest.raises(OSError):
                    recorder.flush(directory, identity)
            finally:
                np.savez_compressed = original

            after, meta_after = ScalarRecorder.load(directory)
            assert meta_after["generation"] == meta_before["generation"]
            assert np.array_equal(after["K_cv"], before["K_cv"])
            assert after["K_cv"].tolist() == [1.0]

    def test_generations_advance_on_success(self):
        import tempfile

        identity = {"run": "gen"}
        recorder = ScalarRecorder(fields=("K_cv",))
        with tempfile.TemporaryDirectory() as directory:
            recorder.record(0, 0.0, {"K_cv": 1.0})
            recorder.flush(directory, identity)
            _, first = ScalarRecorder.load(directory)
            recorder.record(1, 1.0, {"K_cv": 2.0})
            recorder.flush(directory, identity)
            series, second = ScalarRecorder.load(directory)
            assert second["generation"] == first["generation"] + 1
            assert series["K_cv"].tolist() == [1.0, 2.0]


class TestIdentityIsFrozen:
    """R3: run ownership and configuration identity are different questions."""

    def test_a_changed_identity_is_refused_mid_run(self):
        import tempfile

        recorder = ScalarRecorder(fields=("K_cv",))
        with tempfile.TemporaryDirectory() as directory:
            recorder.record(0, 0.0, {"K_cv": 1.0})
            recorder.flush(directory, {"model": "A", "beads": 8})
            recorder.record(1, 1.0, {"K_cv": 2.0})
            with pytest.raises(FileExistsError, match="different configuration"):
                recorder.flush(directory, {"model": "B", "beads": 8})
            series, meta = ScalarRecorder.load(directory)
            assert meta["identity"]["model"] == "A"
            assert series["K_cv"].tolist() == [1.0]

    def test_the_same_identity_continues_normally(self):
        import tempfile

        recorder = ScalarRecorder(fields=("K_cv",))
        identity = {"model": "A", "beads": 8}
        with tempfile.TemporaryDirectory() as directory:
            recorder.record(0, 0.0, {"K_cv": 1.0})
            recorder.flush(directory, identity)
            recorder.record(1, 1.0, {"K_cv": 2.0})
            recorder.flush(directory, identity)
            series, _ = ScalarRecorder.load(directory)
            assert series["K_cv"].tolist() == [1.0, 2.0]
