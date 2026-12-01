"""Publication races and interruption recovery for scalar recordings."""

import multiprocessing
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from pydyn.dynamics.pimd import ScalarRecorder


def _recorder(values, run_id=None):
    recorder = ScalarRecorder(fields=("K_cv",))
    if run_id is not None:
        recorder._run_id = run_id
    for step, value in enumerate(values, start=1):
        recorder.record(step, step * 0.001, {"K_cv": value})
    return recorder


def _write_in_process(directory, values, identity, results, run_id=None, pause=None):
    if pause is not None:
        stage, ready, proceed = pause

        def wait_to_continue():
            ready.set()
            if not proceed.wait(20):
                raise TimeoutError(f"recorder paused at {stage}")

        if stage == "compression":
            compress = np.savez_compressed

            def paused_compress(*args, **kwargs):
                wait_to_continue()
                return compress(*args, **kwargs)

            np.savez_compressed = paused_compress
        else:
            replace = os.replace

            def paused_replace(source, destination):
                if Path(destination).name == "manifest.json":
                    wait_to_continue()
                return replace(source, destination)

            os.replace = paused_replace

    recorder = _recorder(values, run_id)
    try:
        recorder.save(directory, identity)
    except FileExistsError as error:
        results.put(("conflict", str(error)))
    else:
        results.put(("saved", recorder._run_id))


def _join_writer(writer):
    writer.join(timeout=20)
    if writer.is_alive():
        writer.terminate()
        writer.join(timeout=5)


def test_a_writer_can_publish_while_another_process_is_compressing(tmp_path):
    context = multiprocessing.get_context("spawn")
    ready, proceed = context.Event(), context.Event()
    first_results, second_results = context.Queue(), context.Queue()
    first = context.Process(
        target=_write_in_process, args=(tmp_path, [11.], {"writer": "A"}, first_results),
        kwargs={"pause": ("compression", ready, proceed)},
    )
    second = context.Process(
        target=_write_in_process, args=(tmp_path, [22.], {"writer": "B"}, second_results),
    )
    first.start()
    try:
        assert ready.wait(20)
        second.start()
        try:
            outcome, run_id = second_results.get(timeout=20)
            assert outcome == "saved"
            series, meta = ScalarRecorder.load(tmp_path)
            assert meta["complete"] and meta["run_id"] == run_id
            assert meta["identity"] == {"writer": "B"}
            assert series["K_cv"].tolist() == [22.]
            assert (tmp_path / "finished").read_text() == "ok\n"
            manifest = (tmp_path / "manifest.json").read_bytes()
        finally:
            _join_writer(second)
        proceed.set()
        outcome, message = first_results.get(timeout=20)
        assert outcome == "conflict" and "belongs to run" in message
    finally:
        proceed.set()
        _join_writer(first)

    assert first.exitcode == second.exitcode == 0
    assert (tmp_path / "manifest.json").read_bytes() == manifest
    assert ScalarRecorder.load(tmp_path)[0]["K_cv"].tolist() == [22.]


def test_stale_same_run_writer_rechecks_the_prefix(tmp_path, monkeypatch):
    identity = {"run": "branches"}
    owner = _recorder([1.])
    owner.flush(tmp_path, identity)
    stale = _recorder([1., 2.], owner._run_id)
    ready, proceed = threading.Event(), threading.Event()
    compress = np.savez_compressed

    def paused_compress(path, **arrays):
        if arrays["K_cv"][-1] == 2.:
            ready.set()
            assert proceed.wait(20)
        return compress(path, **arrays)

    monkeypatch.setattr(np, "savez_compressed", paused_compress)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(stale.flush, tmp_path, identity)
        try:
            assert ready.wait(20)
            owner.record(2, 0.002, {"K_cv": 3.})
            owner.flush(tmp_path, identity)
        finally:
            proceed.set()
        with pytest.raises(FileExistsError, match="not an extension"):
            pending.result(timeout=20)

    series, meta = ScalarRecorder.load(tmp_path)
    assert meta["generation"] == 2
    assert series["K_cv"].tolist() == [1., 3.]
    with np.load(tmp_path / "series.1.npz") as old:
        assert old["K_cv"].tolist() == [1.]


def test_process_death_during_publication_allows_retry(tmp_path):
    identity = {"run": "interrupted"}
    owner = _recorder([1.])
    owner.flush(tmp_path, identity)
    (tmp_path / "keep.txt").write_text("unrelated")

    context = multiprocessing.get_context("spawn")
    ready, proceed = context.Event(), context.Event()
    results = context.Queue()
    interrupted = context.Process(
        target=_write_in_process, args=(tmp_path, [1., 2.], identity, results, owner._run_id),
        kwargs={"pause": ("manifest", ready, proceed)},
    )
    interrupted.start()
    try:
        assert ready.wait(20)
        series, meta = ScalarRecorder.load(tmp_path)
        assert meta["generation"] == 1 and not meta["complete"]
        assert series["K_cv"].tolist() == [1.]
        abandoned = (tmp_path / "series.2.npz").read_bytes()
    finally:
        interrupted.terminate()
        _join_writer(interrupted)
    assert interrupted.exitcode not in (None, 0)

    retry = context.Process(
        target=_write_in_process, args=(tmp_path, [1., 3.], identity, results, owner._run_id),
    )
    retry.start()
    try:
        assert results.get(timeout=20) == ("saved", owner._run_id)
    finally:
        _join_writer(retry)
    assert retry.exitcode == 0
    series, meta = ScalarRecorder.load(tmp_path)
    assert meta["generation"] == 3 and meta["complete"]
    assert series["K_cv"].tolist() == [1., 3.]
    assert (tmp_path / "series.2.npz").read_bytes() == abandoned
    assert (tmp_path / "keep.txt").read_text() == "unrelated"


def test_retry_after_manifest_commit_publishes_only_the_missing_marker(tmp_path, monkeypatch):
    recorder = _recorder([1.])
    identity = {"run": "already committed"}
    replace = os.replace

    def fail_finished(source, destination):
        if Path(destination).name == "finished":
            raise OSError("interrupted before marker")
        return replace(source, destination)

    with monkeypatch.context() as scope:
        scope.setattr(os, "replace", fail_finished)
        with pytest.raises(OSError, match="interrupted before marker"):
            recorder.save(tmp_path, identity)
    series, meta = ScalarRecorder.load(tmp_path)
    assert meta["complete"] and series["K_cv"].tolist() == [1.]
    assert not (tmp_path / "finished").exists()
    manifest = (tmp_path / "manifest.json").read_bytes()
    payload = (tmp_path / "series.1.npz").read_bytes()

    with pytest.raises(FileExistsError, match="belongs to run"):
        _recorder([1.]).save(tmp_path, identity)
    with pytest.raises(FileExistsError, match="not an extension"):
        _recorder([2.], recorder._run_id).save(tmp_path, identity)
    recorder.save(tmp_path, identity)

    assert (tmp_path / "finished").read_text() == "ok\n"
    assert (tmp_path / "manifest.json").read_bytes() == manifest
    assert (tmp_path / "series.1.npz").read_bytes() == payload
    assert not (tmp_path / "series.2.npz").exists()
