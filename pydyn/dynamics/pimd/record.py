"""Record the minimal scalar series needed to re-judge a run offline.
记录可离线复判所需的最小标量序列。

A GPU acceptance run that keeps only block means cannot be re-blocked, cannot have
its correlation time estimated and cannot be re-judged under a different cadence --
the earlier estimator investigation had to be repeated on the GPU for exactly that
reason.  This module keeps the smallest thing that avoids it: one scalar per
quantity per sample, plus the identity of the run.

只保留块均值的 GPU 验收运行无法重新分块、无法估计相关时间、也无法换一种节奏复判——之前的
估计量排查正因此不得不在 GPU 上重跑。本模块保留避免该问题的最小内容：每个采样点每个量一个
标量，加上这次运行的身份。
"""

import hashlib
import json
import math
from numbers import Integral
import os
import tempfile
import uuid
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import numpy as np

#: Quantities the recorder can accumulate, with their units.  The caller picks a
#: subset; the default is the estimator set that the acceptance checks read.
#: 记录器可累积的量及其单位。调用方选择子集；默认是验收判据会读的估计量集合。
RECORDABLE = {
    "K_cv": "eV",
    "K_prim": "eV",
    "K_vir": "eV",
    "p_cv": "GPa",
    "p_prim": "GPa",
    "V_spring": "eV",
    "potential_energy": "eV",
    "volume": "Angstrom^3",
    "temperature": "K",
}

DEFAULT_FIELDS = ("K_cv", "K_prim", "p_cv", "volume")


@contextmanager
def _publication_lock(directory):
    """Serialize recorder publication across processes."""
    # Keeping the file in place lets waiters and new writers lock the same inode.
    with (directory / ".pimd-record.lock").open("a+b") as lock:
        if os.name != "nt":
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
            return

        import errno
        import msvcrt
        import time

        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as error:
                if error.errno != errno.EACCES:
                    raise
                time.sleep(0.05)
        try:
            yield
        finally:
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


class ScalarRecorder:
    """Accumulate a scalar series and write it with the run's identity.
    累积标量序列，并与运行身份一起写出。

    Attributes:
        fields: Recorded quantity names. / 记录的量名。
        interval: Record every ``interval`` steps. / 每多少步记录一次。
    """

    def __init__(self, fields=DEFAULT_FIELDS, interval=1):
        """Create a recorder.

        Args:
            fields: Iterable of distinct quantity names from :data:`RECORDABLE`.
                / 量名的可迭代对象，量名须在 :data:`RECORDABLE` 中且不得重复。
            interval: Record one sample every this many steps.
                / 每多少步记一个样本。

        Raises:
            ValueError: If a field is unknown or repeated, or the interval is not positive.
        """
        fields = tuple(fields)
        unknown = [name for name in fields if name not in RECORDABLE]
        if unknown:
            raise ValueError(
                f"unknown recordable fields {unknown}; "
                f"known: {sorted(RECORDABLE)}"
            )
        if len(set(fields)) != len(fields):
            raise ValueError(f"duplicate recordable fields in {fields!r}")
        if isinstance(interval, bool) or not isinstance(interval, Integral) or interval < 1:
            raise ValueError(f"interval must be a positive integer, got {interval!r}")
        self.fields = fields
        self._interval = int(interval)
        self._run_id = None
        self._steps = []
        self._times = []
        self._values = {name: [] for name in self.fields}

    @property
    def interval(self):
        """Absolute step interval shared by the samples and their metadata."""
        return self._interval

    def record(self, step, time, values):
        """Append a sample when the absolute step is a multiple of the interval.

        Args:
            step: Step index. / 步索引。
            time: Simulation time in picoseconds. / 模拟时间（ps）。
            values: Mapping from field name to value. / 量名到数值的映射。

        Raises:
            ValueError: If a requested field is missing or not finite.
        """
        # Validate everything first, then commit in one go.  Appending per field
        # let a rejected value leave the earlier fields already written, so the
        # series ended up with columns of different lengths and every later
        # statistic silently misaligned.
        # 先全部校验再一次性提交。逐字段追加会让被拒的值留下已写好的前面字段，序列于是出现列长
        # 不一致，之后所有统计静默错位。
        # Convert everything -- including step and time -- before appending
        # anything.  Converting step last meant a first record with a bad step left
        # its values already written, giving columns of different lengths.
        # 在追加任何东西之前转换全部输入，包括 step 与 time。把 step 的转换留到最后，会让一条
        # 非法首行把数值先写进去，造成列长不一致。
        try:
            pending_step = int(step)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"step must be an integer, got {step!r}") from error
        if isinstance(step, (bool, np.bool_)) or (
            not isinstance(step, (str, bytes, bytearray)) and step != pending_step
        ):
            raise ValueError(f"step must be integral, got {step!r}")
        if not np.iinfo(np.int64).min <= pending_step <= np.iinfo(np.int64).max:
            raise ValueError(f"step must fit in int64, got {step!r}")
        if self._steps and pending_step <= self._steps[-1]:
            raise ValueError(
                f"step must increase: {pending_step} after {self._steps[-1]}"
            )
        if pending_step % self.interval:
            return

        pending_time = float(time)
        if not math.isfinite(pending_time):
            raise ValueError(f"non-finite time: {time}")

        pending = []
        for name in self.fields:
            if name not in values:
                raise ValueError(f"missing recorded field {name!r}")
            value = float(values[name])
            if not math.isfinite(value):
                raise ValueError(f"non-finite value for {name!r}: {value}")
            pending.append(value)

        if self._times and pending_time < self._times[-1]:
            raise ValueError(f"time must not decrease: {pending_time}")

        for name, value in zip(self.fields, pending):
            self._values[name].append(value)
        self._times.append(pending_time)
        self._steps.append(pending_step)  # Publish the complete row to snapshot readers.

    def series(self):
        """Return the accumulated series as arrays.
        把累积的序列作为数组返回。
        """
        # The simulation appends from one producer. Capture the committed step
        # count once, then copy the same prefix from each append-only column.
        count = len(self._steps)
        data = {
            "step": np.asarray(self._steps[:count], dtype=np.int64),
            "time_ps": np.asarray(self._times[:count], dtype=float),
        }
        for name in self.fields:
            data[name] = np.asarray(self._values[name][:count], dtype=float)
        return data

    def __len__(self):
        return len(self._steps)

    @staticmethod
    def _fingerprint(identity):
        """Stable digest of a run identity, used to decide directory ownership.
        运行身份的稳定摘要，用于判定目录归属。
        """
        payload = json.dumps(identity, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def flush(self, directory, identity, finished=False):
        """Publish the series so far, generation by generation.

        Three failure modes drove this shape:

        - a configuration fingerprint is not run ownership, so two recorders with
          the same identity could overwrite each other;
        - writing ``series``, ``meta`` and ``finished`` in sequence is not atomic, so
          a failure between them left a new series next to an old metadata block;
        - a completed snapshot must not be replaced by a different run.

        Each flush stages its samples privately, then acquires the directory's
        publication lock. Under the lock it checks ownership, publishes a new
        generation, and switches ``manifest.json`` atomically. Readers can follow
        any observed manifest to unchanged generation files.

        三种失败模式决定了这个形状：配置指纹不是运行归属；顺序写三个文件不是原子操作；完成
        快照不能被另一次运行替换。每次 flush 先写带代数的数据文件，最后原子切换 manifest，
        因此切换前的任何失败都留下上一代可读。

        Args:
            directory: Target directory. / 目标目录。
            identity: JSON-able run identity. / 可 JSON 化的运行身份。
            finished: Also mark the run complete. / 是否标记运行完成。

        Raises:
            FileExistsError: If the directory belongs to another run, holds a
                completed snapshot, or the new series is not an extension of the
                stored one.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        series = self.series()
        identity = deepcopy(identity)
        meta = {
            "complete": bool(finished),
            "fields": list(self.fields),
            "units": {name: RECORDABLE[name] for name in self.fields},
            "interval": self.interval,
            "samples": series["step"].size,
            "identity": identity,
            "run_fingerprint": self._fingerprint(identity),
        }
        with tempfile.TemporaryDirectory(prefix=".pimd-record-", dir=directory) as temporary:
            stage = Path(temporary)
            np.savez_compressed(stage / "series.npz", **series)
            if finished:
                (stage / "finished").write_text("ok\n")
            with _publication_lock(directory):
                self._publish_generation(directory, stage, series, meta)

    def _publish_generation(self, directory, stage, series, meta):
        manifest_path = directory / "manifest.json"
        legacy_meta = directory / "meta.json"
        finished_path = directory / "finished"

        if self._run_id is None:
            self._run_id = uuid.uuid4().hex

        previous = None
        if os.path.lexists(manifest_path):
            previous = json.loads(manifest_path.read_text())
            if previous.get("run_id") != self._run_id:
                raise FileExistsError(
                    f"{directory} belongs to run {previous.get('run_id', '?')[:12]}; "
                    f"this recorder is run {self._run_id[:12]}. Use a fresh directory "
                    "or pass the original run_id to continue it."
                )
        elif legacy_meta.is_file():
            # A directory written by the older format has no run id, so ownership
            # cannot be established: fail closed rather than overwrite.
            # 旧格式目录没有运行 id，归属无法确立：按保守处理，不覆盖。
            raise FileExistsError(
                f"{directory} holds a recording from the older format (no run id); "
                "refusing to overwrite it"
            )

        has_marker = os.path.lexists(finished_path)
        complete = previous is not None and previous.get("complete")
        repair_marker = (
            complete and meta["complete"] and not has_marker
            and all(meta[name] == previous.get(name) for name in ("samples", "fields", "interval"))
        )
        if complete and not repair_marker:
            raise FileExistsError(f"{directory} holds a completed snapshot")
        if has_marker:
            raise FileExistsError(
                f"{directory} is already marked finished; refusing to revise it"
            )

        if previous is not None:
            # ``run_id`` answers "is this the same recording"; it does not answer
            # "is this the same configuration".  Without this check a run could
            # flush model A, keep recording, then flush model B and have every
            # earlier sample relabelled as B -- the data stays valid while its
            # scientific identity is rewritten.
            # ``run_id`` 回答"是不是同一次记录"，不回答"是不是同一套配置"。缺了这条检查，
            # 一次运行可以先按模型 A flush、继续记录、再按模型 B flush，于是所有早期样本都被
            # 重新标成 B——数据仍然合法，而它的科学身份被改写。
            current = meta["run_fingerprint"]
            if previous.get("run_fingerprint") not in (None, current):
                raise FileExistsError(
                    f"{directory} was recorded under a different configuration "
                    f"({str(previous.get('run_fingerprint'))[:12]} vs "
                    f"{current[:12]}); the identity of a run cannot change"
                )
            self._require_prefix(directory, previous, series)

        # A retry interrupted after the manifest switch can finish the marker.
        if repair_marker:
            os.replace(stage / "finished", finished_path)
            return

        # Keep every existing generation file, including orphans from a failed publication.
        generation = int(previous["generation"]) + 1 if previous else 1
        while True:
            series_path = directory / f"series.{generation}.npz"
            meta_path = directory / f"meta.{generation}.json"
            if not (os.path.lexists(series_path) or os.path.lexists(meta_path)):
                break
            generation += 1

        meta.update(run_id=self._run_id, generation=generation)
        metadata_text = json.dumps(meta, indent=2, sort_keys=True) + "\n"
        stage_meta = stage / "meta.json"
        stage_manifest = stage / "manifest.json"
        stage_meta.write_text(metadata_text)
        stage_manifest.write_text(metadata_text)
        os.replace(stage / "series.npz", series_path)
        os.replace(stage_meta, meta_path)
        os.replace(stage_manifest, manifest_path)

        if meta["complete"]:
            os.replace(stage / "finished", finished_path)

    @staticmethod
    def _require_prefix(directory, previous, series):
        """Refuse a series that is not an extension of the stored one.

        Args:
            directory: Run directory. / 运行目录。
            previous: Current manifest. / 当前 manifest。
            series: Snapshot staged for publication. / 已暂存的待发布数据。

        Raises:
            FileExistsError: If the stored samples are not a prefix of the new ones.
        """
        stored = directory / f"series.{previous['generation']}.npz"
        if not stored.is_file():
            raise FileExistsError(
                f"{directory} references generation {previous['generation']} but its "
                "data file is missing"
            )
        with np.load(stored) as loaded:
            for name in loaded.files:
                old = loaded[name]
                if name not in series:
                    raise FileExistsError(f"stored field {name!r} is not recorded now")
                new = series[name]
                if new.shape[0] < old.shape[0]:
                    raise FileExistsError(
                        f"the new series is shorter than the stored one "
                        f"({new.shape[0]} < {old.shape[0]}); refusing to truncate"
                    )
                if not np.array_equal(new[: old.shape[0]], old):
                    raise FileExistsError(
                        f"the new series is not an extension of the stored one "
                        f"(field {name!r} differs)"
                    )

    def save(self, directory, identity):
        """Finalise the recording: publish a generation and mark it complete.

        Each flush writes ``series.<gen>.npz`` and ``meta.<gen>.json`` and then
        switches ``manifest.json`` atomically, so an interrupted write leaves the
        previous generation readable.  ``save`` is the finalising call and adds the
        ``finished`` marker; a directory belonging to another run is still refused.

        每次 flush 写入 ``series.<gen>.npz`` 与 ``meta.<gen>.json``，然后原子切换
        ``manifest.json``，因此中断的写入会留下上一代可读。``save`` 是收尾调用，额外写
        ``finished`` 标记；属于另一次运行的目录仍会被拒绝。

        Args:
            directory: Target directory. / 目标目录。
            identity: Arbitrary JSON-serialisable run identity. / 可 JSON 化的运行身份。

        Raises:
            FileExistsError: If the directory already holds a recorded run.
        """
        # ``save`` is the finalising call: it may follow this run's own flushes,
        # but must still refuse another run's directory.  The ownership check in
        # ``flush`` carries that distinction.
        # ``save`` 是收尾调用：可以在本次运行自己的 flush 之后执行，但仍须拒绝别人的目录。
        # 这个区分由 ``flush`` 里的归属检查承担。
        self.flush(Path(directory), identity, finished=True)

    @staticmethod
    def load(directory):
        """Load the current generation of a recorded run.

        Args:
            directory: Directory written by :meth:`flush` or :meth:`save`.
                / :meth:`flush` 或 :meth:`save` 写出的目录。

        Returns:
            ``(series, meta)``.

        Raises:
            FileNotFoundError: If the directory holds no recording.
        """
        directory = Path(directory)
        manifest_path = directory / "manifest.json"
        if manifest_path.is_file():
            meta = json.loads(manifest_path.read_text())
            series_path = directory / f"series.{meta['generation']}.npz"
            if not series_path.is_file():
                raise FileNotFoundError(
                    f"{directory} references generation {meta['generation']} but its "
                    "data file is missing"
                )
            with np.load(series_path) as loaded:
                series = {name: loaded[name] for name in loaded.files}
            if meta.get("samples") is not None:
                for name, values in series.items():
                    if values.shape[0] != meta["samples"]:
                        raise ValueError(
                            f"{directory} is inconsistent: field {name!r} has "
                            f"{values.shape[0]} samples, metadata says "
                            f"{meta['samples']}"
                        )
            return series, meta

        # Legacy single-generation layout.
        legacy_meta = directory / "meta.json"
        legacy_series = directory / "series.npz"
        if not legacy_meta.is_file() or not legacy_series.is_file():
            raise FileNotFoundError(f"{directory} holds no recorded run")
        meta = json.loads(legacy_meta.read_text())
        with np.load(legacy_series) as loaded:
            series = {name: loaded[name] for name in loaded.files}
        return series, meta

    @staticmethod
    def reblock(series, field, blocks):
        """Recompute block statistics from a saved series.

        Different block counts than the original run are the point: the correlation
        time and the naive ``sd/sqrt(n)`` can then be compared instead of trusted.

        用与原始运行**不同的**块数重算是重点：这样可以直接比较相关时间与朴素的
        ``sd/√n``，而不是相信其中任何一个。

        Args:
            series: Output of :meth:`load`'s first element. / :meth:`load` 的第一项。
            field: Quantity name present in the series. / 序列中的量名。
            blocks: Number of contiguous blocks. / 连续块的个数。

        Returns:
            A dict with ``means``, ``counts``, ``mean``, ``spread``, ``stderr`` and
            ``relative_spread``.

        Raises:
            ValueError: If the field is absent or the block count is unusable.
        """
        if field not in series:
            raise ValueError(f"field {field!r} is not in the series")
        values = np.asarray(series[field], dtype=float)
        if values.size < 2:
            raise ValueError("need at least two samples")
        if not (2 <= int(blocks) <= values.size):
            raise ValueError(
                f"require 2 <= blocks ({blocks}) <= samples ({values.size})"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("series contains a non-finite value")

        parts = np.array_split(values, int(blocks))
        if any(part.size == 0 for part in parts):
            raise ValueError("a block came out empty")
        means = np.array([part.mean() for part in parts])
        spread = float(means.std(ddof=1))
        stderr = spread / math.sqrt(len(means))
        overall = float(values.mean())
        return {
            "means": [float(value) for value in means],
            "counts": [int(part.size) for part in parts],
            "mean": overall,
            "spread": spread,
            "stderr": stderr,
            "relative_spread": spread / max(abs(overall), 1e-30),
        }
