"""Exercise an interrupted pyGAS run and fresh-process continuation."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from pydyn.checkpoint import read_checkpoint_frame
from .sampling import make_metad


class History:
    """A second history owner with a finite in-memory buffer."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.times = []
        self.errors = []

    def checkpoint_config(self):
        # The next job can supply a larger buffer for the same history.
        return {}

    def after_step(self, sim, candidate):
        assert candidate.conditions is sim.conditions
        assert candidate.conditions_clock == (sim.step_count, sim.time)
        assert candidate.step == sim.step_count + 1
        assert candidate.time == sim.time + sim.dt
        if len(self.times) == self.capacity:
            raise OverflowError("time history full")
        self.times.append(candidate.time)

    def on_error(self, sim, error):
        self.errors.append((error, sim.step_count))

    def state_dict(self, state, conditions):
        return {"times": self.times}

    def load_state_dict(self, saved, state, conditions):
        self.times = saved["times"]


def main(root, failure, resume):
    checkpoint = root / "latest.npz"
    frames = []
    if not resume:
        # The uninterrupted trajectory also creates the frozen TorchScript file.
        reference, _ = make_metad(root, "continuous", frames)
        reference.run(4)
        np.savez(root / "control.npz", **{
            key: np.stack([frame[key] for frame in frames[2:]]) for key in frames[0]
        })
        frames = []

    segment = "recovered" if resume else "prefix"
    sim, bias = make_metad(root, segment, frames)
    history = History(3 if failure == "commit" and not resume else 4)
    sim.hooks.append(history)
    sim.checkpoint_every(2, checkpoint)
    events = []

    def output(driver):
        step = driver.step_count
        assert step == bias.runtime.last_step == len(history.times)
        assert bias.runtime.state["saved_cv_nums"].item() == step // 2
        assert frames[-1]["step"] == step
        if step == 2:
            assert not checkpoint.exists()
        else:
            assert read_checkpoint_frame(checkpoint).step == 2
        events.append(("observe", step))
        if failure == "observer" and not resume and step == 4:
            (root / "unavailable" / "data").write_text(str(step))

    sim.attach(output, interval=2)
    replace = os.replace

    def publish(source, target):
        result = replace(source, target)
        if Path(target) == checkpoint:
            events.append(("publish", sim.step_count))
        return result

    if resume:
        sim.restore_checkpoint(checkpoint)
        assert sim.step_count == bias.runtime.last_step == len(history.times) == 2
        assert bias.runtime.model_calls == 0
        sim.prepare()
        with patch("os.replace", publish):
            sim.run(2)
        assert events == [("observe", 4), ("publish", 4)]
        assert bias.runtime.model_calls == 2 and not history.errors
        assert read_checkpoint_frame(checkpoint).step == 4
        assert [frame["step"] for frame in frames] == [3, 4]
        with np.load(root / "control.npz", allow_pickle=False) as control:
            for key in control.files:
                np.testing.assert_array_equal([frame[key] for frame in frames], control[key])
        return

    sim.prepare()
    with patch("os.replace", publish):
        sim.run(2)
        assert events == [("observe", 2), ("publish", 2)]
        saved = checkpoint.read_bytes()
        error = OverflowError if failure == "commit" else FileNotFoundError
        with pytest.raises(error) as raised:
            sim.run(3)
    completed = 3 if failure == "commit" else 4
    assert (sim.step_count, sim.time) == (completed, completed * sim.dt)
    assert [frame["step"] for frame in frames] == list(range(1, completed + 1))
    if failure == "observer":
        assert events.pop() == ("observe", 4)
    assert events == [("observe", 2), ("publish", 2)]
    hills = (root / "prefix-sampling" / "GASGaussian.txt").read_text().splitlines()
    assert len(hills) == completed // 2
    for operation in (sim.step, sim.prepare, lambda: sim.save_checkpoint(root / "bad.npz")):
        with pytest.raises(RuntimeError):
            operation()
    assert history.errors == [(raised.value, completed)]
    assert checkpoint.read_bytes() == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("failure", choices=["commit", "observer"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    main(args.root, args.failure, args.resume)
