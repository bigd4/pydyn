"""CPU tests for the resume comparison.
续跑比较的 CPU 测试。

The example used to print a position gap and nothing else, so a broken resume still
exited successfully.  The comparison is a pure function over arrays precisely so that
"a bad resume must fail" can be tested without a GPU.

示例原先只打印位置差，坏掉的续跑仍能正常退出。把比较做成对数组的纯函数，正是为了在没有 GPU 的
情况下也能测"坏续跑必须失败"。
"""

import numpy as np
import pytest

from pydyn.dynamics.pimd_verify import compare_trajectories, relative_gap

TOLERANCES = {"positions": 1e-5, "momenta": 1e-4, "box": 1e-6}


def _reference(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "positions": rng.normal(size=(4, 6, 3)),
        "momenta": rng.normal(size=(4, 6, 3)),
        "box": rng.normal(size=(3, 3)),
    }


class TestRelativeGap:
    def test_identical_inputs_give_zero(self):
        reference = _reference()
        for values in reference.values():
            assert relative_gap(values, values) == pytest.approx(0.0)

    def test_a_small_perturbation_is_small(self):
        reference = _reference()
        perturbed = reference["positions"] * (1 + 1e-7)
        assert relative_gap(perturbed, reference["positions"]) < 1e-6

    def test_a_nan_never_counts_as_small(self):
        reference = _reference()
        broken = reference["positions"].copy()
        broken[0, 0, 0] = np.nan
        assert relative_gap(broken, reference["positions"]) == np.inf

    def test_a_shape_mismatch_is_infinite(self):
        reference = _reference()
        assert relative_gap(reference["positions"][:2], reference["positions"]) == np.inf


class TestComparison:
    def test_an_identical_resume_passes(self):
        reference = _reference()
        gaps, failures = compare_trajectories(reference, reference, TOLERANCES)
        assert failures == []
        assert set(gaps) == set(TOLERANCES)

    def test_a_perturbed_resume_within_tolerance_passes(self):
        reference = _reference()
        resumed = {k: v * (1 + 1e-8) for k, v in reference.items()}
        _, failures = compare_trajectories(resumed, reference, TOLERANCES)
        assert failures == []

    def test_a_divergent_resume_fails(self):
        """The case the old example would have exited zero on."""
        reference = _reference()
        resumed = dict(reference)
        resumed["positions"] = reference["positions"] + 1.0
        _, failures = compare_trajectories(resumed, reference, TOLERANCES)
        assert any("positions" in failure for failure in failures)

    def test_a_nan_resume_fails(self):
        reference = _reference()
        resumed = dict(reference)
        resumed["momenta"] = reference["momenta"].copy()
        resumed["momenta"][1, 2, 0] = np.inf
        _, failures = compare_trajectories(resumed, reference, TOLERANCES)
        assert any("momenta" in failure for failure in failures)

    def test_a_missing_component_fails(self):
        reference = _reference()
        resumed = {"positions": reference["positions"]}
        _, failures = compare_trajectories(resumed, reference, TOLERANCES)
        assert any("missing" in failure for failure in failures)

    def test_every_failing_component_is_reported(self):
        reference = _reference()
        resumed = {k: v + 10.0 for k, v in reference.items()}
        _, failures = compare_trajectories(resumed, reference, TOLERANCES)
        assert len(failures) == len(TOLERANCES)
