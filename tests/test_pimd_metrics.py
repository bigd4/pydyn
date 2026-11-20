"""CPU tests for the GPU-check acceptance criteria.
GPU 检查判据的 CPU 测试。

Every case here is a counterexample from a review that the GPU scripts used to
pass.  They live on the CPU side so a broken criterion costs seconds instead of a
job.

这里每个用例都是审查中"GPU 脚本当年会放过"的反例。放在 CPU 侧，使判据写坏的代价是几秒
而不是一个作业。
"""

import numpy as np
import pytest

from tests.gpu_checks._metrics import (
    block_statistics,
    constant_check,
    constant_problem,
    dt_scan_problem,
    fit_order,
    plateau_problem,
    plateau_verdict,
)


class TestBlockStatistics:
    def test_uses_every_sample_not_the_block_end(self):
        """The review's counterexample: ends look fine, the means do not."""
        samples = [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]
        stats = block_statistics(samples, blocks=2)
        assert stats["means"] == [2.5, 2.5]
        # End-point sampling would have reported 10 and 10.
        assert stats["mean"] == pytest.approx(2.5)
        assert stats["counts"] == [4, 4]

    def test_records_sample_counts(self):
        stats = block_statistics(list(range(10)), blocks=5)
        assert sum(stats["counts"]) == 10
        assert all(count == 2 for count in stats["counts"])

    @pytest.mark.parametrize(
        "samples, blocks",
        [([1.0], 2), ([1.0, 2.0], 3), ([], 1), ([1.0, np.nan], 2)],
    )
    def test_rejects_unusable_input(self, samples, blocks):
        with pytest.raises(ValueError):
            block_statistics(samples, blocks)


class TestPlateauVerdict:
    def test_linear_drift_is_rejected(self):
        """The review's example: K_cv rising linearly 1..10 must not pass."""
        stats = block_statistics(np.linspace(1.0, 10.0, 1000), blocks=10)
        verdict, detail = plateau_verdict(stats)
        assert verdict == "drift", detail

    def test_a_small_spread_with_a_random_wobble_is_a_plateau(self):
        """The GPU rerun's false failure: ratio 1.2 on a 1.9-sigma difference."""
        rng = np.random.default_rng(11)
        series = rng.normal(23.7, 0.05, 4000)
        stats = block_statistics(series, blocks=10)
        verdict, detail = plateau_verdict(stats)
        assert verdict == "plateau", detail

    def test_a_settled_series_is_a_plateau(self):
        rng = np.random.default_rng(3)
        stats = block_statistics(rng.normal(23.7, 0.5, 4000), blocks=10)
        verdict, _ = plateau_verdict(stats)
        assert verdict == "plateau"

    def test_constant_series_cannot_be_judged(self):
        stats = block_statistics([5.0] * 100, blocks=10)
        verdict, _ = plateau_verdict(stats)
        assert verdict == "insufficient"

    def test_zero_spread_with_a_trend_is_a_drift(self):
        """A step change gives no spread inside each half but a clear trend."""
        samples = [1.0] * 50 + [2.0] * 50
        stats = block_statistics(samples, blocks=2)
        verdict, _ = plateau_verdict(stats)
        assert verdict == "drift"


class TestFitOrder:
    def test_a_clean_second_order_scan_passes(self):
        dts = np.array([0.5, 0.25, 0.125])
        order, usable, verdict = fit_order(dts, (dts / 0.5) ** 2 * 1e-3)
        assert verdict == "second-order"
        assert order == pytest.approx(2.0, abs=1e-9)
        assert usable == 3

    def test_a_worse_finest_step_is_rejected(self):
        """The review's counterexample: the third point blows up by 40x."""
        dts = np.array([0.5, 0.25, 0.125])
        order, _, verdict = fit_order(dts, np.array([4e-4, 1e-4, 4e-3]))
        assert order < 0.0
        assert verdict == "not-second-order"

    def test_first_order_is_rejected(self):
        dts = np.array([0.5, 0.25, 0.125])
        _, _, verdict = fit_order(dts, dts)
        assert verdict == "not-second-order"

    @pytest.mark.parametrize(
        "dts, values",
        [
            ([0.5], [1e-3]),
            ([0.5, 0.5], [1e-3, 1e-4]),
            ([0.5, -0.25], [1e-3, 1e-4]),
            ([0.5, 0.25], [1e-3, np.nan]),
            ([0.5, 0.25, 0.125], [1e-3, 1e-4]),
        ],
    )
    def test_rejects_malformed_scans(self, dts, values):
        with pytest.raises(ValueError):
            fit_order(dts, values)

    def test_zero_errors_leave_too_few_points(self):
        order, usable, verdict = fit_order(
            np.array([0.5, 0.25, 0.125]), np.array([1e-3, 0.0, 0.0])
        )
        assert verdict == "insufficient"
        assert usable == 1
        assert order is None


class TestClassLevelConstraintOverride:
    """R4: replacing ``RemoveCOMMomentum.apply`` itself must be detected."""

    def test_a_monkeypatched_class_method_is_refused(self):
        from pydyn.constraints import RemoveCOMMomentum
        from pydyn.dynamics.ensembles.pimd import PIMDBase

        original = RemoveCOMMomentum.apply
        try:
            RemoveCOMMomentum.apply = lambda self, state, context: setattr(
                state, "box", state.box * 2.0
            )
            with pytest.raises(NotImplementedError, match="not the built-in"):
                PIMDBase._check_constraint(RemoveCOMMomentum())
        finally:
            RemoveCOMMomentum.apply = original

    def test_the_genuine_builtin_passes(self):
        from pydyn.constraints import RemoveCOMMomentum
        from pydyn.dynamics.ensembles.pimd import PIMDBase

        PIMDBase._check_constraint(RemoveCOMMomentum())


class TestReboundDetection:
    """R1: a global slope must not hide a rebound at the finest step."""

    def test_middle_point_outlier_is_caught(self):
        """The review's counterexample: ends look second order, the middle is wrong."""
        order, usable, verdict = fit_order(
            np.array([0.5, 0.25, 0.125]),
            np.array([4e-4, 1e-7, 2.5e-5]),
        )
        assert order == pytest.approx(2.0, abs=1e-6)     # the global slope is fooled
        assert verdict == "not-second-order"             # the local orders are not
        assert usable == 3

    def test_a_monotone_scan_still_passes(self):
        dts = np.array([0.5, 0.25, 0.125])
        _, _, verdict = fit_order(dts, 1e-3 * (dts / 0.5) ** 2)
        assert verdict == "second-order"

    def test_unsorted_input_is_handled(self):
        """Sorting is by dt, so a shuffled scan gives the same verdict."""
        dts = np.array([0.125, 0.5, 0.25])
        values = 1e-3 * (dts / 0.5) ** 2
        _, _, verdict = fit_order(dts, values)
        assert verdict == "second-order"


class TestAnalyticConstant:
    """R2: P=1 makes K_cv an analytic constant; that is not a failed plateau."""

    def test_a_matching_constant_is_accepted(self):
        value = 0.15511199871860998
        verdict, detail = constant_check([value] * 1000, value)
        assert verdict == "constant-matches", detail

    def test_a_wrong_constant_is_rejected(self):
        verdict, _ = constant_check([2.0] * 100, 1.0)
        assert verdict == "constant-mismatch"

    def test_a_fluctuating_series_is_not_constant(self):
        rng = np.random.default_rng(5)
        verdict, _ = constant_check(rng.normal(1.0, 0.1, 500), 1.0)
        assert verdict == "not-constant"

    def test_the_plateau_test_still_says_insufficient(self):
        """The pure function keeps its conservative answer for constants."""
        verdict, _ = plateau_verdict(block_statistics([5.0] * 100, blocks=10))
        assert verdict == "insufficient"


class TestDirectionSymmetry:
    """R1: the direction check must not prefer one sign.

    The first version counted only steps that go *up*, so every downward trend
    scored zero and was passed as a plateau.  Directionality is the net
    displacement over the total variation, which is symmetric by construction and
    also catches a step change.

    第一版只数上升步，于是所有下降趋势记成零并被当作平台通过。方向性取净位移与总变差之比，
    按构造对称，也能抓住阶跃。
    """

    @pytest.mark.parametrize(
        "series",
        [
            np.linspace(1.0, 10.0, 1000),
            np.linspace(10.0, 1.0, 1000),
            np.repeat([1.0, 10.0], 500),
            np.repeat([10.0, 1.0], 500),
        ],
        ids=["ramp-up", "ramp-down", "step-up", "step-down"],
    )
    def test_trends_are_rejected_in_both_directions(self, series):
        stats = block_statistics(series, blocks=10)
        verdict, detail = plateau_verdict(stats)
        assert verdict == "drift", detail
        assert stats["directionality"] > 0.9

    def test_time_reversal_gives_the_same_verdict(self):
        forward = np.linspace(1.0, 10.0, 1000)
        backward = forward[::-1]
        assert (
            plateau_verdict(block_statistics(forward, blocks=10))[0]
            == plateau_verdict(block_statistics(backward, blocks=10))[0]
            == "drift"
        )

    def test_noise_stays_a_plateau(self):
        rng = np.random.default_rng(17)
        stats = block_statistics(rng.normal(20.0, 0.5, 4000), blocks=10)
        assert plateau_verdict(stats)[0] == "plateau"
        assert stats["directionality"] < 0.75


class TestVerdictMapping:
    """R2: the gap was in the *caller*, so the mapping is now tested directly."""

    def test_dt_scan_problem(self):
        assert dt_scan_problem("second-order", 1.95, 3) is None
        assert "not converge" in dt_scan_problem("not-second-order", -1.6, 3)
        assert "usable points" in dt_scan_problem("insufficient", None, 1)

    def test_dt_scan_problem_labels_the_channel(self):
        assert "NPH" in dt_scan_problem("not-second-order", 0.5, 3, label="NPH")

    def test_plateau_problem(self):
        assert plateau_problem("plateau", "ok") is None
        assert "has not settled" in plateau_problem("drift", "ramp")
        assert "has not settled" in plateau_problem("insufficient", "flat")

    @pytest.mark.parametrize(
        "verdict", ["constant-mismatch", "not-constant"]
    )
    def test_only_a_matching_constant_is_accepted(self, verdict):
        """The review's gap: ``not-constant`` used to be silently accepted."""
        assert constant_problem(verdict, "detail") is not None

    def test_a_matching_constant_passes(self):
        assert constant_problem("constant-matches", "ok") is None

    def test_the_p1_fluctuating_case_is_now_a_failure(self):
        """End to end through the pure functions: [0,2] alternation must fail."""
        verdict, detail = constant_check([0.0, 2.0] * 500, 1.0)
        assert verdict == "not-constant"
        assert constant_problem(verdict, detail) is not None
