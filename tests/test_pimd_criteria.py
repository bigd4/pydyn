"""CPU tests for the shared acceptance criteria.
共享验收判据的 CPU 测试。

The criteria were duplicated between the online runner and the offline rejudge, and
the rejudge could upgrade an interrupted prefix into a protocol pass.  Both are now
one function with an explicit scope.

判据此前在执行脚本与复判脚本中各有一份，且复判可以把被中断的前缀升级成协议通过。现在只有
一个函数，并带明确的适用范围。
"""

import numpy as np
import pytest

from tests.gpu_checks._criteria import BUDGET, COMPLETE_FRACTION, judge


def _series(duration_ps, samples=2000, scale=20.0, seed=3, noise=0.001):
    rng = np.random.default_rng(seed)
    times = np.linspace(0.0, duration_ps, samples)
    return {
        "time_ps": times,
        "K_cv": rng.normal(scale, noise, samples),
        "potential_energy": rng.normal(-640.0, 0.01, samples),
        "p_cv": rng.normal(0.5, 1e-4, samples),
        "volume": rng.normal(3300.0, 1.0, samples),
    }


class TestScope:
    def test_a_complete_run_is_a_protocol_acceptance(self):
        verdicts, overall, scope = judge(
            _series(40.0), "nvt", 0.0, 2.0,
            declared_sample_ps=40.0, complete=True,
        )
        assert scope == "protocol-acceptance"
        assert overall == "pass", verdicts

    def test_a_short_series_is_only_a_prefix(self):
        """The review's case: 10 ps cannot be a 40 ps protocol pass."""
        verdicts, overall, scope = judge(
            _series(10.0), "nvt", 0.0, 2.0,
            declared_sample_ps=40.0, complete=True,
        )
        assert scope == "prefix-diagnostic"
        assert overall == "partial"

    def test_an_unfinished_recording_is_a_prefix(self):
        _, overall, scope = judge(
            _series(40.0), "nvt", 0.0, 2.0,
            declared_sample_ps=40.0, complete=False,
        )
        assert scope == "prefix-diagnostic"
        assert overall == "partial"

    def test_the_completeness_threshold_is_a_fraction(self):
        """Just under the declared duration is still a prefix."""
        verdicts, overall, _ = judge(
            _series(40.0 * COMPLETE_FRACTION * 0.9), "nvt", 0.0, 2.0,
            declared_sample_ps=40.0, complete=True,
        )
        assert overall == "partial"


class TestScopingOfTargets:
    def test_volume_is_not_judged_in_nvt(self):
        verdicts, _, _ = judge(
            _series(40.0), "nvt", 0.0, 2.0, declared_sample_ps=40.0, complete=True
        )
        assert "volume" not in verdicts
        assert "volume_fluctuation" not in verdicts

    def test_volume_and_pressure_are_judged_in_npt(self):
        verdicts, overall, _ = judge(
            _series(40.0), "npt", 0.5, 2.0, declared_sample_ps=40.0, complete=True
        )
        assert "volume" in verdicts
        assert "pressure" in verdicts
        assert "volume_fluctuation" in verdicts
        assert verdicts["volume_fluctuation"]["status"] == "reported_only"
        assert overall == "pass", verdicts

    def test_a_wrong_pressure_fails_npt(self):
        series = _series(40.0)
        series["p_cv"] = np.full(2000, 0.9)
        verdicts, overall, _ = judge(
            series, "npt", 0.5, 2.0, declared_sample_ps=40.0, complete=True
        )
        assert verdicts["pressure"]["status"] == "insufficient"
        assert overall == "insufficient"


class TestRefusal:
    def test_a_budget_miss_is_insufficient_not_pass(self):
        # The block-mean standard error is spread/sqrt(blocks), not
        # spread/sqrt(samples-per-block): with 2000 samples over 20 blocks a spread
        # of 20 on a mean of 20 lands near 2.3% relative, just past the 2% budget.
        # 块均值标准误是 spread/sqrt(块数)，不是 spread/sqrt(每块样本数)：2000 样本分 20 块时，
        # 均值 20 上散布 20 约为 2.3%，刚好超出 2% 预算。
        series = _series(40.0, noise=20.0)
        verdicts, overall, _ = judge(
            series, "nvt", 0.0, 2.0, declared_sample_ps=40.0, complete=True
        )
        assert verdicts["K_cv"]["relative_stderr"] > BUDGET["K_cv"]
        assert verdicts["K_cv"]["status"] == "insufficient"
        assert overall == "insufficient"

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda s: s.update({"K_cv": s["K_cv"][:1], "time_ps": s["time_ps"][:1]}),
            lambda s: s["K_cv"].__setitem__(5, np.nan),
            lambda s: s.pop("potential_energy"),
        ],
    )
    def test_unusable_series_are_rejected(self, mutate):
        series = _series(40.0)
        mutate(series)
        with pytest.raises(ValueError):
            judge(series, "nvt", 0.0, 2.0,
                  declared_sample_ps=40.0, complete=True)


class TestIntegrity:
    """R6: statistics on a corrupt series are meaningless, however small the error."""

    def test_misaligned_columns_are_rejected(self):
        series = _series(40.0)
        series["K_cv"] = series["K_cv"][:100]
        with pytest.raises(ValueError, match="misaligned"):
            judge(series, "nvt", 0.0, 2.0,
                  declared_sample_ps=40.0, complete=True)

    def test_a_jump_appended_to_a_short_series_is_rejected(self):
        """The review's case: 1 ps of data with a 40 ps point appended."""
        series = _series(1.0, samples=1999)
        times = np.append(series["time_ps"], 40.0)
        series["time_ps"] = times
        for name in ("K_cv", "potential_energy", "p_cv", "volume"):
            series[name] = np.append(series[name], series[name][-1])
        with pytest.raises(ValueError, match="cadence"):
            judge(series, "nvt", 0.0, 2.0,
                  declared_sample_ps=40.0, complete=True)

    def test_a_non_monotone_clock_is_rejected(self):
        series = _series(40.0)
        series["time_ps"][5] = series["time_ps"][4]
        with pytest.raises(ValueError, match="increase"):
            judge(series, "nvt", 0.0, 2.0,
                  declared_sample_ps=40.0, complete=True)

    def test_unknown_completion_fails_closed(self):
        """No evidence of completion is not evidence of completion."""
        _, overall, scope = judge(
            _series(40.0), "nvt", 0.0, 2.0,
            declared_sample_ps=40.0, complete=None,
        )
        assert overall == "partial"
        assert scope == "prefix-diagnostic"

    def test_a_changed_ensemble_is_marked_exploratory(self):
        _, overall, scope = judge(
            _series(40.0), "nvt", 0.0, 2.0,
            declared_sample_ps=40.0, complete=True, declared_ensemble="npt",
        )
        assert scope == "exploratory-rejudge"

    def test_the_same_ensemble_keeps_the_protocol_scope(self):
        _, _, scope = judge(
            _series(40.0), "nvt", 0.0, 2.0,
            declared_sample_ps=40.0, complete=True, declared_ensemble="nvt",
        )
        assert scope == "protocol-acceptance"
