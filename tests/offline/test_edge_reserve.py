"""Offline comparison of shared-view reserves. 共享视图预留量的离线比较。"""

import pytest

from tools.edge_reserve import assess_reserve, estimate_reserves


def test_estimates():
    """Earlier peaks need independent axes. 历史峰值分维取最大，保留初始需求。"""
    assert estimate_reserves(
        (10, 3), (20, 6), shell=(14, 5), history=[(14, 2), (12, 4)]
    ) == {
        "initial": (10, 3),
        "margin": (12, 4),
        "candidate": (20, 6),
        "shell": (14, 5),
        "history": (14, 4),
    }
    assert estimate_reserves((12, 4), (20, 6), history=[(14, 2)])["history"] == (14, 4)


def test_cutoff_crossings():
    """Fixed misses can repeat after growth. 扩容后仍按初始预留统计超限和闲置。"""
    # Total only, row only, then both. The repeated peak already fits.
    frames = [(10, 3), (12, 3), (10, 4), (14, 5), (14, 5), (8, 2)]
    assert assess_reserve((10, 3), iter(frames)) == {
        "frames": 6,
        "peak": (14, 5),
        "max_shortfall": (4, 2),
        "max_excess": (2, 1),
        "miss_counts": (3, 3),
        "miss_fraction": 4 / 6,
        "mean_unused": (2 / 6, 1 / 6),
        "growth_counts": (2, 2),
        "growth_events": 3,
        "final_capacity": (15, 5),
    }


def test_empty_view():
    """A first edge must count even from zero. 空视图中首次出现的边仍须计入。"""
    estimates = estimate_reserves((0, 0), (2, 1))
    assert estimates == {"initial": (0, 0), "margin": (0, 0), "candidate": (2, 1)}
    report = assess_reserve(estimates["initial"], [(0, 0), (1, 1)])
    assert report["growth_events"] == 1
    assert report["final_capacity"] == (1, 1)


def test_independent_limits():
    """A row reserve may precede edge allocation. 总边数按需扩容时，保留已有行容量。"""
    report = assess_reserve((0, 4), [(2, 1)])
    assert report["final_capacity"] == (2, 4)
    assert report["growth_counts"] == (1, 0)


@pytest.mark.parametrize(
    "bad", [(-1, 0), (2.5, 1), ("2", 1), (2, True), (1, 2), (2, 0)]
)
def test_bad_counts(bad):
    """Reject imported count errors before scoring. 拒绝错误导入的计数，以免误判。"""
    with pytest.raises(ValueError, match="frame"):
        assess_reserve((2, 1), [bad])


def test_mixed_inputs():
    """Catch a swapped or missing series. 混用较小视图或漏传验证数据时应报错。"""
    with pytest.raises(ValueError, match="candidate"):
        estimate_reserves((10, 3), (12, 2))
    with pytest.raises(ValueError, match="shell"):
        estimate_reserves((10, 3), (12, 4), shell=(8, 3))
    with pytest.raises(ValueError, match="frame"):
        assess_reserve((10, 3), [])
