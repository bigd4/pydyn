"""Pure post-processing for the GPU checks, so the criteria are CPU-testable.
GPU 检查的纯后处理，使判据可以只用 CPU 测试。

The GPU scripts are expensive to run, so a defect in their acceptance logic costs
a job to discover -- and three such defects survived several rounds.  Everything
that decides "accepted or not" lives here as a pure function instead, with CPU
tests that encode the counterexamples.

GPU 脚本跑一次很贵，判据写错要花一个作业才发现——而这样的缺陷连续存在了好几轮。凡是决定
"验收与否"的逻辑都放到这里的纯函数中，并用 CPU 测试把反例固化成用例。
"""

import math

import numpy as np


def block_statistics(samples, blocks):
    """Mean, spread and drift of a sampled series, by block.

    The block means are computed from *every* sample in the block, not from the
    sample at the block end.  End-point sampling is not a cheaper version of the
    same statistic: a series that is zero everywhere except the block ends looks
    identical at the ends while its mean is completely different.

    按块给出均值、散布与漂移。块均值由块内**全部**样本求得，不是取块末那一个。端点抽样不是
    同一统计量的廉价版本：一个"处处为零、只在块末非零"的序列在端点上完全看不出区别。

    Args:
        samples: One-dimensional sequence of samples. / 一维样本序列。
        blocks: Number of contiguous blocks. / 连续块的个数。

    Returns:
        A dict with ``means`` (per block), ``counts`` (samples per block),
        ``spread`` (standard deviation of the block means), ``relative_spread``,
        ``drift`` (second half minus first half mean) and ``drift_sigmas``
        (drift in units of its own standard error, or ``None`` when the spread
        is zero).

    Raises:
        ValueError: If there are fewer than two blocks, more blocks than
            samples, or any non-finite sample.
    """
    array = np.asarray(samples, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("samples must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(array)):
        raise ValueError("samples contain a non-finite value")
    if blocks < 2:
        raise ValueError("need at least two blocks to measure a spread")
    if blocks > array.size:
        raise ValueError("more blocks than samples would leave empty blocks")

    strips = np.array_split(array, blocks)
    if any(strip.size == 0 for strip in strips):
        raise ValueError("a block came out empty")
    means = np.array([strip.mean() for strip in strips])
    counts = [int(strip.size) for strip in strips]

    spread = float(means.std(ddof=1))
    # Directionality, not "fraction of steps that go up": the upward-only form
    # scored every downward trend at zero and let it pass as a plateau.  This is
    # the net displacement over the total variation, so a ramp scores 1 in either
    # direction, a step change scores 1, and noise scores near 0.
    # 用方向性而不是"上升步比例"：只看上升会把所有下降趋势记成 0 并当作平台通过。
    # 这里取净位移与总变差之比：升降斜坡都得 1，阶跃也得 1，噪声接近 0。
    increments = np.diff(means)
    variation = float(np.sum(np.abs(increments)))
    directionality = (
        abs(float(means[-1] - means[0])) / variation if variation > 0.0 else 0.0
    )
    overall = float(array.mean())
    half = max(1, len(means) // 2)
    drift = float(means[half:].mean() - means[:half].mean())
    if spread > 0.0:
        standard_error = spread * math.sqrt(2.0 / half)
        drift_sigmas = drift / standard_error
    else:
        drift_sigmas = None

    return {
        "means": [float(value) for value in means],
        "counts": counts,
        "mean": overall,
        "spread": spread,
        "relative_spread": spread / max(abs(overall), 1e-30),
        "drift": drift,
        "drift_sigmas": drift_sigmas,
        "directionality": directionality,
    }


def plateau_verdict(stats, spread_fraction=1.2, monotone_threshold=0.75):
    """Decide whether a series has settled, from ``block_statistics`` output.

    The drift is compared with the block-to-block spread, **not** with its own
    standard error.  A standard error built from the block means grows with the
    trend it is supposed to detect -- a linear ramp inflates the spread, which
    inflates the error bar, which hides the ramp.  The scale-free comparison does
    not have that failure mode.

    漂移与块间散布比较，**不是**与它自己的标准误比较。用块均值算出的标准误会随它本该检测的
    趋势一起变大——线性斜坡抬高散布、抬高误差棒、把斜坡掩盖掉。无量纲比较没有这个退化。

    Three outcomes, because silence is not acceptance.

    三种结果，因为"没有判据"不等于"通过"。

    Args:
        stats: Output of :func:`block_statistics`.
        spread_fraction: Drift size, as a multiple of the block spread, above
            which a trend is possible.
        monotone_threshold: How one-directional the series must be, as the net
            displacement over the total variation, for the drift to count as a
            trend.  Symmetric in the sign of the drift by construction.  The
            default sits between the two regimes it has to separate: pure noise
            gives a ratio near 0.6, a monotone ramp near 1.7.

    Returns:
        ``(verdict, detail)`` with verdict ``"plateau"``, ``"drift"`` or
        ``"insufficient"``.
    """
    spread = float(stats.get("spread", 0.0))
    drift = float(stats.get("drift", 0.0))
    if spread <= 0.0:
        if drift != 0.0:
            # Zero spread but a non-zero drift is a definite trend, not silence.
            # 散布为零而漂移非零是确定的趋势，不是"无法判断"。
            return "drift", f"drift {drift:.4e} with zero spread"
        return "insufficient", "no measurable spread and no drift"
    ratio = abs(drift) / spread
    # Size alone is not enough.  A settled estimator with a small spread crosses
    # any fixed ratio now and then: a real run with 0.24% block spread produced
    # ratio 1.20 and was failed on a 1.9-sigma difference.  A genuine trend also
    # moves the same way block after block, so monotonicity separates the two.
    # 只看幅度不够。一个已经很稳的估计量（真实运行里块间散布 0.24%）会不时越过任何固定比值，
    # 那次比值 1.20 而显著性只有 1.9σ 就被判失败。真正的趋势还会一个块接一个块同向移动，
    # 单调性可以把两者分开。
    directionality = float(stats.get("directionality", 1.0))
    if ratio > spread_fraction and directionality >= monotone_threshold:
        return "drift", (
            f"drift {drift:.4e} is {ratio:.1f} block spreads and the series is "
            f"{directionality:.0%} one-directional"
        )
    return "plateau", (
        f"drift {drift:.4e} is {ratio:.1f} block spreads with "
        f"{directionality:.0%} directionality"
    )


def fit_order(dts, values):
    """Fit ``log(value) = p*log(dt) + c`` and judge second-order convergence.

    All usable points participate.  Judging from the first pair alone lets the
    finest timestep get worse by orders of magnitude and still pass.

    所有可用点都参与拟合。只看头一对会让最细的时间步恶化几个数量级却照样通过。

    Args:
        dts: Timestep sizes in picoseconds. / 时间步长（ps）。
        values: Corresponding errors. / 对应的误差。

    Returns:
        ``(order, usable, verdict)``; ``verdict`` is ``"second-order"``,
        ``"not-second-order"`` or ``"insufficient"``.

    Raises:
        ValueError: If the inputs differ in length, are non-positive, not
            distinct, or contain a non-finite value.
    """
    dts = np.asarray(dts, dtype=float)
    values = np.asarray(values, dtype=float)
    if dts.shape != values.shape:
        raise ValueError("dts and values must have the same shape")
    if dts.size < 2:
        raise ValueError("need at least two timesteps")
    if not np.all(np.isfinite(dts)) or not np.all(np.isfinite(values)):
        raise ValueError("dt scan contains a non-finite value")
    if np.any(dts <= 0.0):
        raise ValueError("timesteps must be positive")
    if np.unique(dts).size != dts.size:
        raise ValueError("timesteps must be distinct")

    # Sort coarse -> fine: a global slope depends only on the two end points when
    # the scan is geometrically spaced, so the middle can be arbitrarily wrong.
    # The local orders between consecutive points are what expose a rebound.
    # 按粗→细排序：几何间隔的扫描里，全局斜率只由首末两点决定，中间点可以任意离谱。相邻点之间的
    # 局部阶数才能暴露反弹。
    order_index = np.argsort(-dts)
    ordered_dts = dts[order_index]
    ordered_values = values[order_index]
    usable = ordered_values > 0.0
    dts_used = ordered_dts[usable]
    values_used = ordered_values[usable]
    count = int(usable.sum())
    if count < 2:
        return None, count, "insufficient"

    slope, _ = np.polyfit(np.log(dts_used), np.log(values_used), 1)
    order = float(slope)
    local = np.log(values_used[1:] / values_used[:-1]) / np.log(
        dts_used[1:] / dts_used[:-1]
    )
    # A negative local order means the error *grows* as the step shrinks: that is
    # a rebound, and the global slope must not be allowed to hide it.
    # 局部阶数为负表示步长变小时误差反而变大——这是反弹，不能被全局斜率掩盖。
    if np.any(local < 0.0):
        return order, count, "not-second-order"
    if order < 1.5:
        return order, count, "not-second-order"
    return order, count, "second-order"


def constant_check(values, expected, rtol=1e-6):
    """Check that a series matches an analytically constant expectation.

    Some estimators are constants by construction in a degenerate limit.  At
    ``P = 1`` the centroid-virial correction vanishes identically, so ``K_cv`` is
    exactly ``1.5*N*k_B*T`` and carries no information about equilibration.
    Demanding a plateau from it would fail a perfectly legal run; the meaningful
    check there is that the value *is* the analytic constant.

    某些估计量在退化极限下按构造就是常数。``P = 1`` 时质心-维里修正恒为零，``K_cv`` 精确等于
    ``1.5*N*k_B*T``，不携带平衡信息。对它要求平台会让完全合法的运行失败；那里有意义的检查是
    该值**就是**解析常数。

    Args:
        values: Sampled series. / 采样序列。
        expected: Analytic expectation. / 解析期望值。
        rtol: Relative tolerance. / 相对容差。

    Returns:
        ``(verdict, detail)`` with verdict ``"constant-matches"``,
        ``"constant-mismatch"`` or ``"not-constant"``.  ``"not-constant"`` is not
        a failure; it means this check does not apply and the plateau test should
        be used instead.

    Raises:
        ValueError: If the series is empty, contains a non-finite value, or the
            expected value is not finite.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("values must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(array)):
        raise ValueError("values contain a non-finite value")
    if not math.isfinite(float(expected)):
        raise ValueError("expected must be finite")

    mean = float(array.mean())
    spread = float(array.std(ddof=1)) if array.size > 1 else 0.0
    scale = max(abs(float(expected)), 1e-30)
    is_constant = spread <= rtol * scale
    if not is_constant:
        return "not-constant", f"spread {spread:.3e} is above {rtol:.1e} of {scale:.3e}"
    if abs(mean - float(expected)) <= rtol * scale:
        return "constant-matches", f"mean {mean:.9e} matches {float(expected):.9e}"
    return "constant-mismatch", (
        f"mean {mean:.9e} differs from the analytic {float(expected):.9e}"
    )


def dt_scan_problem(verdict, order, points, label="dt"):
    """Map a ``fit_order`` verdict to a failure message, or ``None``."""
    if verdict == "not-second-order":
        shown = "n/a" if order is None else f"{order:.2f}"
        return (
            f"the {label} scan does not converge at second order: fitted p = "
            f"{shown} over {points} points"
        )
    if verdict == "insufficient":
        return (
            f"the {label} scan has only {points} usable points; convergence "
            "cannot be claimed"
        )
    return None


def plateau_problem(verdict, detail, label="K_cv"):
    """Map a ``plateau_verdict`` verdict to a failure message, or ``None``."""
    if verdict == "plateau":
        return None
    return f"{label} has not settled: {verdict} ({detail})"


def constant_problem(verdict, detail):
    """Map a ``constant_check`` verdict to a failure message, or ``None``.

    Only a matching constant is acceptable where the value is supposed to be an
    analytic constant.  ``constant-mismatch`` is a wrong value and
    ``not-constant`` is a violated identity -- both are failures, and letting the
    second one through was exactly the gap the review found.

    该值是解析常数时只接受"匹配"。``constant-mismatch`` 是值错，``not-constant`` 是恒等式
    被破坏——两者都是失败，放过后者正是审阅指出的缺口。
    """
    if verdict == "constant-matches":
        return None
    return f"expected an analytic constant: {verdict} ({detail})"
