"""Offline uncertainty analysis of a stored scalar series.
对已存标量序列做离线不确定度分析。

The acceptance protocol reported block standard errors without ever checking whether
the blocks were independent, and the block-length scan showed no plateau -- so the
reported error bars were conditional on an assumption nobody had tested.  This
estimates the integrated autocorrelation time and the effective sample size from the
series itself, and reports a moving-block bootstrap interval alongside.

验收协议报的是块标准误，却从未检查块是否独立；块长扫描也没看到平台——因此那些误差棒是
建立在一个没人检验过的假设上的。这里直接从序列估计积分自相关时间与有效样本数，并给出移动块
自举区间作为对照。
"""

import math

import numpy as np


def integrated_autocorrelation_time(values, max_lag=None):
    """Integrated autocorrelation time by the initial-positive-sequence rule.

    Sums the autocorrelation until it first goes negative, which is the standard
    truncation when the tail is dominated by noise.

    按"初始正序列"规则求和：累加自相关直到首次转负。

    Args:
        values: 1-D samples. / 一维样本。
        max_lag: Optional cap. / 可选的最大滞后。

    Returns:
        ``(tau_int, n_used)`` in units of samples.
    """
    x = np.asarray(values, dtype=float)
    n = x.size
    if n < 4:
        return 0.0, n
    centered = x - x.mean()
    variance = float(np.dot(centered, centered) / n)
    # A fixed quantity (an NVT box, for instance) has no fluctuation to integrate;
    # without this guard the autocorrelation stays at 1 and tau runs to the cap.
    # 固定量（例如 NVT 的盒子）没有涨落可积分；不加这道保护，自相关会一直为 1，τ 撞上限。
    if variance <= (1e-12 * max(abs(float(x.mean())), 1.0)) ** 2:
        return 0.0, n
    limit = n // 4 if max_lag is None else min(max_lag, n // 4)
    tau = 0.5
    for lag in range(1, limit):
        correlation = float(np.dot(centered[:-lag], centered[lag:]) / (n - lag))
        correlation /= variance
        if correlation <= 0.0:
            break
        tau += correlation
    return tau, n


def effective_sample_size(values):
    """``N / (2 * tau_int)``: how many independent samples the series is worth."""
    tau, n = integrated_autocorrelation_time(values)
    return n / (2.0 * tau) if tau > 0 else float(n)


def moving_block_bootstrap(values, block, samples=2000, seed=0):
    """Percentile interval for the mean from a moving-block bootstrap.

    Args:
        values: 1-D samples. / 一维样本。
        block: Block length in samples. / 块长（样本数）。
        samples: Bootstrap resamples. / 自举次数。
        seed: RNG seed. / 随机种子。

    Returns:
        ``(low, high)`` at the 5th and 95th percentiles.
    """
    x = np.asarray(values, dtype=float)
    n = x.size
    block = max(1, min(int(block), n))
    count = int(math.ceil(n / block))
    starts = np.arange(0, n - block + 1)
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for index in range(samples):
        chosen = rng.choice(starts, size=count, replace=True)
        drawn = np.concatenate([x[start:start + block] for start in chosen])[:n]
        means[index] = drawn.mean()
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def summarise(values, block):
    """Naive standard error, autocorrelation-corrected error and a bootstrap interval.

    Args:
        values: 1-D samples. / 一维样本。
        block: Block length used by the protocol. / 协议采用的块长。

    Returns:
        A dict of the three estimates plus the effective sample size.
    """
    x = np.asarray(values, dtype=float)
    n = x.size
    tau, _ = integrated_autocorrelation_time(x)
    naive = float(x.std(ddof=1) / math.sqrt(n))
    corrected = naive * math.sqrt(2.0 * tau) if tau > 0 else naive
    low, high = moving_block_bootstrap(x, block)
    return {
        "mean": float(x.mean()),
        "samples": n,
        "tau_int": tau,
        "effective_samples": n / (2.0 * tau) if tau > 0 else float(n),
        "naive_stderr": naive,
        "corrected_stderr": corrected,
        "bootstrap_low": low,
        "bootstrap_high": high,
        "bootstrap_halfwidth": 0.5 * (high - low),
    }


def stationarity(values, times):
    """Half-split difference and linear drift, both with autocorrelation-aware errors.

    Two cheap checks that the sampled window is stationary: does the second half
    differ from the first beyond its uncertainty, and is there a residual linear
    trend.  Errors use the same integrated autocorrelation time as :func:`summarise`,
    because using the naive standard error here is what made an earlier version of
    this diagnostic report 58 sigma for a 1% volume difference.

    采样窗口是否稳态的两条廉价检验：后半与前半的差是否超出其不确定度，以及是否残留线性漂移。
    误差使用与 :func:`summarise` 相同的积分自相关时间——早先版本用朴素标准误，把一个 1% 的
    体积差报成了 58σ。

    Args:
        values: Samples. / 样本。
        times: Matching times. / 对应时间。

    Returns:
        A dict with ``half_difference``, its sigma, ``slope`` and its sigma.
    """
    x = np.asarray(values, dtype=float)
    t = np.asarray(times, dtype=float) - float(np.min(times))
    n = x.size
    tau, _ = integrated_autocorrelation_time(x)
    stderr = x.std(ddof=1) * math.sqrt(2.0 * tau) / math.sqrt(n)
    half = n // 2
    difference = float(x[half:].mean() - x[:half].mean())
    difference_sigma = 2.0 * stderr
    design = np.vstack([t, np.ones_like(t)]).T
    slope = float(np.linalg.lstsq(design, x, rcond=None)[0][0])
    residual = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    variance = float((residual ** 2).sum() / max(n - 2, 1))
    slope_sigma = math.sqrt(variance / float(((t - t.mean()) ** 2).sum()))
    slope_sigma *= math.sqrt(2.0 * tau)
    return {
        "half_difference": difference,
        "half_difference_sigma": difference_sigma,
        "half_difference_z": abs(difference) / difference_sigma if difference_sigma else float("inf"),
        "slope": slope,
        "slope_sigma": slope_sigma,
        "slope_z": abs(slope) / slope_sigma if slope_sigma else float("inf"),
    }
