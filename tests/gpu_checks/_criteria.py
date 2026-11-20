"""The acceptance criteria, shared by the online runner and the offline rejudge.
验收判据，由在线执行脚本与离线复判共用。

Two copies of a budget is two places for a budget to drift, and this project has
already had a scope error (judging a constant volume in NVT) that a shared,
testable function would have made obvious.  Everything that decides a verdict lives
here; the runner supplies samples, the rejudge supplies stored ones.

两份预算就是两个会漂移的地方，而本项目已经犯过一次作用域错误（在 NVT 里判常数体积），
一个共享且可测的函数会让它一眼可见。所有决定判定的逻辑都在这里；执行脚本提供样本，复判脚本
提供已存样本。
"""

import math

import numpy as np

try:
    from _metrics import block_statistics, plateau_verdict
except ImportError:  # imported as a package rather than run beside the scripts
    from tests.gpu_checks._metrics import block_statistics, plateau_verdict

#: Pre-registered relative standard error budgets per observable.
#: 各观测量预注册的相对标准误预算。
BUDGET = {
    "K_cv": 0.02,
    "potential_energy": 0.01,
    "volume": 0.02,
}

#: Allowed relative gap between the mean internal pressure and the target.
#: 平均内部压强与目标的允许相对偏差。
PRESSURE_TOLERANCE = 0.05

#: Fraction of the declared sampling duration below which a series is treated as
#: a prefix rather than a complete protocol run.
#: 低于声明采样时长这一比例时，序列按"前缀"而非完整协议运行处理。
COMPLETE_FRACTION = 0.95


#: A time series whose largest step exceeds this multiple of its median step is
#: treated as corrupt rather than as a valid sampling record.
#: 最大步长超过中位步长这一倍数的时序按损坏处理，而不是当作有效采样记录。
CADENCE_TOLERANCE = 1.5


def judge(series, ensemble, pressure_gpa, block_ps, declared_sample_ps=None,
          complete=None, declared_ensemble=None):
    """Apply the protocol criteria to a series.

    Args:
        series: Arrays including ``time_ps`` and the recorded quantities.
            / 含 ``time_ps`` 与各记录量的数组。
        ensemble: ``"nvt"`` or ``"npt"``. / 系综。
        pressure_gpa: External pressure for NPT. / NPT 外部压强。
        block_ps: Block length in picoseconds. / 块长（ps）。
        declared_sample_ps: Sampling duration the protocol declares.
            / 协议声明的采样时长。
        complete: Whether the recording run finished. / 记录运行是否完成。

    Returns:
        ``(verdicts, overall, scope)``.  ``overall`` is one of ``pass``,
        ``insufficient``, ``partial`` or ``not_applicable``; ``scope`` says whether
        the verdict is a protocol acceptance or only a prefix diagnostic.

    Raises:
        ValueError: If the series carries no samples or a non-finite value.
    """
    times = np.asarray(series["time_ps"], dtype=float)
    if times.size < 2:
        raise ValueError("a series needs at least two samples to be judged")
    if not np.all(np.isfinite(times)):
        raise ValueError("the series contains a non-finite time")

    # Integrity before statistics: every recorded field must be the same length as
    # the clock, the clock must increase, and it must advance at a regular cadence.
    # Deriving the duration from the first and last sample alone let a series with a
    # 40 ps jump appended to 1 ps of data pass as a 40 ps run.
    # 统计之前先查完整性：每个记录列必须与时钟等长、时钟必须递增、且步长规则。只按首尾样本
    # 推算时长，会让"1 ps 数据末尾追加一个 40 ps 跳点"的序列当成 40 ps 运行通过。
    for name, values in series.items():
        if name == "time_ps":
            continue
        array = np.asarray(values)
        if array.shape[0] != times.shape[0]:
            raise ValueError(
                f"{name!r} has {array.shape[0]} samples but the clock has "
                f"{times.shape[0]}; the columns are misaligned"
            )
    steps = np.diff(times)
    if not np.all(steps > 0.0):
        raise ValueError("the clock must increase strictly")
    spacing = float(np.median(steps))
    if float(steps.max()) > CADENCE_TOLERANCE * spacing:
        raise ValueError(
            f"the clock has an irregular cadence: largest step "
            f"{float(steps.max()):.3e} against a median of {spacing:.3e}"
        )
    duration = float(times[-1] - times[0]) + spacing
    blocks = max(2, int(round(duration / block_ps)))

    # Unknown completion fails closed: absent evidence is not evidence of a
    # completed run.
    # 完成状态未知时按未完成处理：缺证据不等于有完成的证据。
    is_prefix = complete is not True
    if declared_sample_ps is not None:
        if duration < COMPLETE_FRACTION * declared_sample_ps:
            is_prefix = True
    scope = "prefix-diagnostic" if is_prefix else "protocol-acceptance"
    # Re-judging with a different ensemble is a legitimate exploration, but it is
    # not the pre-registered acceptance: it silently drops the checks the original
    # ensemble carried.
    # 换系综复判是合理的探索，但不是预注册验收：它会静默丢掉原系综本应做的检查。
    if declared_ensemble is not None and declared_ensemble != ensemble:
        scope = "exploratory-rejudge"

    judged = ["K_cv", "potential_energy"]
    if ensemble == "npt":
        # p_cv is not budgeted here but the mechanical-equilibrium check reads its
        # block statistics, so it has to be reblocked as well.
        # p_cv 不在此做预算判定，但机械平衡检查要读它的块统计，因此也必须重分块。
        judged += ["volume", "p_cv"]

    verdicts = {}
    for name in judged:
        if name not in series:
            raise ValueError(f"the series has no {name!r}")
        values = np.asarray(series[name], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"the series has a non-finite {name!r}")
        stats = block_statistics(values, blocks)
        stats = dict(stats)
        # block_statistics reports the spread of the block means, not their
        # standard error; the two differ by sqrt(n) and conflating them is a
        # mistake this project has made four times.
        # block_statistics 给的是块均值的散布而非标准误；两者差 sqrt(n)，而混淆它们是本项目
        # 已经犯过四次的错。
        stats["stderr"] = stats["spread"] / math.sqrt(len(stats["means"]))
        if name == "p_cv":
            continue
        relative_se = stats["stderr"] / max(abs(stats["mean"]), 1e-30)
        plateau, detail = plateau_verdict(stats)
        status = "pass"
        if plateau != "plateau" or relative_se > BUDGET[name]:
            status = "insufficient"
        verdicts[name] = {
            "mean": stats["mean"],
            "stderr": stats["stderr"],
            "relative_stderr": relative_se,
            "budget": BUDGET[name],
            "plateau": plateau,
            "plateau_detail": detail,
            "status": status,
        }

    if ensemble == "npt":
        pressure = float(np.asarray(series["p_cv"], dtype=float).mean())
        gap = abs(pressure - pressure_gpa)
        verdicts["pressure"] = {
            "mean": pressure,
            "target": pressure_gpa,
            "relative_gap": gap / max(abs(pressure_gpa), 1e-30),
            "status": "pass"
            if gap <= PRESSURE_TOLERANCE * abs(pressure_gpa)
            else "insufficient",
        }
        volumes = np.asarray(series["volume"], dtype=float)
        verdicts["volume_fluctuation"] = {
            "variance": float(volumes.var(ddof=1)),
            "relative_sd": float(volumes.std(ddof=1) / volumes.mean()),
            "status": "reported_only",
        }

    statuses = [item.get("status") for item in verdicts.values()]
    if is_prefix:
        overall = "partial"
    elif any(status == "insufficient" for status in statuses):
        overall = "insufficient"
    elif any(status == "pass" for status in statuses):
        overall = "pass"
    else:
        overall = "not_applicable"
    return verdicts, overall, scope
