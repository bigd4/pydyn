"""Compare a resumed path against a continuous reference.
把续跑路径与连续参考做对比。

The comparison lives here, as a pure function over arrays, so it can be tested on the
CPU with synthetic data.  An earlier version of this check only printed a position
gap: a resumed run that diverged, or produced NaN, still exited successfully because
nothing asserted.

比较逻辑放在这里，作为对数组的纯函数，因此可以用合成数据在 CPU 上测试。此前的版本只打印
位置差：续跑若严重发散或产生 NaN，仍会正常退出，因为没有任何断言。
"""

import math

FINITE_TOLERANCE = 1e-30


def _module(*arrays):
    """Return the array module of the first argument that has one.
    返回第一个带数组模块的参数的模块。
    """
    for array in arrays:
        if array is None:
            continue
        module = getattr(array, "__module__", "")
        if module.startswith("cupy"):
            import cupy

            return cupy
        if module.startswith("numpy") or "numpy" in module:
            import numpy

            return numpy
    import numpy

    return numpy


def relative_gap(resumed, reference):
    """Largest absolute difference divided by the largest reference magnitude.

    Returns ``inf`` when either side holds a non-finite value, so a NaN cannot pass
    as a small gap.

    最大绝对差除以参考的最大幅值。任一侧含非有限值时返回 ``inf``，使 NaN 不能当作小差距通过。
    """
    xp = _module(resumed, reference)
    resumed = xp.asarray(resumed)
    reference = xp.asarray(reference)
    if resumed.shape != reference.shape:
        return math.inf
    if not bool(xp.isfinite(resumed).all()) or not bool(xp.isfinite(reference).all()):
        return math.inf
    scale = float(xp.max(xp.abs(reference)))
    if not math.isfinite(scale) or scale <= FINITE_TOLERANCE:
        scale = 1.0
    return float(xp.max(xp.abs(resumed - reference))) / scale


def compare_trajectories(resumed, reference, tolerances):
    """Compare named arrays and report every component that misses its tolerance.

    Args:
        resumed: Mapping of name to the resumed array or scalar.
            / 名称到续跑数组或标量的映射。
        reference: Mapping of the same names to the continuous reference.
            / 同样名称到连续参考的映射。
        tolerances: Mapping of name to the allowed relative gap.
            / 名称到允许相对差的映射。

    Returns:
        ``(gaps, failures)``: measured relative gaps and a list of human-readable
        failures.  An empty list means every component matched.

        ``(gaps, failures)``：实测相对差与失败说明列表。空列表表示全部匹配。
    """
    gaps, failures = {}, []
    for name, tolerance in tolerances.items():
        if name not in resumed or name not in reference:
            failures.append(f"{name}: missing from the comparison")
            continue
        gap = relative_gap(resumed[name], reference[name])
        gaps[name] = gap
        if not math.isfinite(gap):
            failures.append(
                f"{name}: non-finite or shape-mismatched comparison, so the resume "
                "cannot be accepted"
            )
        elif gap > tolerance:
            failures.append(
                f"{name}: relative gap {gap:.3e} exceeds the tolerance {tolerance:.3e}"
            )
    return gaps, failures
