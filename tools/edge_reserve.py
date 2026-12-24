"""Compare edge reserves offline, in (total edges, maximum per center) order."""

from collections.abc import Iterable
from numbers import Integral

Pair = tuple[int, int]


def _pair(values, name, *, measured=True) -> Pair:
    if not isinstance(values, (tuple, list)) or len(values) != 2 or any(
        isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in values
    ):
        raise ValueError(f"{name} must contain two nonnegative integers")
    total, row = map(int, values)
    if measured and (row > total or (total and not row)):
        raise ValueError(f"{name} has inconsistent edge and row counts")
    return total, row


def _margin(n: int) -> int:
    return (6 * n + 4) // 5  # ceil(1.2 * n) without floating-point rounding


def estimate_reserves(
    initial: Pair,
    candidate: Pair,
    *,
    shell: Pair | None = None,
    history: Iterable[Pair] = (),
) -> dict[str, Pair]:
    """Use initial view and master counts, optional wider cutoff and prior runs.

    Include the original view in the wider count at the same geometry.
    Keep validation frames out of history. A candidate bound applies only
    to its retained topology.
    """
    total, row = _pair(initial, "initial")
    estimates = {
        "initial": (total, row),
        "margin": (_margin(total), _margin(row)),
        "candidate": _pair(candidate, "candidate"),
    }
    if shell is not None:
        estimates["shell"] = _pair(shell, "shell")
    for name, (edges, longest) in estimates.items():
        if edges < total or longest < row:
            raise ValueError(f"{name} must cover the initial view")

    for sample in history:
        edges, longest = _pair(sample, "history")
        total, row = max(total, edges), max(row, longest)
        estimates["history"] = (total, row)
    return estimates


def assess_reserve(reserve: Pair, frames: Iterable[Pair]) -> dict:
    """Score fixed limits and separately replay hypothetical growth in order.

    Count a miss or a growth event once per affected frame, even if both
    axes overflow. No simulated capacity affects measured demand or limits.
    """
    fixed = _pair(reserve, "reserve", measured=False)
    capacity = list(fixed)
    peak = [0, 0]
    max_excess = [0, 0]
    unused = [0, 0]
    miss_counts = [0, 0]
    growth_counts = [0, 0]
    count = misses = growth_events = 0

    for count, frame in enumerate(frames, start=1):
        missed = grew = False
        for axis, needed in enumerate(_pair(frame, f"frame {count}")):
            peak[axis] = max(peak[axis], needed)
            if needed > fixed[axis]:
                missed = True
                miss_counts[axis] += 1
            else:
                spare = fixed[axis] - needed
                max_excess[axis] = max(max_excess[axis], spare)
                unused[axis] += spare

            if needed > capacity[axis]:
                grew = True
                growth_counts[axis] += 1
                capacity[axis] = max(needed, _margin(capacity[axis]))
        misses += missed
        growth_events += grew

    if not count:
        raise ValueError("expected at least one validation frame")
    return {
        "frames": count,
        "peak": tuple(peak),
        "max_shortfall": tuple(max(0, p - limit) for p, limit in zip(peak, fixed)),
        "max_excess": tuple(max_excess),
        "miss_counts": tuple(miss_counts),
        "miss_fraction": misses / count,
        "mean_unused": tuple(n / count for n in unused),
        "growth_counts": tuple(growth_counts),
        "growth_events": growth_events,
        "final_capacity": tuple(capacity),
    }
