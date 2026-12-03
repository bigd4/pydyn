"""Re-judge a recorded run from its stored scalar series (CPU only).
用已存的标量序列离线复判一次运行（仅 CPU）。

The acceptance criteria are code, and code has bugs.  When one surfaces after a
three-hour run, re-judging from the series costs seconds and leaves the numerical
evidence untouched; re-running the GPU would cost three hours and produce a
*different* trajectory, so the original evidence would be gone.

验收判据是代码，代码会有 bug。当它在一次三小时的运行之后暴露时，从序列复判只要几秒，且原始
数值证据不变；重跑 GPU 要三小时，而且会产出**另一条**轨迹，原先的证据就没了。

Usage::

    python tests/gpu_checks/pimd_rejudge.py --run <acceptance output directory> \
        [--ensemble nvt|npt] [--pressure-gpa 0.5]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from _criteria import judge
except ImportError:  # pragma: no cover
    from tests.gpu_checks._criteria import judge


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True,
                        help="acceptance output directory or its series/ directory")
    parser.add_argument("--ensemble", choices=("nvt", "npt"), default=None,
                        help="defaults to the recorded value")
    parser.add_argument("--pressure-gpa", type=float, default=None,
                        help="defaults to the recorded value")
    parser.add_argument("--block-ps", type=float, default=None,
                        help="defaults to the recorded value")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from pydyn.dynamics.pimd_record import ScalarRecorder

    run = Path(args.run)
    series_dir = run / "series" if (run / "series").is_dir() else run
    series, meta = ScalarRecorder.load(series_dir)
    identity = meta["identity"]
    ensemble = args.ensemble or identity["ensemble"]
    pressure = (
        args.pressure_gpa if args.pressure_gpa is not None
        else identity["pressure_gpa"]
    )
    block_ps = args.block_ps or identity["block_ps"]

    # Changing the pressure target changes what "pass" means, not just how the
    # same run is averaged: the original protocol is judged against the recorded
    # target, so an override is a different acceptance.
    # 改压力目标改变的是"通过"的含义，而不只是同一运行的聚合方式：原协议按记录的目标判定，
    # 因此 override 属于另一次验收。
    declared_pressure = identity.get("pressure_gpa")
    changed_pressure = (
        args.pressure_gpa is not None
        and declared_pressure is not None
        and float(args.pressure_gpa) != float(declared_pressure)
    )
    changed_blocks = (
        args.block_ps is not None
        and float(args.block_ps) != float(identity["block_ps"])
    )

    # Older recordings predate the ``complete`` field; for those the completion
    # marker on disk is the evidence.  Absent both, the criteria fail closed.
    # 较早的记录没有 ``complete`` 字段；对它们而言磁盘上的完成标记就是证据。两者都没有时，
    # 判据按未完成处理。
    recorded_complete = meta.get("complete")
    if recorded_complete is None:
        recorded_complete = (series_dir / "finished").is_file()

    # The rejudge shares the online criteria, and it distinguishes a completed
    # protocol run from a prefix: a flushed-but-interrupted series is judgeable,
    # but calling it a protocol pass would upgrade evidence it does not have.
    # 复判与在线判据共用，并区分"完整的协议运行"与"前缀"：flush 过但被中断的序列可以判，
    # 但把它称作协议通过，等于给它并不具备的证据。
    verdicts, overall, scope = judge(
        series, ensemble, pressure, block_ps,
        declared_sample_ps=identity.get("sample_ps"),
        complete=recorded_complete,
        declared_ensemble=identity.get("ensemble"),
    )
    if changed_pressure or changed_blocks:
        scope = "exploratory-rejudge"
    report = {
        "identity": identity,
        "ensemble": ensemble,
        "pressure_gpa": pressure,
        "block_ps": block_ps,
        "samples": meta["samples"],
        "run_fingerprint": meta.get("run_fingerprint"),
        "verdicts": verdicts,
        "overall": overall,
        "scope": scope,
        "overrides": {
            "pressure_gpa": args.pressure_gpa,
            "block_ps": args.block_ps,
            "declared_pressure_gpa": declared_pressure,
            "declared_block_ps": identity["block_ps"],
            "changed_pressure": changed_pressure,
            "changed_blocks": changed_blocks,
        },
        "recorded_complete": recorded_complete,
        "rejudged": True,
    }
    target = args.out or str(run / "rejudged.json")
    Path(target).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(verdicts, indent=2))
    print(f"overall = {overall}")
    return 0 if overall == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
