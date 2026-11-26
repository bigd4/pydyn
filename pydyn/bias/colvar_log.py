"""Per-frame CV and bias energy, in the shape PLUMED's COLVAR already has.

An umbrella window is only analysable if every sampled frame carries its collective
variable and the bias energy it felt.  This observer writes exactly those two columns, in
PLUMED's format and units, so an existing reweighting script can read the output unchanged.

一个 umbrella 窗口只有在每一帧都带着它的集合变量和它感受到的偏置能时才可分析。本 observer
正是写出这两列，沿用 PLUMED 的格式与单位，使现有重加权脚本无需改动即可读取。

Why an observer and not engine code: the sampling commit boundary already exists, and a
记录器 has no business changing physics.  The values are read from the bias evaluator's own
last evaluation, tied to that step's geometry -- never recomputed for logging, because a
second evaluation could disagree with the one the integration actually used.

为什么用 observer 而不是改引擎：采样提交边界已经存在，记录器不该改变物理。数值取自偏置
求值器自己的最近一次求值，并绑定该步几何——绝不为记录再算一次，因为二次求值可能与积分实际
用到的那次不一致。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

#: eV -> kJ/mol, the unit PLUMED uses for bias energies.
EV_TO_KJMOL = 96.48533212331002


class ColvarLogger:
    """Write ``time<tab>cnb<tab>umb.bias`` after every ``interval`` completed steps.

    每 ``interval`` 个完成步写出 ``time / CV / 偏置能``。

    Args:
        path: Output file. / 输出文件。
        evaluator: The centroid-bias evaluator to read from.
            / 读取数值的质心偏置求值器。
        interval: Record every N completed steps. / 每 N 个完成步记录一次。
        cv_name: Column name for the CV. / CV 的列名。
        bias_name: Column name for the bias energy. / 偏置能的列名。
        fields: Optional header override. / 可选的表头覆盖。
    """

    def __init__(
        self,
        path: Any,
        evaluator: Any,
        interval: int = 10,
        cv_name: str = "cnb",
        bias_name: str = "umb.bias",
        *,
        append: bool = False,
    ) -> None:
        if interval < 1:
            raise ValueError("interval must be at least 1")
        self.path = Path(path)
        self.evaluator = evaluator
        self.interval = int(interval)
        self.cv_name = cv_name
        self.bias_name = bias_name
        self._started = False
        self._append = append

    def _open(self) -> None:
        header = f"#! FIELDS time {self.cv_name} {self.bias_name}\n"
        if self._append and self.path.exists():
            return
        with self.path.open("w") as handle:
            handle.write(header)

    def __call__(self, simulation: Any) -> None:
        """Observer entry point. / observer 入口。"""
        if simulation.step_count % self.interval:
            return
        if not self._started:
            self._open()
            self._started = True

        values = self.evaluator.last_evaluation(simulation.state)
        cv = values["cv"]
        if cv is None:
            raise ValueError(
                "the bias did not report a CV value; this logger needs one to be useful"
            )
        time_ps = float(simulation.time)
        energy_kjmol = float(values["energy"]) * EV_TO_KJMOL
        with self.path.open("a") as handle:
            handle.write(f"{time_ps:.6f}\t{float(cv):.6f}\t{energy_kjmol:.6f}\n")


def attach_colvar(simulation: Any, logger: ColvarLogger) -> Any:
    """Register ``logger`` on the driver through the public observer API.

    通过公开 observer API 把 logger 挂到 driver 上。

    Args:
        simulation: The driver. / driver。
        logger: Configured logger. / 配置好的 logger。

    Returns:
        The registration returned by :meth:`Simulation.attach`.
    """
    return simulation.attach(logger, interval=1)
