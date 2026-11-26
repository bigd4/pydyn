"""Run the coordination-CV tests with real Torch, outside the shared mock.

``tests/conftest.py`` replaces ``sys.modules["torch"]`` with a mock so the main suite
runs without Torch.  Anything that genuinely needs Torch -- as the CV and its autograd
gradients do -- must therefore run in its own pytest process with ``--confcutdir`` set to
its own directory, which is the same pattern as the sampling checks.

``tests/conftest.py`` 会把 ``sys.modules["torch"]`` 换成 mock，好让主套件在没有 Torch 的
环境下也能跑。真正需要 Torch 的东西（CV 及其 autograd 梯度）因此必须在自己的 pytest 进程里、
用 ``--confcutdir`` 指向自己目录来跑，与采样检查同一范式。
"""

import subprocess
import sys
from pathlib import Path

SUITE = Path(__file__).resolve().parent / "gpu_checks" / "colvars"


def test_the_coordination_cv_suite_passes_with_real_torch():
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(SUITE), "--confcutdir=" + str(SUITE),
         "-q", "-p", "no:cacheprovider"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "the real-Torch coordination CV suite failed:\n"
        + result.stdout[-4000:]
        + result.stderr[-2000:]
    )
