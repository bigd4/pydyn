"""Run the coordination CV checks outside the shared Torch mocks."""

from pathlib import Path
import subprocess
import sys

import pytest


def test_real_torch_coordination_umbrella():
    pytest.importorskip("pygas")
    root = Path(__file__).resolve().parents[1]
    suite = root / "tests/gpu_checks/colvars"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(suite), f"--confcutdir={suite}", "-q"],
        cwd=root, capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
