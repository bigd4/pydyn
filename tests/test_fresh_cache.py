"""Isolate real Torch tests from the legacy suite's global Torch stub."""
from pathlib import Path
import subprocess
import sys

import pytest


def test_real_gpu_fresh_cache():
    checks = Path(__file__).parent / 'gpu_checks'
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '--confcutdir', str(checks),
         str(checks / 'fresh_cache_check.py'), '-q'],
        capture_output=True, text=True,
    )
    if result.returncode in (0, 5) and 'skipped' in result.stdout and 'passed' not in result.stdout:
        pytest.skip('Real Torch CUDA checks unavailable: ' + result.stdout.strip())
    assert result.returncode == 0, result.stdout + result.stderr
