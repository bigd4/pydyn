"""Smoke tests for example command-line interfaces."""

import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "script",
    [
        "examples/nvt-nhc/go.py",
        "examples/npt-emt/go.py",
        "examples/minimize/go.py",
        "examples/spin-heisenberg/go.py",
        "examples/VSe2/llg/go.py",
        "examples/VSe2/minimize/go.py",
        "examples/VSe2/minimize/convert.py",
    ],
)
def test_example_help(script):
    """Examples should expose argparse help without running simulations."""
    completed = subprocess.run(
        [sys.executable, str(ROOT / script), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "usage:" in completed.stdout
