"""Smoke tests for example command-line interfaces."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "script",
    [
        "examples/minimize/atomic-fire/run.py",
        "examples/minimize/spin-fire-vse2/run.py",
        "examples/minimize/spin-fire-vse2/convert.py",
        "examples/dynamics/nvt-nhc-hotpp-carbon/run.py",
        "examples/dynamics/npt-emt-3d-hydro/run.py",
        "examples/dynamics/npt-hotpp-2d-nonhydro-graphite/run.py",
        "examples/spin/llg-vse2/run.py",
        "examples/spin/heisenberg-smoke/run.py",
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


def test_examples_use_run_py_as_primary_entrypoint():
    """Formal examples should use run.py instead of go.py."""
    assert not list((ROOT / "examples").glob("**/go.py"))


def test_hotpp_graphite_npt_uses_barostat_damping_around_1000_timesteps():
    """The graphite NPT example should use a conservative Pdamp default."""
    script = ROOT / "examples/dynamics/npt-hotpp-2d-nonhydro-graphite/run.py"
    spec = importlib.util.spec_from_file_location("hotpp_graphite_npt_go", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.DEFAULT_P_TAU == pytest.approx(1000.0 * module.DT)
