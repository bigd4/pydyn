"""Import-surface regression tests.

These tests run imports in subprocesses so they are not affected by pytest
fixtures that patch ``sys.modules`` in the parent process.
"""

import subprocess
import sys
import textwrap


def run_import_check(script: str) -> None:
    """Run a Python import check in a clean subprocess."""
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_importing_forces_package_does_not_load_hotpp_backend():
    run_import_check(
        """
        import sys
        import pydyn.forces

        assert "torch" not in sys.modules
        assert "pydyn.forces.hotpp_force" not in sys.modules
        """
    )


def test_importing_force_routing_core_does_not_load_hotpp_backend():
    run_import_check(
        """
        import sys
        from pydyn.forces import ForceEvaluator, ForceRegistry

        assert ForceEvaluator is not None
        assert ForceRegistry is not None
        assert "cupy" not in sys.modules
        assert "torch" not in sys.modules
        assert "pydyn.forces.hotpp_force" not in sys.modules
        """
    )


def test_importing_neighbors_package_does_not_load_cuda_backend():
    run_import_check(
        """
        import sys
        import pydyn.neighbors

        assert "pydyn.neighbors.cuda_neighbor" not in sys.modules
        assert "pydyn.neighbors.libneighbor" not in sys.modules
        """
    )


def test_importing_ensembles_package_does_not_load_cupy_backends():
    run_import_check(
        """
        import sys
        import pydyn.ensembles
        from pydyn.ensembles import Ensemble

        assert Ensemble is not None
        assert "cupy" not in sys.modules
        assert "pydyn.ensembles.nvt" not in sys.modules
        assert "pydyn.ensembles.nhc" not in sys.modules
        """
    )


def test_importing_plugins_package_does_not_load_heavy_backends():
    run_import_check(
        """
        import sys
        import pydyn.plugins

        assert "cupy" not in sys.modules
        assert "torch" not in sys.modules
        assert "pydyn.neighbors.libneighbor" not in sys.modules
        """
    )


def test_importing_context_and_schedules_does_not_load_cupy():
    run_import_check(
        """
        import sys
        import pydyn.context
        import pydyn.schedules

        assert "cupy" not in sys.modules
        """
    )


def test_importing_pydyn_does_not_load_heavy_or_core_submodules():
    run_import_check(
        """
        import sys
        import pydyn

        assert "cupy" not in sys.modules
        assert "torch" not in sys.modules
        assert "pydyn.state" not in sys.modules
        assert "pydyn.simulation" not in sys.modules
        assert "pydyn.ensembles.base" not in sys.modules
        assert "pydyn.forces.hotpp_force" not in sys.modules
        """
    )


def test_top_level_lazy_exports_remain_accessible():
    run_import_check(
        """
        import sys
        import pydyn

        assert pydyn.FORCES == "forces"
        assert pydyn.ForceEvaluator is not None
        assert pydyn.ForceRegistry is not None
        assert "cupy" not in sys.modules
        assert "pydyn.forces.hotpp_force" not in sys.modules
        """
    )


def test_top_level_npt_configuration_exports_remain_accessible():
    run_import_check(
        """
        import pydyn

        assert pydyn.TargetStress is not None
        assert pydyn.LinearRamp is not None
        assert pydyn.BarostatConfig is not None
        """
    )


def test_spin_nvt_export_is_available_from_public_namespaces():
    run_import_check(
        """
        import pydyn
        import pydyn.ensembles

        assert pydyn.SpinNVTNoseHoover is not None
        assert pydyn.ensembles.SpinNVTNoseHoover is pydyn.SpinNVTNoseHoover
        """
    )


def test_top_level_observer_exports_remain_accessible():
    run_import_check(
        """
        import pydyn

        assert pydyn.TableLogger is not None
        assert pydyn.ConsoleLogger is not None
        assert pydyn.HistoryRecorder is not None
        assert pydyn.StateValidator is not None
        assert pydyn.TrajectoryWriter is not None
        assert pydyn.CheckpointWriter is not None
        """
    )
