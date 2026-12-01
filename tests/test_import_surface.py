"""Import-surface regression tests.

These tests run imports in subprocesses so they are not affected by pytest
fixtures that patch ``sys.modules`` in the parent process.
"""

import subprocess
import sys
import textwrap


def run_import_check(script: str, *, no_site: bool = False) -> None:
    """Run an import check; no_site excludes installed editable finders."""
    completed = subprocess.run(
        [sys.executable, *(["-S"] if no_site else []), "-c", textwrap.dedent(script)],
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
        import pydyn.dynamics.ensembles
        from pydyn.dynamics.ensembles import Ensemble

        assert Ensemble is not None
        assert "cupy" not in sys.modules
        assert "pydyn.dynamics.ensembles.nvt" not in sys.modules
        assert "pydyn.dynamics.ensembles.nhc" not in sys.modules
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
        assert "pydyn.dynamics.driver" not in sys.modules
        assert "pydyn.dynamics.ensembles.base" not in sys.modules
        assert "pydyn.forces.hotpp_force" not in sys.modules
        """
    )


def test_top_level_lazy_exports_remain_accessible():
    run_import_check(
        """
        import sys
        import pydyn

        assert pydyn.FORCES == "forces"
        assert pydyn.MAGNETIC_FORCES == "magnetic_forces"
        assert pydyn.ForceEvaluator is not None
        assert pydyn.ForceRegistry is not None
        assert "cupy" not in sys.modules
        assert "pydyn.forces.hotpp_force" not in sys.modules
        """
    )


def test_npt_configuration_exports_are_available_at_intended_namespaces():
    run_import_check(
        """
        import pydyn

        assert pydyn.TargetStress is not None
        assert pydyn.LinearRamp is not None
        from pydyn.dynamics import BarostatConfig
        assert BarostatConfig is not None
        """
    )


def test_canonical_spin_extension_is_available_from_top_level():
    run_import_check(
        """
        import sys
        import pydyn

        assert pydyn.CanonicalSpinExtension is not None
        assert pydyn.TSPINNHThermostatExtension is not None
        assert "pydyn.state" in sys.modules
        """
    )


def test_landau_heisenberg_model_is_available_from_public_namespaces():
    run_import_check(
        """
        import pydyn
        import pydyn.forces

        assert pydyn.LandauHeisenbergForceModel is not None
        assert (
            pydyn.forces.LandauHeisenbergForceModel
            is pydyn.LandauHeisenbergForceModel
        )
        """
    )


def test_spin_nvt_export_is_available_from_public_namespaces():
    run_import_check(
        """
        import pydyn.dynamics as dynamics
        import pydyn.dynamics.ensembles as ensembles

        assert dynamics.SpinNVTNoseHoover is not None
        assert ensembles.SpinNVTNoseHoover is dynamics.SpinNVTNoseHoover
        """
    )


def test_tspin_exports_are_available_from_public_namespaces():
    run_import_check(
        """
        import pydyn.dynamics as dynamics
        import pydyn.dynamics.ensembles as ensembles

        assert dynamics.TSPINKickOp is not None
        assert dynamics.TSPINDriftOp is not None
        assert dynamics.TSPINNVE is not None
        assert dynamics.TSPINNoseHooverChainThermostatOp is not None
        assert dynamics.TSPINNVT is not None
        assert ensembles.TSPINKickOp is dynamics.TSPINKickOp
        assert ensembles.TSPINDriftOp is dynamics.TSPINDriftOp
        assert ensembles.TSPINNVE is dynamics.TSPINNVE
        assert (
            ensembles.TSPINNoseHooverChainThermostatOp
            is dynamics.TSPINNoseHooverChainThermostatOp
        )
        assert ensembles.TSPINNVT is dynamics.TSPINNVT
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


def test_monte_carlo_public_api_is_available_at_intended_namespaces():
    run_import_check(
        """
        import pydyn
        import pydyn.mc

        from pydyn import MonteCarlo, MonteCarloUpdater
        from pydyn.mc import (
            MetropolisSampler,
            CanonicalTarget,
            ForceEvaluatorEnergy,
            CartesianSpinMove,
            SpinRotationMove,
        )

        assert MonteCarlo is pydyn.mc.MonteCarlo
        assert MonteCarloUpdater is pydyn.mc.MonteCarloUpdater
        assert set(pydyn.mc.__all__) == {
            "MonteCarlo",
            "MetropolisSampler",
            "CanonicalTarget",
            "ForceEvaluatorEnergy",
            "CartesianSpinMove",
            "SpinRotationMove",
            "MonteCarloUpdater",
        }
        assert "MonteCarlo" in pydyn.__all__
        assert "MonteCarloUpdater" in pydyn.__all__
        assert "MetropolisSampler" not in pydyn.__all__
        assert "CartesianSpinMove" not in pydyn.__all__
        """
    )


def test_dynamics_core_imports_are_lightweight():
    run_import_check(
        """
        import sys
        import pydyn
        assert "pydyn.dynamics" not in sys.modules
        from pydyn.dynamics import Ensemble, Operator
        from pydyn.dynamics.ensembles.base import Ensemble as Base
        import pydyn.plugins
        assert Ensemble is Base
        assert "cupy" not in sys.modules
        assert "torch" not in sys.modules
        assert "pydyn.dynamics.ensembles.nvt" not in sys.modules
        assert "pydyn.dynamics.ensembles.nhc" not in sys.modules
        """
    )


def test_pimd_package_imports_without_optional_backends():
    run_import_check(
        """
        import sys
        import pydyn
        import pydyn.dynamics
        import pydyn.dynamics.pimd as pimd

        assert "PIMDNVT" in pimd.__all__
        assert "load_checkpoint" in pimd.__all__
        assert pydyn.dynamics.ESTIMATOR_KEYS is pimd.ESTIMATOR_KEYS
        assert {"cupy", "numpy", "torch", "ase", "pydyn.state"}.isdisjoint(sys.modules)
        assert not any(name.startswith("pydyn.dynamics.pimd.") for name in sys.modules)
        """,
        no_site=True,
    )


def test_pimd_exports_and_legacy_imports_share_canonical_objects():
    run_import_check(
        """
        from importlib import import_module

        import pydyn.dynamics as dynamics
        from pydyn.dynamics import PIMDNVT, Simulation, pimd
        from pydyn.dynamics.driver import Simulation as Driver
        from pydyn.dynamics.ensembles.nph import MTTKNPH
        from pydyn.state import RingPolymerExtension

        assert Simulation is Driver
        assert PIMDNVT is pimd.PIMDNVT
        assert dynamics.MTTKNPH is MTTKNPH
        assert pimd.RingPolymerExtension is RingPolymerExtension

        compatible_paths = (
            ("initializer", "initializer", "RingPolymerInitializer"),
            ("ensembles.pimd", "ensembles", "PIMDBase PIMDNVE PIMDNVT PIMDNPT"),
            ("ensembles.pimd", "operators",
             "BeadKickOp CentroidDriftOp ModePropagationOp PILELangevinOp "
             "BZPBarostatOUOp BZPBarostatKickOp BZPCentroidCellOp"),
            ("ensembles.pimd_mtk", "mtk", "PIMDMTKNPT PIMDMTKNPH"),
            ("beadforce", "beadforce", "BeadForceEvaluator BeadForcePacket BeadView"),
            ("ringpolymer", "ringpolymer",
             "build_mode_matrix mode_frequencies spring_energy"),
            ("ringpolymer", "estimators", "kinetic_cv kinetic_primitive kinetic_virial stress_cv"),
            ("pimd_record", "record", "ScalarRecorder"),
            ("pimd_verify", "verify", "compare_trajectories relative_gap"),
            ("pimd_checkpoint", "checkpoint",
             "capture capture_checkpoint capture_simulation capture_simulation_checkpoint "
             "load load_checkpoint restore restore_checkpoint restore_simulation "
             "restore_simulation_checkpoint save save_checkpoint require_signature validate"),
            ("pimd_signature", "signature",
             "build_signature matching_signature operator_identity operator_identities "
             "provider_fingerprint provider_routes require_supported_components"),
        )
        for old_path, new_path, names in compatible_paths:
            canonical = import_module(f"pydyn.dynamics.pimd.{new_path}")
            legacy = import_module(f"pydyn.dynamics.{old_path}")
            for name in names.split():
                value = getattr(canonical, name)
                assert value.__module__ == canonical.__name__, name
                assert getattr(pimd, name) is value, name
                assert getattr(legacy, name) is value, name
                if name in dynamics.__all__:
                    assert getattr(dynamics, name) is value, name

        # Legacy fault-injection paths reach the implementation globals.
        assert import_module("pydyn.dynamics.pimd_checkpoint") is pimd.checkpoint
        """
    )


def test_old_dynamics_entrypoints_are_removed():
    run_import_check(
        """
        import importlib.util
        import pydyn
        for name in ("simulation", "initializer", "ensembles"):
            assert importlib.util.find_spec("pydyn." + name) is None
        for name in ("Simulation", "Ensemble", "VelocityVerlet", "BarostatConfig"):
            assert name not in pydyn.__all__
            assert not hasattr(pydyn, name)
        """,
        no_site=True,
    )


def test_dynamics_concrete_exports_match_implementations():
    run_import_check(
        """
        import pydyn.dynamics as dynamics
        import pydyn.dynamics.ensembles as ensembles
        from pydyn.dynamics.driver import Simulation
        assert dynamics.Simulation is Simulation
        from pydyn.dynamics.initializer import (
            VelocityInitializer,
            MaxwellBoltzmannDistribution,
            TSPINMaxwellBoltzmannDistribution,
        )
        for name in ensembles.__all__:
            assert getattr(dynamics, name) is getattr(ensembles, name)
        for cls in (VelocityInitializer, MaxwellBoltzmannDistribution,
                    TSPINMaxwellBoltzmannDistribution):
            assert getattr(dynamics, cls.__name__) is cls
        """
    )


def test_ufm_models_are_lazy_public_exports():
    run_import_check(
        """
        import sys
        import pydyn
        import pydyn.forces as forces
        assert "cupy" not in sys.modules
        assert "torch" not in sys.modules
        assert "pydyn.forces.ufm_force" not in sys.modules
        assert "UFMParameter" in pydyn.__all__
        assert "UFMForceModel" in forces.__all__
        assert pydyn.UFMParameter is forces.UFMParameter
        assert pydyn.UFMForceModel is forces.UFMForceModel
        """
    )


def test_linear_combination_is_a_lazy_public_export():
    run_import_check(
        """
        import sys
        import pydyn
        import pydyn.forces as forces
        assert "cupy" not in sys.modules
        assert "torch" not in sys.modules
        assert "pydyn.forces.composite" not in sys.modules
        assert "LinearCombinationForceModel" in pydyn.__all__
        assert pydyn.LinearCombinationForceModel is forces.LinearCombinationForceModel
        """
    )
