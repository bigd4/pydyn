"""State class and extension tests.
State 类和扩展测试。

Tests verify state management, kinetic energy calculations, volume computation,
extension registry, and roundtrip conversions with ASE Atoms objects.
"""

import re

import pytest
import cupy as cp
from ase import Atoms

from pydyn.state import (
    CanonicalSpinExtension,
    MTTKBarostatExtension,
    NHThermostatExtension,
    SpinExtension,
    State,
    TSPINNHThermostatExtension,
)
from pydyn.constants import Constants
from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext


class TestCanonicalSpinExtension:
    """Tests for direct Cartesian canonical spin phase-space storage."""

    def test_stores_cartesian_phase_space_and_derives_properties(self):
        """Catch loss of small spins or wrong canonical kinetic energy."""
        spins = cp.asarray([[1.0e-6, 0.0, 0.0], [0.0, 2.0, 0.0]])
        momenta = cp.asarray([[0.2, 0.0, 0.0], [0.0, -0.4, 0.0]])

        ext = CanonicalSpinExtension(spins, momenta, inertias=2.0)

        assert bool(cp.array_equal(ext.spins, spins))
        assert bool(cp.array_equal(ext.momenta, momenta))
        assert bool(cp.array_equal(ext.inertias, cp.asarray([2.0, 2.0])))
        assert float(ext.magnitude[0]) == pytest.approx(1.0e-6)
        assert bool(
            cp.array_equal(ext.vector, cp.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        )
        assert ext.degrees_of_freedom == 6
        assert float(ext.kinetic_energy) == pytest.approx(0.05)

    def test_defaults_momenta_to_zero(self):
        """Catch a missing canonical-momentum initialization."""
        ext = CanonicalSpinExtension(cp.ones((3, 3)), inertias=0.5)

        assert bool(cp.array_equal(ext.momenta, cp.zeros((3, 3))))

    def test_defaults_active_mask_to_all_sites(self):
        """Catch legacy construction accidentally disabling spin sites."""
        ext = CanonicalSpinExtension(cp.ones((3, 3)), inertias=0.5)

        assert ext.active_mask.dtype == cp.dtype(bool)
        assert bool(cp.array_equal(ext.active_mask, cp.ones(3, dtype=bool)))

    def test_active_mask_controls_derived_phase_space_operations(self):
        """Catch inactive sites contributing DOF, kinetic energy, or scaling."""
        ext = CanonicalSpinExtension(
            spins=[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            momenta=[[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            inertias=[2.0, 4.0],
            active_mask=cp.asarray([True, False]),
        )

        assert ext.degrees_of_freedom == 3
        assert float(ext.kinetic_energy) == pytest.approx(1.0)

        ext.scale_momenta(0.5)

        assert bool(
            cp.array_equal(
                ext.momenta,
                cp.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            )
        )

    def test_degrees_of_freedom_is_cached_for_static_active_mask(
        self,
        monkeypatch,
    ):
        """Catch repeated device reductions when reading static spin DOF."""
        ext = CanonicalSpinExtension(
            cp.zeros((3, 3)),
            inertias=1.0,
            active_mask=cp.asarray([True, False, True]),
        )

        def reject_device_reduction(*args, **kwargs):
            raise AssertionError("spin DOF must not be recomputed")

        monkeypatch.setattr(cp, "count_nonzero", reject_device_reduction)

        assert ext.degrees_of_freedom == 6

    @pytest.mark.parametrize(
        "active_mask",
        [
            [1, 0],
            cp.asarray([True]),
            cp.ones((2, 1), dtype=bool),
        ],
    )
    def test_rejects_invalid_active_mask(self, active_mask):
        """Catch non-Boolean or non-per-atom active-site configuration."""
        with pytest.raises((TypeError, ValueError), match="active_mask"):
            CanonicalSpinExtension(
                cp.zeros((2, 3)),
                inertias=1.0,
                active_mask=active_mask,
            )

    @pytest.mark.parametrize(
        ("spins", "momenta"),
        [
            ([[1.0, 0.0, 0.0], [0.1, 0.0, 0.0]], None),
            (
                [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            ),
        ],
    )
    def test_rejects_nonzero_inactive_phase_space_rows(self, spins, momenta):
        """Catch silent projection of invalid inactive canonical data."""
        with pytest.raises(ValueError, match="Inactive spin sites"):
            CanonicalSpinExtension(
                spins,
                momenta,
                inertias=1.0,
                active_mask=cp.asarray([True, False]),
            )

    def test_active_zero_spin_remains_a_canonical_degree_of_freedom(self):
        """Catch inferring activity from instantaneous spin magnitude."""
        ext = CanonicalSpinExtension(
            cp.zeros((1, 3)),
            inertias=2.0,
            active_mask=cp.asarray([True]),
        )

        assert ext.degrees_of_freedom == 3

    def test_integer_lists_are_promoted_before_derived_properties(self):
        """Catch integer storage that truncates directions and dynamics."""
        ext = CanonicalSpinExtension([[1, 1, 0]], [[1, 0, 0]], 2)
        zero_momenta = CanonicalSpinExtension([[1, 1, 0]], inertias=2)

        assert ext.spins.dtype.kind == "f"
        assert ext.momenta.dtype == ext.spins.dtype
        assert ext.inertias.dtype == ext.spins.dtype
        assert zero_momenta.momenta.dtype == zero_momenta.spins.dtype
        assert bool(cp.array_equal(zero_momenta.momenta, cp.zeros((1, 3))))
        assert bool(
            cp.allclose(
                ext.vector,
                cp.asarray([[2**-0.5, 2**-0.5, 0.0]]),
            )
        )

    def test_rejects_complex_phase_space_values(self):
        """Catch canonical arrays remaining complex instead of real floating."""
        with pytest.raises(ValueError, match="must contain real values"):
            CanonicalSpinExtension([[1.0 + 1.0j, 0.0, 0.0]], inertias=2.0)

    @pytest.mark.parametrize("inertias", [0.0, -1.0, cp.asarray([1.0, cp.nan])])
    def test_rejects_nonpositive_or_nonfinite_inertias(self, inertias):
        """Catch invalid canonical masses that make kinetic energy undefined."""
        with pytest.raises(ValueError, match="finite and strictly positive"):
            CanonicalSpinExtension(cp.ones((2, 3)), inertias=inertias)

    @pytest.mark.parametrize(
        ("spins", "momenta", "inertias", "message"),
        [
            (cp.ones(3), None, 1.0, "spins must have shape (N, 3)"),
            (cp.ones((2, 3)), cp.ones((2, 2)), 1.0, "momenta must have shape (N, 3)"),
            (cp.ones((2, 3)), None, cp.ones((2, 1)), "inertias must have shape (N,)"),
        ],
    )
    def test_rejects_invalid_phase_space_shapes(self, spins, momenta, inertias, message):
        """Catch phase-space arrays whose shape cannot map to atoms."""
        with pytest.raises(ValueError, match=re.escape(message)):
            CanonicalSpinExtension(spins, momenta, inertias)

    @pytest.mark.parametrize(
        ("spins", "momenta", "message"),
        [
            (cp.asarray([[cp.nan, 0.0, 0.0]]), None, "spins must contain only finite values"),
            (cp.ones((1, 3)), cp.asarray([[cp.inf, 0.0, 0.0]]), "momenta must contain only finite values"),
        ],
    )
    def test_rejects_nonfinite_phase_space_values(self, spins, momenta, message):
        """Catch NaN or infinity in canonical coordinates or momenta."""
        with pytest.raises(ValueError, match=message):
            CanonicalSpinExtension(spins, momenta, inertias=1.0)

    def test_zero_spin_has_zero_direction_without_mutating_storage(self):
        """Catch normalization of a zero spin or projection of tiny spins."""
        spins = cp.asarray([[0.0, 0.0, 0.0], [1.0e-12, 0.0, 0.0]])
        ext = CanonicalSpinExtension(spins, inertias=1.0)

        assert bool(cp.array_equal(ext.vector[0], cp.zeros(3)))
        assert bool(cp.array_equal(ext.spins, spins))
        assert float(ext.magnitude[1]) == pytest.approx(1.0e-12)

    def test_validate_atom_count_checks_populated_phase_space(self):
        """Catch attachment of spin arrays to a State with another atom count."""
        ext = CanonicalSpinExtension(cp.ones((2, 3)), inertias=1.0)

        ext.validate_atom_count(2)
        with pytest.raises(ValueError, match="expected 3 atoms, got 2"):
            ext.validate_atom_count(3)

    def test_requires_inertias_for_populated_spins(self):
        """Catch construction of dynamics-ready spins without canonical inertias."""
        with pytest.raises(ValueError, match="inertias are required"):
            CanonicalSpinExtension(cp.ones((2, 3)))

    def test_allows_empty_construction_for_state_from_atoms(self):
        """Keep an empty extension available for ASE-driven population."""
        ext = CanonicalSpinExtension()

        assert ext.spins is None
        assert ext.momenta is None
        assert ext.inertias is None

    def test_copy_and_scaling_are_independent(self):
        """Catch copies that share momentum storage or omit it from comparison."""
        ext = CanonicalSpinExtension(
            cp.asarray([[1.0, 0.0, 0.0]]),
            cp.asarray([[2.0, 0.0, 0.0]]),
            cp.asarray([4.0]),
        )

        copied = ext.copy()
        copied.scale_momenta(0.5)

        assert bool(cp.array_equal(ext.momenta, cp.asarray([[2.0, 0.0, 0.0]])))
        assert bool(cp.array_equal(copied.momenta, cp.asarray([[1.0, 0.0, 0.0]])))
        assert not ext.configure_same_as(copied)

    def test_copy_and_configuration_include_active_mask(self):
        """Catch copies or compatibility checks that lose site activity."""
        ext = CanonicalSpinExtension(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            inertias=[1.0, 1.0],
            active_mask=cp.asarray([True, False]),
        )

        copied = ext.copy()

        assert bool(cp.array_equal(copied.active_mask, ext.active_mask))
        assert copied.active_mask is not ext.active_mask
        copied.active_mask[:] = True
        assert not ext.configure_same_as(copied)

    def test_ase_round_trip_preserves_all_phase_space_arrays(self):
        """Catch loss of canonical momenta or inertias in ASE serialization."""
        source = CanonicalSpinExtension(
            cp.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            cp.asarray([[0.2, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            cp.asarray([2.0, 3.0]),
            active_mask=cp.asarray([True, False]),
        )
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

        source.to_atoms(atoms)
        restored = CanonicalSpinExtension()
        restored.from_atoms(atoms)

        assert bool(cp.array_equal(restored.spins, source.spins))
        assert bool(cp.array_equal(restored.momenta, source.momenta))
        assert bool(cp.array_equal(restored.inertias, source.inertias))
        assert bool(cp.array_equal(restored.active_mask, source.active_mask))
        assert atoms.info["spin_active_mask"].dtype == bool

    def test_ase_loading_without_active_mask_preserves_legacy_all_active_data(self):
        """Catch breaking ASE records produced before active masks existed."""
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        atoms.info["spin"] = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
        atoms.info["spin_momenta"] = [[0.2, 0.0, 0.0], [0.0, -0.4, 0.0]]
        atoms.info["spin_inertias"] = [2.0, 3.0]

        restored = CanonicalSpinExtension()
        restored.from_atoms(atoms)

        assert bool(cp.array_equal(restored.active_mask, cp.ones(2, dtype=bool)))

    def test_ase_loading_promotes_integer_phase_space_to_float(self):
        """Catch ASE loading that bypasses constructor dtype normalization."""
        atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        atoms.info["spin"] = [[1, 1, 0]]
        atoms.info["spin_momenta"] = [[1, 0, 0]]
        atoms.info["spin_inertias"] = [2]

        restored = CanonicalSpinExtension()
        restored.from_atoms(atoms)

        assert restored.spins.dtype.kind == "f"
        assert restored.momenta.dtype == restored.spins.dtype
        assert restored.inertias.dtype == restored.spins.dtype

    def test_ase_loading_requires_all_canonical_spin_keys(self):
        """Catch partial ASE spin records that cannot define phase space."""
        with pytest.raises(ValueError, match="requires canonical spin keys"):
            CanonicalSpinExtension().from_atoms(Atoms("H2"))


class TestTSPINNHThermostatExtension:
    """Tests for spin-specific Nosé--Hoover chain state."""

    def test_copy_preserves_independent_arrays_and_metadata(self):
        """Catch aliasing or loss of spin thermostat configuration."""
        ext = TSPINNHThermostatExtension(
            Q=cp.asarray([2.0, 3.0, 4.0, 1.0]),
            eta=cp.asarray([0.1, 0.2, 0.3, 0.0]),
            p_eta=cp.asarray([1.0, 2.0, 3.0, 0.0]),
            t_tau=0.25,
            tchain=3,
            reference_target_temp=400.0,
            spin_dof=6,
        )

        copied = ext.copy()
        copied.Q[0] = 99.0
        copied.eta[0] = 99.0
        copied.p_eta[0] = 99.0

        assert ext.descriptor == "tspin_nh_thermostat"
        assert float(ext.Q[0]) == 2.0
        assert float(ext.eta[0]) == 0.1
        assert float(ext.p_eta[0]) == 1.0
        assert copied.t_tau == 0.25
        assert copied.tchain == 3
        assert copied.reference_target_temp == 400.0
        assert copied.spin_dof == 6

    @pytest.mark.parametrize(
        "changed",
        [
            {"t_tau": 0.5},
            {"tchain": 4},
            {"reference_target_temp": 500.0},
            {"spin_dof": 9},
        ],
    )
    def test_configuration_comparison_checks_all_spin_metadata(self, changed):
        """Catch reuse of thermostat state with incompatible chain masses."""
        values = {
            "t_tau": 0.25,
            "tchain": 3,
            "reference_target_temp": 400.0,
            "spin_dof": 6,
        }
        left = TSPINNHThermostatExtension(**values)
        right = TSPINNHThermostatExtension(**{**values, **changed})

        assert left.configure_same_as(TSPINNHThermostatExtension(**values))
        assert not left.configure_same_as(right)

    def test_thermostat_energy_uses_spin_dof_and_excludes_dummy_element(self):
        """Catch atomic DOF use or a dummy-chain contribution to energy."""
        ext = TSPINNHThermostatExtension(
            Q=cp.asarray([2.0, 3.0, 4.0, 1.0]),
            eta=cp.asarray([0.1, 0.2, 0.3, 99.0]),
            p_eta=cp.asarray([1.0, 2.0, 3.0, 100.0]),
            t_tau=0.25,
            tchain=3,
            reference_target_temp=400.0,
            spin_dof=6,
        )
        context = SimulationContext(target_temp=400.0)
        kT = Constants.kB * 400.0
        expected = 0.5 * (1.0 / 2.0 + 4.0 / 3.0 + 9.0 / 4.0)
        expected += 6.0 * kT * 0.1 + kT * (0.2 + 0.3)

        assert ext.get_thermostat_energy(State(), context) == pytest.approx(expected)


class TestStateInitialization:
    """Test State object creation and basic properties.
    测试 State 对象创建和基本属性。
    """

    def test_state_creation(self, mock_state):
        """Test that a state can be created with all attributes.
        测试可以使用所有属性创建状态。
        """
        assert mock_state is not None
        assert mock_state.n_global == 3
        assert mock_state.local.r is not None
        assert mock_state.local.p is not None
        assert mock_state.local.m is not None
        assert mock_state.local.atomic_number is not None
        assert mock_state.box is not None

    def test_state_atom_count(self, mock_state):
        """On one GPU, all atoms have one row in each local array.
        单卡时每个原子在各本地数组中均占一行。
        """
        atoms = mock_state.local
        assert atoms.n_owned == mock_state.n_global
        assert atoms.n_owned == len(atoms.r) == len(atoms.p)
        assert atoms.n_owned == len(atoms.m) == len(atoms.atomic_number)
        assert not hasattr(mock_state, "n_owned")

    def test_empty_state_initialization(self):
        """Test that a state with no atoms can be created.
        测试可以创建没有原子的状态。
        """
        state = State()
        assert state.n_global == state.local.n_owned == 0
        assert state.local.r is None

    @pytest.mark.parametrize("name", ["r", "p", "m", "atomic_number", "N"])
    def test_retired_atom_attributes_reject_reads_and_writes(self, mock_state, name):
        """An old assignment must fail before it can hide a stale atom array.
        旧脚本向顶层属性赋值时应立即报错，避免实际使用的原子数组未更新。
        """
        with pytest.raises(AttributeError):
            getattr(mock_state, name)
        original = mock_state.n_global if name == "N" else getattr(mock_state.local, name)
        replacement = original if name == "N" else original.copy()
        target = "state.n_global" if name == "N" else f"state.local.{name}"
        with pytest.raises(AttributeError, match=re.escape(target)):
            setattr(mock_state, name, replacement)
        assert not hasattr(mock_state, name)
        if name != "N":
            assert getattr(mock_state.local, name) is original
        assert mock_state.n_global == mock_state.local.n_owned == 3

    def test_local_fields_follow_import_and_same_layout_replacement(self):
        atoms = Atoms("CuAg", positions=[[0, 0, 0], [2.5, 0, 0]],
                      cell=[10, 10, 16], pbc=[True, True, False])
        state = State()
        assert state.from_atoms(atoms) is state
        assert state.n_global == state.local.n_owned == 2
        assert state.box.shape == (3, 3)
        assert tuple(state.pbc) == (True, True, False)

        for name in ("r", "p", "m", "atomic_number"):
            replacement = getattr(state.local, name).copy()
            setattr(state.local, name, replacement)
            assert getattr(state.local, name) is replacement
            assert state.n_global == state.local.n_owned == 2

        # Reusing the handle for a different structure must refresh the layout.
        state.from_atoms(atoms.repeat((2, 1, 1)))
        assert state.n_global == state.local.n_owned == 4
        assert state.local.r.shape == (4, 3)
        assert state.to_atoms().get_chemical_symbols() == ["Cu", "Ag", "Cu", "Ag"]


class TestKineticEnergy:
    """Test kinetic energy calculations.
    测试动能计算。
    """

    def test_zero_momentum_zero_ke(self, mock_state):
        """Test that zero momentum gives zero kinetic energy.
        测试零动量给出零动能。
        """
        assert mock_state.kinetic_energy == 0.0

    def test_kinetic_energy_calculation(self, mock_state_with_momentum):
        """Test kinetic energy is correctly computed from momenta.
        测试从动量正确计算动能。

        KE = 0.5 * sum(p_i^2 / m_i) * mv2_to_e
        / KE = 0.5 * sum(p_i^2 / m_i) * mv2_to_e
        """
        state = mock_state_with_momentum
        # p = [0.01, 0.01, 0.01] for each atom, m = 1.0
        # 每个原子 p = [0.01, 0.01, 0.01]，m = 1.0
        # KE = 0.5 * 3 atoms * (0.01^2 + 0.01^2 + 0.01^2) / 1.0 * mv2_to_e
        # KE = 0.5 * 3 * 0.0003 * mv2_to_e

        array_module = cp
        expected_ke_raw = 0.5 * 3 * (0.01**2 + 0.01**2 + 0.01**2) / 1.0
        expected_ke = expected_ke_raw * Constants.mv2_to_e

        # Allow for floating point precision
        # 允许浮点精度
        assert abs(state.kinetic_energy - expected_ke) < 1e-12

    def test_kinetic_energy_positive(self, mock_state_with_momentum):
        """Test that kinetic energy is non-negative.
        测试动能为非负。
        """
        assert mock_state_with_momentum.kinetic_energy >= 0.0

    def test_kinetic_energy_proportional_to_mass(self):
        """Test that heavier atoms contribute more to KE.
        测试较重的原子对 KE 贡献更多。
        """
        array_module = cp

        # Create two states with same momentum but different masses
        # 创建两个状态，相同动量但不同质量
        p_common = 0.01

        # Light atom (m=1)
        state1 = State(
            r=array_module.array([[0.0, 0.0, 0.0]], dtype=float),
            p=array_module.array([[p_common, 0.0, 0.0]], dtype=float),
            m=array_module.array([1.0], dtype=float),
            box=array_module.eye(3, dtype=float) * 10,
            atomic_number=array_module.array([18], dtype=int),
            pbc=array_module.array([True, True, True])
        )

        # Heavy atom (m=10)
        state2 = State(
            r=array_module.array([[0.0, 0.0, 0.0]], dtype=float),
            p=array_module.array([[p_common, 0.0, 0.0]], dtype=float),
            m=array_module.array([10.0], dtype=float),
            box=array_module.eye(3, dtype=float) * 10,
            atomic_number=array_module.array([18], dtype=int),
            pbc=array_module.array([True, True, True])
        )

        # Same momentum, different mass -> KE inversely proportional to mass
        # 相同动量，不同质量 -> KE 与质量成反比
        assert state1.kinetic_energy > state2.kinetic_energy


class TestVolume:
    """Test volume calculations.
    测试体积计算。
    """

    def test_volume_cubic_cell(self, mock_state):
        """Test volume of a cubic cell.
        测试立方体盒的体积。
        """
        # Default box is 10x10x10 Angstroms
        # 默认盒是 10x10x10 Angstroms
        expected_volume = 10.0 * 10.0 * 10.0
        assert abs(mock_state.volume - expected_volume) < 1e-10

    def test_volume_zero_for_none_box(self):
        """Test that volume is zero if box is None.
        测试如果盒为 None，体积为零。
        """
        state = State()
        assert state.volume == 0.0

    def test_volume_identity_determinant(self):
        """Test volume for identity box matrix.
        测试单位矩阵盒的体积。
        """
        array_module = cp
        state = State(
            r=array_module.array([[0.0, 0.0, 0.0]], dtype=float),
            p=array_module.zeros((1, 3), dtype=float),
            m=array_module.array([1.0], dtype=float),
            box=array_module.eye(3, dtype=float),
            atomic_number=array_module.array([18], dtype=int),
            pbc=array_module.array([True, True, True])
        )
        assert abs(state.volume - 1.0) < 1e-10


class TestExtensionRegistry:
    """Test state extension registration and retrieval.
    测试状态扩展注册和检索。
    """

    def test_register_extension(self, mock_state):
        """Test that extensions can be registered.
        测试可以注册扩展。
        """
        extension = SpinExtension()
        mock_state.register_extension(extension)
        assert mock_state.has_extension("spin")
        assert mock_state.spin is extension

    def test_register_extension_with_custom_name(self, mock_state):
        """Test that extensions can be registered with a custom name.
        测试可以用自定义名称注册扩展。
        """
        extension = SpinExtension()
        mock_state.register_extension(extension, name="custom_spin")
        assert mock_state.has_extension("custom_spin")
        assert mock_state.custom_spin is extension

    def test_get_extension(self, mock_state):
        """Test that registered extensions can be retrieved.
        测试可以检索已注册的扩展。
        """
        extension = SpinExtension()
        mock_state.register_extension(extension)
        retrieved = mock_state.get_extension("spin")
        assert retrieved is extension

    def test_get_missing_extension_returns_none_by_default(self, mock_state):
        """Test that optional missing extensions return None.
        测试可选缺失扩展默认返回 None。
        """
        assert mock_state.get_extension("nonexistent") is None

    def test_get_required_missing_extension_raises(self, mock_state):
        """Test that required missing extensions raise ValueError.
        测试必需缺失扩展会引发 ValueError。
        """
        with pytest.raises(ValueError, match="State requires extension 'nonexistent'"):
            mock_state.get_extension("nonexistent", required=True)

    def test_extension_empty_custom_name_raises(self, mock_state):
        """Test that registering with an empty custom name raises ValueError.
        测试使用空自定义名称注册会引发 ValueError。
        """
        extension = SpinExtension()
        with pytest.raises(ValueError):
            mock_state.register_extension(extension, name="")

    @pytest.mark.parametrize("name", [
        "atom", "system", "atom.position", "system.cell", "local.r", "atom.anchor",
    ])
    def test_reserved_namespace_rejected_before_binding(self, mock_state, name):
        spin = SpinExtension()
        mock_state.register_extension(spin)
        with pytest.raises(ValueError, match="reserved.*[Rr]ename") as error:
            mock_state.register_extension(spin, name=name)
        assert name in str(error.value)
        assert list(mock_state.iter_extensions()) == [("spin", spin)]
        assert mock_state.spin is spin
        assert not hasattr(mock_state, name)

    @pytest.mark.parametrize("name", ["atom", "system"])
    def test_reserved_descriptor_rejected_by_constructor(self, name):
        class Plugin:
            descriptor = name

        with pytest.raises(ValueError, match="reserved.*[Rr]ename"):
            State(extensions=[Plugin()])

    @pytest.mark.parametrize("name", ["atom_group", "system_bath", "local_moments"])
    def test_similar_extension_names_remain_available(self, name):
        state = State()
        spin = SpinExtension()
        state.register_extension(spin, name=name)
        assert state.get_extension(name) is spin

    def test_extension_none_raises(self, mock_state):
        """Test that registering None extension raises ValueError.
        测试注册 None 扩展会引发 ValueError。
        """
        with pytest.raises(ValueError):
            mock_state.register_extension(None)

    def test_extension_missing_descriptor_raises(self, mock_state):
        """Test that extensions need a descriptor unless name is provided.
        测试没有自定义名称时 extension 必须声明 descriptor。
        """
        class MissingDescriptor:
            descriptor = None

        with pytest.raises(ValueError, match="Extension descriptor cannot be empty"):
            mock_state.register_extension(MissingDescriptor())

    def test_has_extension_false_for_unregistered(self, mock_state):
        """Test that has_extension returns False for unregistered.
        测试 has_extension 对于未注册的返回 False。
        """
        assert not mock_state.has_extension("nonexistent")

    def test_multiple_extensions(self, mock_state):
        """Test registering multiple extensions.
        测试注册多个扩展。
        """
        spin_ext = SpinExtension()
        nh_ext = NHThermostatExtension()
        mttk_ext = MTTKBarostatExtension()

        mock_state.register_extension(spin_ext)
        mock_state.register_extension(nh_ext)
        mock_state.register_extension(mttk_ext)

        assert mock_state.has_extension("spin")
        assert mock_state.has_extension("nh_thermostat")
        assert mock_state.has_extension("mttk_barostat")

    def test_iter_extensions(self, mock_state):
        """Test that extensions can be iterated in registration order.
        测试 extension 可以按注册顺序遍历。
        """
        spin_ext = SpinExtension()
        nh_ext = NHThermostatExtension()
        mock_state.register_extension(spin_ext)
        mock_state.register_extension(nh_ext)

        assert list(mock_state.iter_extensions()) == [
            ("spin", spin_ext),
            ("nh_thermostat", nh_ext),
        ]

    def test_remove_extension(self, mock_state):
        """Test that an extension can be removed through the public API.
        测试可以通过公开 API 移除 extension。
        """
        extension = SpinExtension()
        mock_state.register_extension(extension)

        mock_state.remove_extension("spin")

        assert not mock_state.has_extension("spin")
        assert mock_state.get_extension("spin") is None
        assert not hasattr(mock_state, "spin")

    def test_legacy_component_api_is_not_exposed(self, mock_state):
        """Test that legacy component management API is not exposed.
        测试旧 component 管理 API 不再暴露。
        """
        assert not hasattr(mock_state, "components")
        assert not hasattr(mock_state, "add_component")
        assert not hasattr(mock_state, "remove_component")


class TestStateCopy:
    """Test state copying and independence.
    测试状态复制和独立性。
    """

    def test_copy_creates_independent_state(self, mock_state_with_momentum):
        """Test that copy creates independent arrays.
        测试复制创建独立的数组。
        """
        state_copy = mock_state_with_momentum.copy()

        # Modify the copy's momentum
        # 修改副本的动量
        state_copy.local.p[0, 0] = 999.0

        # Original should be unchanged
        # 原始应该保持不变
        original_val = float(mock_state_with_momentum.local.p[0, 0])
        assert original_val != 999.0

    def test_copy_has_same_values(self, mock_state_with_momentum):
        """Test that copy has same values as original.
        测试副本与原始值相同。
        """
        state_copy = mock_state_with_momentum.copy()

        atoms = mock_state_with_momentum.local
        assert cp.allclose(state_copy.local.r, atoms.r)
        assert cp.allclose(state_copy.local.p, atoms.p)
        assert cp.allclose(state_copy.local.m, atoms.m)
        assert cp.array_equal(state_copy.local.atomic_number, atoms.atomic_number)

    def test_copy_preserves_extensions(self, mock_state):
        """Test that copying preserves registered extensions.
        测试复制保留已注册的扩展。
        """
        extension = SpinExtension()
        mock_state.register_extension(extension)

        state_copy = mock_state.copy()
        assert state_copy.has_extension("spin")

    def test_copy_preserves_directional_barostat_configuration(self, mock_state):
        extension = MTTKBarostatExtension(
            W=cp.asarray([1.0, 2.0]),
            box_p=cp.asarray([0.1, 0.2]),
            R=cp.asarray([3.0, 1.0]),
            xi=cp.zeros(2),
            p_xi=cp.zeros(2),
            components=("x", "z"),
            component_taus=(1.0, 2.0),
            pressure_dof=2,
        )
        mock_state.register_extension(extension)

        copied = mock_state.copy().get_extension(
            "mttk_barostat",
            required=True,
        )

        assert copied.components == ("x", "z")
        assert copied.component_taus == (1.0, 2.0)
        assert copied.pressure_dof == 2
        assert cp.array_equal(copied.W, extension.W)
        assert copied.W is not extension.W

    def test_copy_preserves_barostat_reference_work(self, mock_state):
        extension = MTTKBarostatExtension(
            W=cp.asarray([1.0, 2.0]),
            box_p=cp.asarray([0.0, 0.0]),
            R=cp.ones(2),
            xi=cp.zeros(2),
            p_xi=cp.zeros(2),
            components=("x", "y"),
            component_taus=(1.0, 1.0),
            pressure_dof=2,
            reference_box=cp.eye(3) * 10.0,
            reference_volume=cp.asarray(1000.0),
            reference_target_stress=cp.diag(cp.asarray([1.0, -1.0, 0.0])),
            reference_hydrostatic_pressure=0.0,
            reference_deviatoric_sigma=cp.diag(
                cp.asarray([10.0, -10.0, 0.0])
            ),
        )
        mock_state.register_extension(extension)

        copied = mock_state.copy().get_extension(
            "mttk_barostat",
            required=True,
        )

        assert cp.array_equal(copied.reference_box, extension.reference_box)
        assert copied.reference_box is not extension.reference_box
        assert cp.array_equal(
            copied.reference_target_stress,
            extension.reference_target_stress,
        )


class TestThermostatExtension:
    def test_energy_uses_particle_dof_after_constraints(self, mock_state):
        extension = NHThermostatExtension(
            Q=cp.ones(2),
            eta=cp.asarray([1.0, 0.0]),
            p_eta=cp.zeros(2),
        )
        context = SimulationContext(
            target_temp=300.0,
            constraints=[RemoveCOMMomentum()],
        ).resolve(step=0, time=0.0)

        energy = extension.get_thermostat_energy(mock_state, context)

        expected = (3 * mock_state.n_global - 3) * Constants.kB * 300.0
        assert energy == pytest.approx(expected)


class TestStateAtomsConversion:
    """Test conversion between State and ASE Atoms."""

    def test_to_atoms_converts_cupy_metadata_for_ase(self, mock_state):
        """Test that CuPy-backed atomic numbers and PBC convert to ASE values."""
        atoms = mock_state.to_atoms()

        assert atoms.get_atomic_numbers().tolist() == [18, 18, 18]
        assert atoms.get_pbc().tolist() == [True, True, True]


class TestConfigureSameAs:
    """Test configuration comparison method.
    测试配置比较方法。
    """

    def test_identical_states_match(self, mock_state):
        """Test that identical states match.
        测试相同的状态匹配。
        """
        assert mock_state.configure_same_as(mock_state)

    def test_different_atom_counts_dont_match(self, mock_state):
        """Test that states with different atom counts don't match.
        测试原子数不同的状态不匹配。
        """
        array_module = cp
        state2 = State(
            r=array_module.array([[0.0, 0.0, 0.0]], dtype=float),
            p=array_module.zeros((1, 3), dtype=float),
            m=array_module.array([1.0], dtype=float),
            box=array_module.eye(3, dtype=float) * 10,
            atomic_number=array_module.array([18], dtype=int),
            pbc=array_module.array([True, True, True])
        )
        assert not mock_state.configure_same_as(state2)

    def test_different_positions_dont_match(self, mock_state):
        """Test that states with different positions don't match.
        测试具有不同位置的状态不匹配。
        """
        array_module = cp
        state_copy = mock_state.copy()
        state_copy.local.r[0, 0] += 1.0
        assert not mock_state.configure_same_as(state_copy)

    def test_different_atomic_numbers_dont_match(self, mock_state):
        """Test that species changes invalidate the force configuration."""
        state_copy = mock_state.copy()
        state_copy.local.atomic_number[0] = 29

        assert not mock_state.configure_same_as(state_copy)

    def test_different_pbc_dont_match(self, mock_state):
        """Test that PBC changes invalidate the force configuration."""
        state_copy = mock_state.copy()
        state_copy.pbc[0] = False

        assert not mock_state.configure_same_as(state_copy)


class TestKineticVirial:
    """Test kinetic virial tensor calculations.
    测试动能维里张量计算。
    """

    def test_kinetic_virial_shape(self, mock_state_with_momentum):
        """Test that kinetic virial is 3x3.
        测试动能维里是 3x3。
        """
        virial = mock_state_with_momentum.kinetic_virial
        assert virial.shape == (3, 3)

    def test_kinetic_virial_zero_for_zero_momentum(self, mock_state):
        """Test that kinetic virial is zero for zero momentum.
        测试零动量时动能维里为零。
        """
        array_module = cp
        virial = mock_state.kinetic_virial
        assert array_module.allclose(virial, array_module.zeros((3, 3)))
