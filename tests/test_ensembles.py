"""Ensemble integration tests.
系综积分测试。

Tests verify ensemble structure, operator composition, and integration steps
for various thermodynamic ensembles.
"""

import importlib

import pytest
import cupy as cp

from pydyn.ensembles.verlet import VelocityVerlet
from pydyn.ensembles.base import PositionOp, MomentumOp, Ensemble
from pydyn.ensembles.barostat import BarostatConfig
from pydyn.ensembles.nhc import (
    MTTKNPTBarostatOp,
    NoseHooverChainThermostatOp,
)
from pydyn.ensembles.nvt import NVTNoseHoover
from pydyn.ensembles.npt import (
    BoxMomentumOp,
    BoxOp,
    MTTKNPT,
)
from pydyn.ensembles.spin import SIBSpinOp, SpinLLG
from pydyn.ensembles.spin_npt import SpinMTTKNPT
from pydyn.state import SpinExtension, State
from pydyn.constants import Constants
from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext, TargetStress
from pydyn.context import pressure_from_eVA3
from pydyn.schedules import LinearRamp
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, SPIN_TORQUES, VIRIAL
from pydyn.simulation import Simulation


class MockForceModel(ForceModel):
    """Mock force model for testing.
    用于测试的模拟力模型。
    """
    implemented_properties = [FORCES, VIRIAL, POTENTIAL_ENERGY]

    def compute(self, state, context, properties=None):
        """Return small dummy forces.
        返回小的虚拟力。
        """
        array_module = cp
        # Small constant force for testing
        # 小的恒定力用于测试
        self.results[FORCES] = array_module.ones_like(state.r) * 0.001
        self.results[POTENTIAL_ENERGY] = array_module.asarray(0.0)
        self.results[VIRIAL] = array_module.zeros((3, 3), dtype=float)
        self.state = state.copy()


class FixedVirialModel(ForceModel):
    implemented_properties = [VIRIAL]

    def __init__(self, virial):
        super().__init__()
        self.virial = cp.asarray(virial, dtype=float)

    def compute(self, state, context, properties=None):
        self.results[VIRIAL] = self.virial.copy()
        self.state = state.copy()


class CoupledSpinLatticeModel(ForceModel):
    """Deterministic force/torque provider for coupled integrator tests."""

    implemented_properties = [FORCES, POTENTIAL_ENERGY, SPIN_TORQUES]

    def compute(self, state, context, properties=None):
        self.results[FORCES] = cp.ones_like(state.r) * 0.001
        self.results[POTENTIAL_ENERGY] = cp.asarray(0.0)
        self.results[SPIN_TORQUES] = cp.tile(
            cp.asarray([0.0, 1.0, 0.0]),
            (state.N, 1),
        )
        self.state = state.copy()


def force_evaluator(model):
    return ForceEvaluator.from_model(model)


def resolved_conditions(temp=300.0, stress=None, constraints=()):
    context = SimulationContext(
        target_temp=temp,
        target_stress=(
            TargetStress.constant(stress, unit="eV/A^3")
            if stress is not None
            else None
        ),
        constraints=list(constraints),
    )
    return context.resolve(step=0, time=0.0)


def extend_barostat(state, conditions, config):
    MTTKNPTBarostatOp(config).extend_state(state, conditions)
    return state.get_extension("mttk_barostat", required=True)


def _strain_generator(component):
    tensor = cp.zeros((3, 3), dtype=float)
    i, j = {
        "x": (0, 0),
        "y": (1, 1),
        "z": (2, 2),
        "xy": (0, 1),
        "xz": (0, 2),
        "yz": (1, 2),
    }[component]
    if i == j:
        tensor[i, i] = 1.0
    else:
        tensor[i, j] = 0.5
        tensor[j, i] = 0.5
    return tensor


def _strained_box(box, component, amount):
    generator = _strain_generator(component) * amount
    eigvals, eigvecs = cp.linalg.eigh(generator)
    exponential = (eigvecs * cp.exp(eigvals)[None, :]) @ eigvecs.T
    return box @ exponential


def test_static_external_work_decomposes_xy_nonhydrostatic_target(mock_state):
    from pydyn.ensembles.barostat_work import build_static_external_work

    work = build_static_external_work(
        mock_state.box,
        {"x": 1.0, "y": -0.5},
        ("x", "y"),
    )

    assert work.hydrostatic_pressure == pytest.approx(0.25)
    assert cp.allclose(
        work.target_stress,
        cp.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, -0.5, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ),
    )


@pytest.mark.parametrize("component", ["x", "y", "xy"])
def test_external_work_gradient_matches_finite_difference(mock_state, component):
    from pydyn.ensembles.barostat_work import (
        build_static_external_work,
        external_work_energy,
        external_work_gradient_tensor,
    )

    work = build_static_external_work(
        mock_state.box,
        {"x": 1.0, "y": -0.5, "xy": 0.2},
        ("x", "y", "xy"),
    )
    eps = 1e-6
    plus = external_work_energy(
        work,
        _strained_box(mock_state.box, component, eps),
    )
    minus = external_work_energy(
        work,
        _strained_box(mock_state.box, component, -eps),
    )
    finite_difference = (plus - minus) / (2 * eps)
    gradient = external_work_gradient_tensor(work, mock_state.box)
    expected = BarostatConfig(("x", "y", "xy"), "none", 1.0).component_values(
        gradient
    )[component]

    assert float(finite_difference) == pytest.approx(float(expected), rel=1e-6)


def test_existing_static_barostat_rejects_changed_target(mock_state):
    config = BarostatConfig(("x", "y"), "none", p_tau=1.0)
    extend_barostat(
        mock_state,
        resolved_conditions(stress={"x": 1.0, "y": -1.0}),
        config,
    )

    with pytest.raises(ValueError, match="static target stress"):
        MTTKNPTBarostatOp(config).extend_state(
            mock_state,
            resolved_conditions(stress={"x": 2.0, "y": -1.0}),
        )


class TestBarostatConfig:
    @pytest.mark.parametrize(
        "components,couple,pressure_dof",
        [
            (("x", "y", "z"), "xyz", 1),
            (("x", "y", "z"), "none", 3),
            (("x", "y"), "xy", 2),
            (("x",), "none", 1),
            (("x", "y", "z", "xy", "xz", "yz"), "none", 6),
        ],
    )
    def test_pressure_dof_matches_lammps_semantics(
        self,
        components,
        couple,
        pressure_dof,
    ):
        config = BarostatConfig(
            components=components,
            couple=couple,
            p_tau=1.0,
        )

        assert config.pressure_dof == pressure_dof

    def test_coupling_requires_active_members(self):
        with pytest.raises(ValueError, match="requires active components"):
            BarostatConfig(components=("x",), couple="xy", p_tau=1.0)

    def test_component_specific_damping_requires_equal_coupled_values(self):
        with pytest.raises(ValueError, match="same p_tau"):
            BarostatConfig(
                components=("x", "y"),
                couple="xy",
                p_tau={"x": 1.0, "y": 2.0},
            )

    def test_shortcuts_expand_to_lammps_component_sets(self):
        assert BarostatConfig.iso(1.0) == BarostatConfig(
            ("x", "y", "z"),
            "xyz",
            1.0,
        )
        assert BarostatConfig.aniso(1.0).components == ("x", "y", "z")
        assert BarostatConfig.tri(1.0).components == (
            "x",
            "y",
            "z",
            "xy",
            "xz",
            "yz",
        )

    def test_validation_rejects_missing_target_and_nonperiodic_direction(
        self,
        mock_state,
    ):
        config = BarostatConfig(("x", "z"), "none", p_tau=1.0)
        mock_state.pbc[2] = False

        with pytest.raises(ValueError, match="target.*z"):
            config.validate(
                mock_state,
                resolved_conditions(stress={"x": 0.0}),
            )

        with pytest.raises(ValueError, match="periodic.*z"):
            config.validate(
                mock_state,
                resolved_conditions(stress={"x": 0.0, "z": 0.0}),
            )

    def test_validation_rejects_different_coupled_schedules(self, mock_state):
        context = SimulationContext(
            target_temp=300.0,
            target_stress=TargetStress(
                {
                    "x": LinearRamp(0.0, 1.0, 0.0, 1.0),
                    "y": LinearRamp(0.0, 2.0, 0.0, 1.0),
                },
                unit="GPa",
            ),
        )
        config = BarostatConfig(("x", "y"), "xy", 1.0)

        with pytest.raises(ValueError, match="identical target schedules"):
            config.validate_specification(context)


class TestThermostatAndBarostatDof:
    def test_barostat_extension_uses_active_component_masses(self, mock_state):
        config = BarostatConfig(
            components=("x", "y"),
            couple="xy",
            p_tau={"x": 2.0, "y": 2.0},
        )
        conditions = resolved_conditions(stress={"x": 0.0, "y": 0.0})

        MTTKNPTBarostatOp(config).extend_state(mock_state, conditions)

        extension = mock_state.get_extension("mttk_barostat", required=True)
        kT = Constants.kB * 300.0
        assert extension.components == ("x", "y")
        assert extension.pressure_dof == 2
        assert cp.allclose(
            extension.W,
            cp.full(2, (mock_state.N + 1) * kT * 4.0),
        )
        assert float(extension.R[0]) == pytest.approx(kT * 4.0)

    def test_barostat_chain_mass_uses_fastest_active_damping(self, mock_state):
        config = BarostatConfig(
            components=("x", "z"),
            couple="none",
            p_tau={"x": 2.0, "z": 0.5},
        )
        conditions = resolved_conditions(stress={"x": 0.0, "z": 0.0})

        MTTKNPTBarostatOp(config).extend_state(mock_state, conditions)

        extension = mock_state.get_extension("mttk_barostat", required=True)
        assert float(extension.R[0]) == pytest.approx(
            Constants.kB * 300.0 * 0.5**2
        )

    def test_atomic_thermostat_dof_accounts_for_constraints(self, mock_state):
        conditions = resolved_conditions(
            constraints=(RemoveCOMMomentum(),),
        )

        NoseHooverChainThermostatOp(0.1).extend_state(mock_state, conditions)

        extension = mock_state.get_extension("nh_thermostat", required=True)
        assert float(extension.Q[0]) == pytest.approx(
            (3 * mock_state.N - 3)
            * Constants.kB
            * 300.0
            * 0.1**2
        )

    def test_existing_thermostat_extension_can_be_reused_for_same_configuration(
        self,
        mock_state,
    ):
        conditions = resolved_conditions()
        op = NoseHooverChainThermostatOp(0.1, tchain=3)

        op.extend_state(mock_state, conditions)
        extension = mock_state.get_extension("nh_thermostat", required=True)
        op.extend_state(mock_state, conditions)

        assert mock_state.get_extension("nh_thermostat", required=True) is extension

    @pytest.mark.parametrize(
        "second_op,second_conditions",
        [
            (NoseHooverChainThermostatOp(0.2, tchain=3), resolved_conditions()),
            (NoseHooverChainThermostatOp(0.1, tchain=4), resolved_conditions()),
            (NoseHooverChainThermostatOp(0.1, tchain=3), resolved_conditions(temp=500.0)),
            (
                NoseHooverChainThermostatOp(0.1, tchain=3),
                resolved_conditions(constraints=(RemoveCOMMomentum(),)),
            ),
        ],
    )
    def test_existing_thermostat_extension_must_match_configuration(
        self,
        mock_state,
        second_op,
        second_conditions,
    ):
        NoseHooverChainThermostatOp(0.1, tchain=3).extend_state(
            mock_state,
            resolved_conditions(),
        )

        with pytest.raises(ValueError, match="thermostat extension"):
            second_op.extend_state(mock_state, second_conditions)

    @pytest.mark.parametrize(
        "second",
        [
            BarostatConfig(("x", "y"), "none", p_tau=1.0),
            BarostatConfig(("x",), "none", p_tau=2.0),
        ],
    )
    def test_existing_barostat_extension_must_match_configuration(
        self,
        mock_state,
        second,
    ):
        first = BarostatConfig(("x",), "none", p_tau=1.0)
        MTTKNPTBarostatOp(first).extend_state(
            mock_state,
            resolved_conditions(stress={"x": 0.0}),
        )

        with pytest.raises(ValueError, match="does not match"):
            MTTKNPTBarostatOp(second).extend_state(
                mock_state,
                resolved_conditions(
                    stress={name: 0.0 for name in second.components}
                ),
            )


class TestDirectionalNptOperators:
    def test_x_only_box_update_keeps_y_and_z_columns_fixed(self, mock_state):
        config = BarostatConfig(("x",), "none", p_tau=1.0)
        conditions = resolved_conditions(stress={"x": 0.0})
        extension = extend_barostat(mock_state, conditions, config)
        extension.box_p[0] = 0.25 * extension.W[0]
        before = mock_state.box.copy()

        BoxOp(config).apply(mock_state, conditions, dt=0.1)

        assert not cp.array_equal(mock_state.box[:, 0], before[:, 0])
        assert cp.array_equal(mock_state.box[:, 1:], before[:, 1:])

    def test_xy_coupling_uses_average_drive_and_ignores_z(self, mock_state):
        config = BarostatConfig(("x", "y"), "xy", p_tau=1.0)
        conditions = resolved_conditions(stress={"x": 0.0, "y": 0.0})
        extension = extend_barostat(mock_state, conditions, config)
        evaluator = force_evaluator(
            FixedVirialModel(cp.diag(cp.asarray([6.0, 2.0, 99.0])))
        )

        BoxMomentumOp(evaluator, config).apply(
            mock_state,
            conditions,
            dt=0.01,
        )

        assert float(extension.box_p[0]) == pytest.approx(0.04)
        assert float(extension.box_p[1]) == pytest.approx(0.04)

    def test_partial_normal_control_uses_active_mtk_count(self, mock_state):
        config = BarostatConfig(("x", "y"), "none", p_tau=1.0)
        conditions = resolved_conditions(stress={"x": 0.0, "y": 0.0})
        extension = extend_barostat(mock_state, conditions, config)
        mock_state.p[:] = 0.0
        mock_state.p[0] = cp.asarray([1.0, 2.0, 3.0])
        kinetic = mock_state.kinetic_virial.copy()
        correction = (
            kinetic[0, 0] + kinetic[1, 1]
        ) / (2 * mock_state.N)
        evaluator = force_evaluator(FixedVirialModel(cp.zeros((3, 3))))

        BoxMomentumOp(evaluator, config).apply(
            mock_state,
            conditions,
            dt=0.01,
        )

        assert float(extension.box_p[0]) == pytest.approx(
            float(0.01 * (kinetic[0, 0] + correction))
        )
        assert float(extension.box_p[1]) == pytest.approx(
            float(0.01 * (kinetic[1, 1] + correction))
        )

    def test_box_momentum_uses_static_external_work_gradient(self, mock_state):
        config = BarostatConfig(("x", "y"), "none", p_tau=1.0)
        conditions = resolved_conditions(stress={"x": 1.0, "y": -0.5})
        extension = extend_barostat(mock_state, conditions, config)
        mock_state.p[:] = 0.0
        mock_state.box[0, 0] = 11.0
        evaluator = force_evaluator(FixedVirialModel(cp.zeros((3, 3))))

        BoxMomentumOp(evaluator, config).apply(
            mock_state,
            conditions,
            dt=0.01,
        )

        assert float(extension.box_p[0]) == pytest.approx(-11.825)
        assert float(extension.box_p[1]) == pytest.approx(4.75)

    def test_xy_shear_changes_shape_without_changing_volume(self, mock_state):
        config = BarostatConfig(("xy",), "none", p_tau=1.0)
        conditions = resolved_conditions(stress={"xy": 0.0})
        extension = extend_barostat(mock_state, conditions, config)
        extension.box_p[0] = 0.1 * extension.W[0]
        volume_before = float(mock_state.volume)

        BoxOp(config).apply(mock_state, conditions, dt=1e-3)

        assert float(mock_state.box[0, 1]) != 0.0
        assert float(mock_state.volume) == pytest.approx(
            volume_before,
            rel=1e-10,
        )


class TestOperatorMetadata:
    """Test operator metadata aggregation and validation.
    测试操作符元数据聚合和验证。
    """

    def test_velocity_verlet_metadata(self):
        """Velocity Verlet declares force needs and modified coordinates.
        Velocity Verlet 声明力需求和修改的坐标。
        """
        ensemble = VelocityVerlet(force_evaluator(MockForceModel()))

        assert ensemble.required_properties == (FORCES,)
        assert ensemble.required_extensions == ()
        assert ensemble.modifies == ("p", "r")

    def test_npt_metadata_aggregates_unique_requirements(self):
        """MTTK-NPT metadata deduplicates properties and extensions.
        MTTK-NPT 元数据去重 property 和 extension 需求。
        """
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig.iso(1.0),
            force_evaluator=force_evaluator(MockForceModel()),
        )

        assert ensemble.required_properties == (VIRIAL, FORCES)
        assert ensemble.required_extensions == ("mttk_barostat", "nh_thermostat")
        assert ensemble.modifies == (
            "mttk_barostat",
            "p",
            "nh_thermostat",
            "mttk_barostat.box_p",
            "r",
            "box",
        )

    def test_spin_metadata_requires_spin_extension(self):
        """Spin LLG declares spin torque and spin extension requirements.
        Spin LLG 声明自旋力矩和 spin extension 需求。
        """
        ensemble = SpinLLG(force_evaluator(MockForceModel()))

        assert ensemble.required_properties == (SPIN_TORQUES,)
        assert ensemble.required_extensions == ("spin",)
        assert ensemble.modifies == ("spin.vector",)

    def test_validate_state_reports_missing_extensions(self, mock_state):
        """State validation reports missing operator extensions.
        state 验证会报告缺失的操作符 extension。
        """
        ensemble = SpinLLG(force_evaluator(MockForceModel()))

        with pytest.raises(ValueError, match="Missing required state extensions"):
            ensemble.validate_state(mock_state)


class TestVelocityVerletStructure:
    """Test Velocity Verlet ensemble structure.
    测试 Velocity Verlet 系综结构。
    """

    def test_op_list_structure(self):
        """Test that op_list has correct structure.
        测试 op_list 具有正确的结构。

        Should be: [(MomentumOp, 0.5), (PositionOp, 1.0), (MomentumOp, 0.5)]
        / 应该是：[(MomentumOp, 0.5), (PositionOp, 1.0), (MomentumOp, 0.5)]
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        assert hasattr(ensemble, 'op_list')
        assert len(ensemble.op_list) == 3

        # Check structure: (operator, timestep_fraction) tuples
        # 检查结构：(operator, timestep_fraction) 元组
        for item in ensemble.op_list:
            assert isinstance(item, tuple)
            assert len(item) == 2

    def test_op_list_operators(self):
        """Test that op_list contains correct operator types.
        测试 op_list 包含正确的操作符类型。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        op0, ts0 = ensemble.op_list[0]
        op1, ts1 = ensemble.op_list[1]
        op2, ts2 = ensemble.op_list[2]

        assert isinstance(op0, MomentumOp)
        assert isinstance(op1, PositionOp)
        assert isinstance(op2, MomentumOp)

    def test_op_list_timesteps(self):
        """Test that op_list has correct timestep fractions.
        测试 op_list 具有正确的时间步分数。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        timesteps = [ts for _, ts in ensemble.op_list]
        expected = [0.5, 1.0, 0.5]

        assert timesteps == expected

    def test_force_evaluator_stored(self):
        """Test that force evaluator is accessible in operators.
        测试力评估器在操作符中是可访问的。
        """
        force_model = MockForceModel()
        evaluator = force_evaluator(force_model)
        ensemble = VelocityVerlet(evaluator)

        momentum_ops = [op for op, _ in ensemble.op_list if isinstance(op, MomentumOp)]
        assert len(momentum_ops) == 2

        for op in momentum_ops:
            assert op.force_evaluator is evaluator


class TestEnsembleStep:
    """Test ensemble stepping.
    测试系综步进。
    """

    def test_step_runs_without_error(self, mock_state, mock_context):
        """Test that step() runs without raising exceptions.
        测试 step() 运行不会抛出异常。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        # Should not raise
        # 不应该抛出
        ensemble.step(mock_state, mock_context, dt=0.001)

    def test_step_with_no_constraints(self, mock_state, mock_context):
        """Test step with empty constraint list.
        测试没有约束列表的步。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        array_module = cp
        r_before = mock_state.r.copy()

        ensemble.step(mock_state, mock_context, dt=0.001)

        # Position should have changed (at least first position update)
        # 位置应该改变（至少第一次位置更新）
        assert not array_module.allclose(mock_state.r, r_before, atol=1e-10)

    def test_step_modifies_state(self, mock_state_with_momentum, mock_context):
        """Test that step modifies state.
        测试步修改状态。
        """
        state = mock_state_with_momentum
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        array_module = cp
        p_before = state.p.copy()

        ensemble.step(state, mock_context, dt=0.001)

        # Momentum should have changed due to forces
        # 动量应该因为力而改变
        assert not array_module.allclose(state.p, p_before, atol=1e-10)

    def test_step_respects_constraints(self, mock_state, mock_context):
        """Test that constraints are applied after step.
        测试约束在步之后应用。
        """
        from pydyn.constraints import RemoveCOMMomentum

        state = mock_state
        context = SimulationContext(
            target_temp=300.0,
            constraints=[RemoveCOMMomentum()]
        )

        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        # Apply initial momentum
        # 应用初始动量
        array_module = cp
        state.p[:] = array_module.array([
            [0.1, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ], dtype=float)

        ensemble.step(state, context, dt=0.001)

        # After step with RemoveCOMMomentum constraint, total momentum should be zero
        # 应用 RemoveCOMMomentum 约束的步后，总动量应该为零
        total_p = array_module.sum(state.p, axis=0)
        assert array_module.allclose(total_p, array_module.zeros(3), atol=1e-10)


class TestNVTNoseHoover:
    """Test Nose-Hoover NVT integration.
    测试 Nose-Hoover NVT 积分。
    """

    def test_step_runs_after_thermostat_extension(self, mock_state_with_momentum, mock_context):
        """Test that NVT-NHC can step after registering thermostat variables.
        测试注册恒温器变量后 NVT-NHC 可以步进。
        """
        state = mock_state_with_momentum
        force_model = MockForceModel()
        ensemble = NVTNoseHoover(t_tau=0.1, force_evaluator=force_evaluator(force_model))

        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(state, mock_context)

        assert state.has_extension("nh_thermostat")
        ensemble.step(state, mock_context, dt=0.001)

    def test_conserved_energy_uses_registered_thermostat(self, mock_state_with_momentum, mock_context):
        """Test that NVT-NHC conserved energy reads registered thermostat state.
        测试 NVT-NHC 守恒能量读取已注册的恒温器状态。
        """
        state = mock_state_with_momentum
        force_model = MockForceModel()
        ensemble = NVTNoseHoover(t_tau=0.1, force_evaluator=force_evaluator(force_model))

        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(state, mock_context)

        assert bool(cp.isfinite(ensemble.get_conserved_energy(state, mock_context)))

    def test_conserved_energy_uses_particle_dof_after_constraints(
        self,
        mock_state,
    ):
        context = resolved_conditions(
            constraints=(RemoveCOMMomentum(),),
        )
        ensemble = NVTNoseHoover(
            t_tau=0.1,
            force_evaluator=force_evaluator(MockForceModel()),
        )
        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(mock_state, context)
        thermostat = mock_state.get_extension("nh_thermostat", required=True)
        thermostat.eta[:] = 0.0
        thermostat.eta[0] = 1.0
        thermostat.p_eta[:] = 0.0

        energy = ensemble.get_conserved_energy(mock_state, context)

        expected = (3 * mock_state.N - 3) * Constants.kB * 300.0
        assert energy == pytest.approx(expected)


class TestSpinNVTNoseHoover:
    def test_uses_symmetric_spin_lattice_splitting(self):
        module = importlib.import_module("pydyn.ensembles.spin_nvt")
        ensemble = module.SpinNVTNoseHoover(
            t_tau=0.1,
            force_evaluator=force_evaluator(CoupledSpinLatticeModel()),
        )

        assert [
            (type(operator), fraction)
            for operator, fraction in ensemble.op_list
        ] == [
            (NoseHooverChainThermostatOp, 0.5),
            (MomentumOp, 0.5),
            (SIBSpinOp, 0.5),
            (PositionOp, 1.0),
            (SIBSpinOp, 0.5),
            (MomentumOp, 0.5),
            (NoseHooverChainThermostatOp, 0.5),
        ]

    def test_declares_coupled_force_and_state_requirements(self):
        module = importlib.import_module("pydyn.ensembles.spin_nvt")
        ensemble = module.SpinNVTNoseHoover(
            t_tau=0.1,
            force_evaluator=force_evaluator(CoupledSpinLatticeModel()),
        )

        assert ensemble.required_properties == (FORCES, SPIN_TORQUES)
        assert ensemble.required_extensions == ("nh_thermostat", "spin")
        assert set(ensemble.modifies) == {"r", "p", "spin.vector", "nh_thermostat"}

    def test_step_advances_atomic_and_spin_degrees_of_freedom(
        self,
        mock_state_with_momentum,
        mock_context,
    ):
        module = importlib.import_module("pydyn.ensembles.spin_nvt")
        state = mock_state_with_momentum
        state.register_extension(
            SpinExtension(cp.tile(cp.asarray([1.0, 0.0, 0.0]), (state.N, 1)))
        )
        ensemble = module.SpinNVTNoseHoover(
            t_tau=0.1,
            alpha_t=0.0,
            force_evaluator=force_evaluator(CoupledSpinLatticeModel()),
        )
        sim = Simulation(
            state=state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
        )
        r_before = state.r.copy()
        p_before = state.p.copy()
        spin_before = state.spin.vector.copy()

        sim.step()

        assert state.has_extension("nh_thermostat")
        assert not cp.allclose(state.r, r_before)
        assert not cp.allclose(state.p, p_before)
        assert not cp.allclose(state.spin.vector, spin_before)
        assert cp.allclose(cp.linalg.norm(state.spin.vector, axis=1), 1.0)


class TestMTTKNPT:
    """Test MTTK NPT integration.
    测试 MTTK NPT 积分。
    """

    def test_step_runs_after_thermostat_and_barostat_extension(
        self, mock_state_with_momentum
    ):
        """Test that MTTK-NPT can step after registering extension variables.
        测试注册扩展变量后 MTTK-NPT 可以步进。
        """
        state = mock_state_with_momentum
        context = resolved_conditions(
            stress={"x": 0.0, "y": 0.0, "z": 0.0}
        )
        force_model = MockForceModel()
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig.iso(1.0),
            force_evaluator=force_evaluator(force_model),
        )

        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(state, context)

        assert state.has_extension("nh_thermostat")
        assert state.has_extension("mttk_barostat")
        ensemble.step(state, context, dt=0.001)

    def test_conserved_energy_uses_registered_extensions(
        self, mock_state_with_momentum
    ):
        """Test that MTTK-NPT conserved energy reads registered extensions.
        测试 MTTK-NPT 守恒能量读取已注册的扩展。
        """
        state = mock_state_with_momentum
        context = resolved_conditions(
            stress={"x": 0.0, "y": 0.0, "z": 0.0}
        )
        force_model = MockForceModel()
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig.iso(1.0),
            force_evaluator=force_evaluator(force_model),
        )

        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(state, context)

        assert bool(cp.isfinite(ensemble.get_conserved_energy(state, context)))

    def test_conserved_energy_available_for_static_xy_nonhydrostatic(
        self,
        mock_state_with_momentum,
    ):
        context = resolved_conditions(stress={"x": 1.0, "y": -0.5})
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig(("x", "y"), "none", 1.0),
            force_evaluator=force_evaluator(MockForceModel()),
        )
        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(mock_state_with_momentum, context)

        energy = ensemble.get_conserved_energy(mock_state_with_momentum, context)

        assert energy is not None
        assert bool(cp.isfinite(energy))

    def test_conserved_energy_is_unavailable_for_scheduled_pressure(
        self,
        mock_state_with_momentum,
    ):
        ramp = LinearRamp(0.0, 1.0, 0.0, 1.0)
        context = SimulationContext(
            target_temp=300.0,
            target_stress=TargetStress(
                {"x": ramp, "y": ramp, "z": ramp},
                unit="GPa",
            ),
        ).resolve(step=0, time=0.0)
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig.iso(1.0),
            force_evaluator=force_evaluator(MockForceModel()),
        )
        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(mock_state_with_momentum, context)

        assert (
            ensemble.get_conserved_energy(mock_state_with_momentum, context)
            is None
        )

    def test_get_stress_reports_full_tensor_in_requested_unit(self, mock_state):
        mock_state.p[:] = 0.0
        virial = cp.diag(cp.asarray([1.0, 2.0, 3.0]))
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig.iso(1.0),
            force_evaluator=force_evaluator(FixedVirialModel(virial)),
        )
        context = resolved_conditions(
            stress={"x": 0.0, "y": 0.0, "z": 0.0}
        )

        stress = ensemble.get_stress(mock_state, context, unit="GPa")

        factor = pressure_from_eVA3(1.0, "GPa")
        expected = virial / mock_state.volume * factor
        assert cp.allclose(stress, expected)
        assert ensemble.get_pressure(mock_state, context) == pytest.approx(
            float(cp.trace(expected) / 3)
        )


class TestSpinMTTKNPT:
    def test_get_stress_uses_same_tensor_convention_as_atomic_npt(
        self,
        mock_state,
    ):
        mock_state.p[:] = 0.0
        virial = cp.diag(cp.asarray([3.0, 2.0, 1.0]))
        ensemble = SpinMTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig(("x", "y"), "xy", 1.0),
            force_evaluator=force_evaluator(FixedVirialModel(virial)),
        )
        context = resolved_conditions(stress={"x": 0.0, "y": 0.0})

        stress = ensemble.get_stress(mock_state, context, unit="GPa")

        expected = (
            virial
            / mock_state.volume
            * pressure_from_eVA3(1.0, "GPa")
        )
        assert cp.allclose(stress, expected)


class TestPositionOperator:
    """Test PositionOp operator.
    测试 PositionOp 操作符。
    """

    def test_position_update(self, mock_state_with_momentum):
        """Test that position is updated correctly.
        测试位置正确更新。

        r' = r + dt * (p / m)
        / r' = r + dt * (p / m)
        """
        state = mock_state_with_momentum
        array_module = cp

        r_before = state.r.copy()
        p = state.p
        m = state.m

        op = PositionOp()
        op.apply(state, None, dt=0.001)

        # Check first position update: r' = r + dt * p / m
        # 检查第一个位置更新：r' = r + dt * p / m
        expected_r = r_before + 0.001 * p / m[:, None]
        assert array_module.allclose(state.r, expected_r, atol=1e-10)

    def test_position_zero_momentum(self, mock_state):
        """Test that zero momentum gives no position change.
        测试零动量不改变位置。
        """
        state = mock_state
        array_module = cp

        r_before = state.r.copy()

        op = PositionOp()
        op.apply(state, None, dt=0.001)

        # Position should be unchanged
        # 位置应该不变
        assert array_module.allclose(state.r, r_before)


class TestMomentumOperator:
    """Test MomentumOp operator.
    测试 MomentumOp 操作符。
    """

    def test_momentum_update(self, mock_state):
        """Test that momentum is updated from forces.
        测试动量从力更新。

        p' = p + dt * F * e_to_mv2
        / p' = p + dt * F * e_to_mv2
        """
        from pydyn.constants import Constants

        state = mock_state
        array_module = cp

        # Set specific initial momentum
        # 设置特定的初始动量
        state.p[:] = array_module.array([
            [0.01, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ], dtype=float)

        p_before = state.p.copy()

        force_model = MockForceModel()
        op = MomentumOp(force_evaluator(force_model))

        dt = 0.001
        op.apply(state, None, dt=dt)

        # Forces from MockForceModel are 0.001 N everywhere
        # 来自 MockForceModel 的力在各处都是 0.001 N
        # p' = p + dt * F * e_to_mv2
        expected_dp = dt * 0.001 * Constants.e_to_mv2
        expected_p = p_before + expected_dp

        assert array_module.allclose(state.p, expected_p, atol=1e-10)

    def test_momentum_zero_force(self, mock_state):
        """Test that zero force gives no momentum change.
        测试零力不改变动量。
        """
        class ZeroForceModel(ForceModel):
            def compute(self, state, context, properties=None):
                array_module = cp
                self.results[FORCES] = array_module.zeros_like(state.r)
                self.state = state.copy()

        state = mock_state
        array_module = cp

        state.p[:] = array_module.array([
            [0.01, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ], dtype=float)

        p_before = state.p.copy()

        force_model = ZeroForceModel()
        op = MomentumOp(force_evaluator(force_model))
        op.apply(state, None, dt=0.001)

        # Momentum should be unchanged
        # 动量应该不变
        assert array_module.allclose(state.p, p_before)


class TestEnsembleConservedEnergy:
    """Test ensemble conserved energy methods.
    测试系综守恒能量方法。
    """

    def test_get_conserved_energy_default_none(self):
        """Test that default ensemble returns None for conserved energy.
        测试默认系综对守恒能量返回 None。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        energy = ensemble.get_conserved_energy(None, None)
        assert energy is None

    def test_get_pressure_default_none(self):
        """Test that default ensemble returns None for pressure.
        测试默认系综对压力返回 None。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        pressure = ensemble.get_pressure(None, None)
        assert pressure is None
