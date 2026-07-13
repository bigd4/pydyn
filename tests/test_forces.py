"""Force model tests.
力模型测试。

Tests verify force model interface, result caching, and compute behavior.
"""

import pytest
import cupy as cp

from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry
from pydyn.forces import properties
from pydyn.forces.heisenberg_force import HeisenbergForceModel
from pydyn.forces.properties import (
    FORCES,
    MAGNETIC_ENERGY,
    POTENTIAL_ENERGY,
    SPIN_TORQUES,
    VIRIAL,
)
from pydyn.ensembles.base import MomentumOp
from pydyn.neighbors.small_cell_neighbor import SmallCellNeighborList
from pydyn.state import State, SpinExtension
from pydyn.context import SimulationContext


class SimpleForceModel(ForceModel):
    """Simple test force model.
    简单的测试力模型。
    """
    implemented_properties = [FORCES, POTENTIAL_ENERGY]

    def compute(self, state, context, properties=None):
        """Return dummy forces and energy.
        返回虚拟力和能量。
        """
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return
        array_module = cp
        if FORCES in properties:
            self.results[FORCES] = array_module.ones_like(state.r) * 0.1
        if POTENTIAL_ENERGY in properties:
            self.results[POTENTIAL_ENERGY] = 10.0


class PropertyForceModel(ForceModel):
    """Force model returning explicitly configured properties."""

    def __init__(self, outputs):
        super().__init__()
        self.outputs = outputs
        self.calls = []

    def compute(self, state, context, properties=None):
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return
        self.calls.append(list(properties) if properties is not None else None)
        for prop in properties:
            self.results[prop] = self.outputs[prop](state)


class IncompleteForceModel(ForceModel):
    """Force model that intentionally omits selected result keys."""

    implemented_properties = [FORCES, VIRIAL]

    def compute(self, state, context, properties=None):
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return
        if FORCES in properties:
            self.results[FORCES] = cp.ones_like(state.r)


class TestForceProperties:
    """Test canonical force property names."""

    def test_canonical_property_names(self):
        assert properties.FORCES == "forces"
        assert properties.VIRIAL == "virial"
        assert properties.POTENTIAL_ENERGY == "potential_energy"
        assert properties.SPIN_TORQUES == "spin_torques"
        assert properties.MAGNETIC_ENERGY == "magnetic_energy"
        assert not hasattr(properties, "ENERGY")

    def test_property_groups_are_complete(self):
        assert properties.DYNAMIC_PROPERTIES == (
            properties.FORCES,
            properties.VIRIAL,
            properties.SPIN_TORQUES,
        )
        assert properties.ENERGY_PROPERTIES == (
            properties.POTENTIAL_ENERGY,
            properties.MAGNETIC_ENERGY,
        )

    def test_heisenberg_declares_only_magnetic_energy(self):
        model = HeisenbergForceModel()

        assert SPIN_TORQUES in model.implemented_properties
        assert MAGNETIC_ENERGY in model.implemented_properties
        assert POTENTIAL_ENERGY not in model.implemented_properties


class TestForceModelInterface:
    """Test ForceModel base class interface.
    测试 ForceModel 基类接口。
    """

    def test_forcemodel_initialization(self):
        """Test that ForceModel can be instantiated.
        测试可以实例化 ForceModel。
        """
        model = SimpleForceModel()
        assert model is not None
        assert hasattr(model, 'results')
        assert hasattr(model, 'state')

    def test_results_dict_empty_initially(self):
        """Test that results dictionary is empty initially.
        测试结果字典最初为空。
        """
        model = SimpleForceModel()
        assert isinstance(model.results, dict)
        assert len(model.results) == 0

    def test_state_none_initially(self):
        """Test that cached state is None initially.
        测试缓存状态最初为 None。
        """
        model = SimpleForceModel()
        assert model.state is None


class TestForceModelCompute:
    """Test force computation.
    测试力计算。
    """

    def test_compute_executes(self, mock_state):
        """Test that compute() can be executed.
        测试 compute() 可以执行。
        """
        model = SimpleForceModel()
        context = SimulationContext()

        # Should not raise
        # 不应该抛出
        model.compute(mock_state, context)

    def test_compute_fills_results(self, mock_state):
        """Test that compute fills results dictionary.
        测试 compute 填充结果字典。
        """
        model = SimpleForceModel()
        context = SimulationContext()

        model.compute(mock_state, context)

        assert FORCES in model.results
        assert POTENTIAL_ENERGY in model.results

    def test_compute_with_properties_list(self, mock_state):
        """Test compute with explicit properties list.
        测试用显式属性列表计算。
        """
        model = SimpleForceModel()
        context = SimulationContext()

        model.compute(mock_state, context, properties=[FORCES])

        assert FORCES in model.results

    def test_compute_with_none_properties(self, mock_state):
        """Test compute with None properties (compute all).
        测试计算 None 属性（计算全部）。
        """
        model = SimpleForceModel()
        context = SimulationContext()

        model.compute(mock_state, context, properties=None)

        # Should compute all available properties
        # 应该计算所有可用属性
        assert len(model.results) > 0


class TestForceModelResultCaching:
    """Test result caching behavior.
    测试结果缓存行为。
    """

    def test_need_compute_initial_true(self, mock_state):
        """Test that need_compute returns True initially.
        测试 need_compute 最初返回 True。
        """
        model = SimpleForceModel()

        result = model.need_compute(mock_state, None, [FORCES])
        assert result is True

    def test_need_compute_same_state_false(self, mock_state):
        """Test that need_compute returns False for same state.
        测试 need_compute 对相同状态返回 False。
        """
        model = SimpleForceModel()
        context = SimulationContext()

        # First compute
        # 第一次计算
        model.compute(mock_state, context, properties=[FORCES])

        # Second call with same state should return False
        # 对相同状态的第二次调用应返回 False
        result = model.need_compute(mock_state, context, [FORCES])
        assert result is False

    def test_need_compute_different_state_true(self, mock_state):
        """Test that need_compute returns True for different state.
        测试 need_compute 对不同状态返回 True。
        """
        array_module = cp

        model = SimpleForceModel()
        context = SimulationContext()

        # First compute
        # 第一次计算
        model.compute(mock_state, context, properties=[FORCES])

        # Create different state
        # 创建不同的状态
        state2 = State(
            r=array_module.array([[1.0, 0.0, 0.0]], dtype=float),
            p=array_module.zeros((1, 3), dtype=float),
            m=array_module.array([1.0], dtype=float),
            box=array_module.eye(3, dtype=float) * 10,
            atomic_number=array_module.array([18], dtype=int),
            pbc=array_module.array([True, True, True])
        )

        # Second call with different state should return True
        # 对不同状态的第二次调用应返回 True
        result = model.need_compute(state2, context, [FORCES])
        assert result is True

    def test_need_compute_missing_property_true(self, mock_state):
        """Test that need_compute returns True if property is missing.
        测试如果缺少属性，need_compute 返回 True。
        """
        model = SimpleForceModel()
        context = SimulationContext()

        # First compute with both properties
        # 首先用两个属性计算
        model.compute(mock_state, context, properties=[FORCES, POTENTIAL_ENERGY])

        # Now clear the results but keep the state cached
        # 现在清空结果但保留缓存的状态
        model.results.clear()

        # Request both properties again - should need compute because results are empty
        # 再次请求两个属性 - 应该需要计算因为结果为空
        result = model.need_compute(mock_state, context, [FORCES, POTENTIAL_ENERGY])
        assert result is True

    def test_need_compute_different_atomic_numbers_true(self, mock_state):
        """Test that species changes invalidate cached force results."""
        model = SimpleForceModel()
        context = SimulationContext()
        model.compute(mock_state, context, properties=[FORCES])

        state2 = mock_state.copy()
        state2.atomic_number[0] = 29

        assert model.need_compute(state2, context, [FORCES]) is True

    def test_need_compute_different_pbc_true(self, mock_state):
        """Test that PBC changes invalidate cached force results."""
        model = SimpleForceModel()
        context = SimulationContext()
        model.compute(mock_state, context, properties=[FORCES])

        state2 = mock_state.copy()
        state2.pbc[0] = False

        assert model.need_compute(state2, context, [FORCES]) is True


class TestForceModelGetResult:
    """Test result retrieval.
    测试结果检索。
    """

    def test_get_result_existing_property(self, mock_state):
        """Test retrieving existing property.
        测试检索现有属性。
        """
        model = SimpleForceModel()
        context = SimulationContext()

        model.compute(mock_state, context)

        forces = model.get_result(FORCES)
        assert forces is not None

    def test_get_result_missing_property_raises(self, mock_state):
        """Test that missing property raises KeyError.
        测试缺失的属性会引发 KeyError。
        """
        model = SimpleForceModel()
        context = SimulationContext()

        model.compute(mock_state, context, properties=[FORCES])

        with pytest.raises(KeyError):
            model.get_result("nonexistent")

    def test_get_result_before_compute_raises(self):
        """Test that get_result before compute raises KeyError.
        测试在计算之前调用 get_result 会引发 KeyError。
        """
        model = SimpleForceModel()

        with pytest.raises(KeyError):
            model.get_result(FORCES)

    def test_get_result_error_message_informative(self, mock_state):
        """Test that error message lists available properties.
        测试错误消息列出可用的属性。
        """
        model = SimpleForceModel()
        context = SimulationContext()

        model.compute(mock_state, context)

        try:
            model.get_result("missing")
            assert False, "Should have raised KeyError"
        except KeyError as e:
            error_msg = str(e)
            # Error message should mention available properties
            # 错误消息应该提及可用的属性
            assert "Available properties" in error_msg


class TestForceModelProperties:
    """Test force model properties.
    测试力模型属性。
    """

    def test_implemented_properties(self):
        """Test that implemented_properties is defined.
        测试 implemented_properties 已定义。
        """
        model = SimpleForceModel()
        assert hasattr(model, 'implemented_properties')
        assert isinstance(model.implemented_properties, list)

    def test_available_properties_empty_initially(self):
        """Test available_properties is empty initially.
        测试 available_properties 最初为空。
        """
        model = SimpleForceModel()
        assert len(model.available_properties) == 0

    def test_available_properties_after_compute(self, mock_state):
        """Test available_properties reflects computed properties.
        测试 available_properties 反映计算的属性。
        """
        model = SimpleForceModel()
        context = SimulationContext()

        model.compute(mock_state, context)

        props = model.available_properties
        assert FORCES in props
        assert POTENTIAL_ENERGY in props

    def test_resolve_properties_defaults_to_implemented_properties(self):
        """Test that missing property requests use implemented_properties."""
        model = SimpleForceModel()

        properties = model.resolve_properties(None)

        assert properties == [FORCES, POTENTIAL_ENERGY]
        assert properties is not model.implemented_properties

    def test_resolve_properties_preserves_explicit_order(self):
        """Test that explicit property requests are copied in order."""
        model = SimpleForceModel()

        properties = model.resolve_properties((POTENTIAL_ENERGY, FORCES))

        assert properties == [POTENTIAL_ENERGY, FORCES]

    def test_begin_compute_reports_needed_for_new_state(self, mock_state):
        """Test that begin_compute requests work for uncached states."""
        model = SimpleForceModel()

        properties, should_compute = model.begin_compute(
            mock_state, SimulationContext(), [FORCES]
        )

        assert properties == [FORCES]
        assert should_compute is True

    def test_begin_compute_skips_cached_results(self, mock_state):
        """Test that begin_compute reuses cached matching results."""
        model = SimpleForceModel()
        model.begin_compute(mock_state, SimulationContext(), [FORCES])
        model.results[FORCES] = cp.ones_like(mock_state.r)

        properties, should_compute = model.begin_compute(
            mock_state, SimulationContext(), [FORCES]
        )

        assert properties == [FORCES]
        assert should_compute is False


class TestAbstractForceModel:
    """Test abstract ForceModel behavior.
    测试抽象 ForceModel 行为。
    """

    def test_abstract_compute_not_implemented(self):
        """Test that abstract compute raises NotImplementedError.
        测试抽象 compute 抛出 NotImplementedError。
        """
        model = ForceModel()

        with pytest.raises(NotImplementedError):
            model.compute(None, None)

    def test_force_model_can_be_subclassed(self):
        """Test that ForceModel can be subclassed.
        测试 ForceModel 可以被子类化。
        """
        class CustomForce(ForceModel):
            def compute(self, state, context, properties=None):
                array_module = cp
                self.results["custom"] = 42.0

        model = CustomForce()
        assert isinstance(model, ForceModel)


class TestHeisenbergForceModel:
    """Test Heisenberg spin field and energy conventions."""

    def test_unique_pair_contributes_to_both_spins(self):
        """Test that one undirected pair adds symmetric spin fields."""
        state = State(
            r=cp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float),
            p=cp.zeros((2, 3), dtype=float),
            m=cp.ones(2, dtype=float),
            box=cp.eye(3, dtype=float) * 10,
            atomic_number=cp.array([1, 1], dtype=int),
            pbc=cp.array([False, False, False]),
            extensions=[
                SpinExtension(
                    cp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
                )
            ],
        )
        model = HeisenbergForceModel(J=2.0, cutoff=2.0)

        model.compute(state, SimulationContext(), [SPIN_TORQUES, MAGNETIC_ENERGY])

        expected = cp.array([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
        assert bool(cp.allclose(model.results[SPIN_TORQUES], expected))
        assert float(model.results[MAGNETIC_ENERGY]) == pytest.approx(0.0)

    def test_external_neighbor_list_filters_by_full_displacement(self):
        """Test PBC image shifts are combined with positions before cutoff filtering."""
        state = State(
            r=cp.array([[0.0, 0.0, 0.0], [9.5, 0.0, 0.0]], dtype=float),
            p=cp.zeros((2, 3), dtype=float),
            m=cp.ones(2, dtype=float),
            box=cp.eye(3, dtype=float) * 10,
            atomic_number=cp.array([1, 1], dtype=int),
            pbc=cp.array([True, True, True]),
            extensions=[
                SpinExtension(
                    cp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
                )
            ],
        )
        model = HeisenbergForceModel(
            J=2.0,
            cutoff=1.0,
            neighbor_list=SmallCellNeighborList(cutoff=1.0),
        )

        model.compute(state, SimulationContext(), [SPIN_TORQUES, MAGNETIC_ENERGY])

        expected = cp.array([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
        assert bool(cp.allclose(model.results[SPIN_TORQUES], expected))
        assert float(model.results[MAGNETIC_ENERGY]) == pytest.approx(0.0)

    def test_external_neighbor_list_preserves_distinct_images(self):
        """Test distinct PBC images are not collapsed to one atom-index pair."""
        class MultiImageNeighborList:
            def find_neighbor(self, state):
                return (
                    cp.array([0, 1, 0], dtype=cp.int32),
                    cp.array([1, 0, 1], dtype=cp.int32),
                    cp.array(
                        [
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0],
                            [1.0, 0.0, 0.0],
                        ],
                        dtype=float,
                    ),
                )

        state = State(
            r=cp.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=float),
            p=cp.zeros((2, 3), dtype=float),
            m=cp.ones(2, dtype=float),
            box=cp.eye(3, dtype=float),
            atomic_number=cp.array([1, 1], dtype=int),
            pbc=cp.array([True, True, True]),
            extensions=[
                SpinExtension(
                    cp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
                )
            ],
        )
        model = HeisenbergForceModel(
            J=1.0,
            cutoff=2.0,
            neighbor_list=MultiImageNeighborList(),
        )

        model.compute(state, SimulationContext(), [SPIN_TORQUES, MAGNETIC_ENERGY])

        expected = cp.array([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
        assert bool(cp.allclose(model.results[SPIN_TORQUES], expected))
        assert float(model.results[MAGNETIC_ENERGY]) == pytest.approx(0.0)


class TestForceEvaluator:
    """Test routing force properties to one or more providers."""

    def test_from_model_creates_default_registry(self, mock_state):
        model = PropertyForceModel({FORCES: lambda state: cp.ones_like(state.r)})
        evaluator = ForceEvaluator.from_model(model)

        assert isinstance(evaluator, ForceEvaluator)
        assert evaluator.registry.default_model is model

        results = evaluator.compute(
            mock_state,
            SimulationContext(),
            properties=[FORCES],
        )

        assert model.calls == [[FORCES]]
        assert bool(cp.allclose(results[FORCES], cp.ones_like(mock_state.r)))

    def test_validate_properties_accepts_explicitly_registered_properties(self):
        model = PropertyForceModel({FORCES: lambda state: cp.ones_like(state.r)})
        evaluator = ForceEvaluator(ForceRegistry({FORCES: model}))

        evaluator.validate_properties([FORCES])

    def test_validate_properties_accepts_default_model_without_declared_properties(self):
        model = PropertyForceModel({SPIN_TORQUES: lambda state: cp.ones_like(state.r)})
        evaluator = ForceEvaluator.from_model(model)

        evaluator.validate_properties([SPIN_TORQUES])

    def test_validate_properties_reads_instance_declared_properties(self):
        model = PropertyForceModel({SPIN_TORQUES: lambda state: cp.ones_like(state.r)})
        model.implemented_properties = [SPIN_TORQUES]
        evaluator = ForceEvaluator.from_model(model)

        evaluator.validate_properties([SPIN_TORQUES])

    def test_validate_properties_rejects_default_model_missing_declared_property(self):
        model = SimpleForceModel()
        evaluator = ForceEvaluator.from_model(model)

        with pytest.raises(ValueError, match="spin_torques"):
            evaluator.validate_properties([SPIN_TORQUES])

    def test_compute_validates_requested_properties(self, mock_state):
        model = SimpleForceModel()
        evaluator = ForceEvaluator.from_model(model)

        with pytest.raises(ValueError, match="spin_torques"):
            evaluator.compute(
                mock_state,
                SimulationContext(),
                properties=[SPIN_TORQUES],
            )

    def test_routes_properties_to_different_models(self, mock_state):
        force_model = PropertyForceModel(
            {FORCES: lambda state: cp.ones_like(state.r)}
        )
        spin_model = PropertyForceModel(
            {SPIN_TORQUES: lambda state: cp.ones_like(state.r) * 2}
        )
        registry = ForceRegistry(
            {
                FORCES: force_model,
                SPIN_TORQUES: spin_model,
            }
        )
        evaluator = ForceEvaluator(registry)

        results = evaluator.compute(
            mock_state,
            SimulationContext(),
            properties=[FORCES, SPIN_TORQUES],
        )

        assert FORCES in results
        assert SPIN_TORQUES in results
        assert force_model.calls == [[FORCES]]
        assert spin_model.calls == [[SPIN_TORQUES]]
        assert bool(cp.allclose(results[SPIN_TORQUES], cp.ones_like(mock_state.r) * 2))

    def test_groups_properties_for_the_same_model(self, mock_state):
        model = PropertyForceModel(
            {
                FORCES: lambda state: cp.ones_like(state.r),
                VIRIAL: lambda state: cp.eye(3),
            }
        )
        registry = ForceRegistry({FORCES: model, VIRIAL: model})
        evaluator = ForceEvaluator(registry)

        results = evaluator.compute(
            mock_state,
            SimulationContext(),
            properties=[FORCES, VIRIAL],
        )

        assert model.calls == [[FORCES, VIRIAL]]
        assert FORCES in results
        assert VIRIAL in results

    def test_compute_returns_only_requested_results(self, mock_state):
        model = PropertyForceModel(
            {
                FORCES: lambda state: cp.ones_like(state.r),
                VIRIAL: lambda state: cp.eye(3),
            }
        )
        model.results[VIRIAL] = cp.eye(3) * 2
        evaluator = ForceEvaluator.from_model(model)

        results = evaluator.compute(
            mock_state,
            SimulationContext(),
            properties=[FORCES],
        )

        assert list(results) == [FORCES]

    def test_momentum_op_accepts_force_registry(self, mock_state):
        model = PropertyForceModel(
            {FORCES: lambda state: cp.ones_like(state.r) * 0.1}
        )
        registry = ForceRegistry({FORCES: model})
        op = MomentumOp(ForceEvaluator(registry))
        p0 = mock_state.p.copy()

        op.apply(mock_state, SimulationContext(), dt=0.5)

        assert model.calls == [[FORCES]]
        assert not bool(cp.allclose(mock_state.p, p0))

    def test_missing_property_without_default_model_raises(self, mock_state):
        evaluator = ForceEvaluator(ForceRegistry({}))

        with pytest.raises(KeyError, match="No force provider"):
            evaluator.compute(
                mock_state,
                SimulationContext(),
                properties=[FORCES],
            )

    def test_compute_rejects_missing_requested_result(self, mock_state):
        evaluator = ForceEvaluator.from_model(IncompleteForceModel())

        with pytest.raises(ValueError, match="missing requested results.*virial"):
            evaluator.compute(
                mock_state,
                SimulationContext(),
                properties=[FORCES, VIRIAL],
            )

    def test_compute_rejects_missing_result_from_one_provider(self, mock_state):
        force_model = PropertyForceModel({FORCES: lambda state: cp.ones_like(state.r)})
        virial_model = IncompleteForceModel()
        evaluator = ForceEvaluator(
            ForceRegistry({FORCES: force_model, VIRIAL: virial_model})
        )

        with pytest.raises(ValueError, match="IncompleteForceModel.*virial"):
            evaluator.compute(
                mock_state,
                SimulationContext(),
                properties=[FORCES, VIRIAL],
            )
