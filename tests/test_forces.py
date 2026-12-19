"""Force model tests.
力模型测试。

Tests verify force model interface, result caching, and compute behavior.
"""

import math

import pytest
import cupy as cp

from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry
from pydyn.forces import properties
from pydyn.forces.heisenberg_force import HeisenbergForceModel
from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
from pydyn.forces.properties import (
    FORCES,
    MAGNETIC_FORCES,
    MAGNETIC_ENERGY,
    POTENTIAL_ENERGY,
    SPIN_TORQUES,
    VIRIAL,
)
from pydyn.forces.hotpp_force import MiaoForceModel
from pydyn.dynamics.ensembles.base import MomentumOp
from pydyn.neighbors.small_cell_neighbor import SmallCellNeighborList
from pydyn.mc.proposal import ArrayPatch, PatchProposal
from pydyn.state import CanonicalSpinExtension, State, SpinExtension
from pydyn.context import SimulationContext


class SimpleForceModel(ForceModel):
    cache_state_fields = frozenset(("r", "box", "atomic_number", "pbc"))
    cache_context_fields = frozenset()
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
            self.results[FORCES] = array_module.ones_like(state.local.r) * 0.1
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
            self.results[FORCES] = cp.ones_like(state.local.r)


class TestForceProperties:
    """Test canonical force property names."""

    def test_canonical_property_names(self):
        assert properties.FORCES == "forces"
        assert properties.VIRIAL == "virial"
        assert properties.POTENTIAL_ENERGY == "potential_energy"
        assert properties.SPIN_TORQUES == "spin_torques"
        assert properties.MAGNETIC_ENERGY == "magnetic_energy"
        assert not hasattr(properties, "ENERGY")

    def test_magnetic_forces_property_is_distinct_from_spin_torques(self):
        assert MAGNETIC_FORCES == "magnetic_forces"
        assert MAGNETIC_FORCES != SPIN_TORQUES
        assert MAGNETIC_FORCES in properties.DYNAMIC_PROPERTIES

    def test_miao_maps_full_moment_magnetic_forces(self):
        model = MiaoForceModel.__new__(MiaoForceModel)
        model.results = {}
        model.spin = True
        expected = cp.arange(6, dtype=float).reshape(2, 3)
        model.torch_to_result_array = lambda value: value

        assert model.property_map[MAGNETIC_FORCES] == "magnetic_forces"
        assert model.property_map[MAGNETIC_ENERGY] == "energy"

        model.update_results(
            {
                "magnetic_forces_p": expected,
                "energy_p": cp.asarray([3.25]),
            },
            [MAGNETIC_FORCES, MAGNETIC_ENERGY],
            state=None,
            context=None,
        )

        assert bool(cp.array_equal(model.results[MAGNETIC_FORCES], expected))
        assert float(model.results[MAGNETIC_ENERGY]) == pytest.approx(3.25)

    def test_miao_keeps_energy_returned_with_magnetic_forces(self):
        """A derivative inference must retain its already-produced energy."""
        model = MiaoForceModel.__new__(MiaoForceModel)
        model.results = {}
        model.spin = True
        model.torch_to_result_array = lambda value: value

        model.update_results(
            {
                "magnetic_forces_p": cp.ones((2, 3)),
                "energy_p": cp.asarray([4.5]),
            },
            [MAGNETIC_FORCES],
            state=None,
            context=None,
        )

        assert float(model.results[MAGNETIC_ENERGY]) == pytest.approx(4.5)

    def test_property_groups_are_complete(self):
        assert properties.DYNAMIC_PROPERTIES == (
            properties.FORCES,
            properties.VIRIAL,
            properties.SPIN_TORQUES,
            properties.MAGNETIC_FORCES,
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
        state2.local.atomic_number[0] = 29

        assert model.need_compute(state2, context, [FORCES]) is True

    def test_need_compute_different_pbc_true(self, mock_state):
        """Test that PBC changes invalidate cached force results."""
        model = SimpleForceModel()
        context = SimulationContext()
        model.compute(mock_state, context, properties=[FORCES])

        state2 = mock_state.copy()
        state2.pbc[0] = False

        assert model.need_compute(state2, context, [FORCES]) is True

    def test_spin_miao_cache_uses_spins_but_not_canonical_phase_momenta(
        self, mock_state
    ):
        """Canonical momenta must not invalidate a spin-potential result."""
        spin = CanonicalSpinExtension(
            cp.ones((mock_state.local.n_owned, 3)),
            cp.zeros((mock_state.local.n_owned, 3)),
            cp.ones(mock_state.local.n_owned),
        )
        mock_state.register_extension(spin)
        model = MiaoForceModel.__new__(MiaoForceModel)
        ForceModel.__init__(model)
        model.spin = True
        model.cutoff = 3.0
        model.model = object()
        model.neighbor_list = None
        context = SimulationContext()

        assert model.need_compute(mock_state, context, [MAGNETIC_FORCES]) is True
        model.results[MAGNETIC_FORCES] = cp.zeros_like(spin.spins)

        spin.momenta += 1.0
        spin.inertias *= 2.0
        assert model.need_compute(mock_state, context, [MAGNETIC_FORCES]) is False

        spin.spins[0, 0] += 5.0e-6
        assert model.need_compute(mock_state, context, [MAGNETIC_FORCES]) is True

    @pytest.mark.parametrize("field", ["r", "box"])
    def test_spin_miao_cache_invalidates_geometry_inputs(self, mock_state, field):
        """Geometry changes must invalidate spin-potential results."""
        mock_state.register_extension(
            CanonicalSpinExtension(cp.ones((mock_state.local.n_owned, 3)), inertias=1.0)
        )
        model = MiaoForceModel.__new__(MiaoForceModel)
        ForceModel.__init__(model)
        model.spin = True
        model.cutoff = 3.0
        model.model = object()
        model.neighbor_list = None
        context = SimulationContext()

        assert model.need_compute(mock_state, context, [MAGNETIC_FORCES]) is True
        model.results[MAGNETIC_FORCES] = cp.zeros((mock_state.local.n_owned, 3))

        array = mock_state.local.r if field == "r" else mock_state.box
        array[0, 0] += 1.0
        assert model.need_compute(mock_state, context, [MAGNETIC_FORCES]) is True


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
        model.results[FORCES] = cp.ones_like(mock_state.local.r)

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


class TestLandauHeisenbergForceModel:
    """Test variable-length Landau--Heisenberg magnetic forces and energy."""

    def test_cache_uses_spins_but_not_canonical_phase_momenta(self, mock_state):
        """Only changes to Hamiltonian inputs may invalidate magnetic results."""
        class CountingLandauHeisenbergForceModel(LandauHeisenbergForceModel):
            def __init__(self):
                super().__init__(a=2.0, b=0.0, J=1.0)
                self.evaluations = 0

            def _neighbor_pairs(self, state):
                self.evaluations += 1
                return super()._neighbor_pairs(state)

        spin = CanonicalSpinExtension(
            cp.ones((mock_state.local.n_owned, 3)),
            cp.zeros((mock_state.local.n_owned, 3)),
            cp.ones(mock_state.local.n_owned),
        )
        mock_state.register_extension(spin)
        model = CountingLandauHeisenbergForceModel()
        context = SimulationContext()

        model.compute(mock_state, context, [MAGNETIC_FORCES])
        spin.momenta += 1.0
        spin.inertias *= 2.0
        model.compute(mock_state, context, [MAGNETIC_FORCES])
        assert model.evaluations == 1

        spin.spins[0, 0] += 5.0e-6
        model.compute(mock_state, context, [MAGNETIC_FORCES])
        assert model.evaluations == 2

        mock_state.local.r[0, 0] += 1.0
        model.compute(mock_state, context, [MAGNETIC_FORCES])
        assert model.evaluations == 3

        mock_state.box[0, 0] += 1.0
        model.compute(mock_state, context, [MAGNETIC_FORCES])
        assert model.evaluations == 4

    def test_zero_exchange_skips_neighbor_evaluation(self, mock_state):
        """Catch decoupled onsite dynamics paying for or requiring neighbors."""
        class FailingNeighborList:
            def find_neighbor(self, state):
                raise AssertionError("J=0 must not evaluate neighbors")

        spins = cp.asarray(
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.5]]
        )
        mock_state.register_extension(CanonicalSpinExtension(spins, inertias=1.0))
        model = LandauHeisenbergForceModel(
            a=2.0,
            b=0.5,
            J=0.0,
            neighbor_list=FailingNeighborList(),
        )

        model.compute(
            mock_state,
            SimulationContext(),
            [MAGNETIC_FORCES, MAGNETIC_ENERGY],
        )

        norm2 = cp.asarray([1.0, 4.0, 0.25])
        assert float(model.results[MAGNETIC_ENERGY]) == pytest.approx(
            float(cp.sum(norm2 + 0.125 * norm2**2))
        )
        assert bool(
            cp.allclose(
                model.results[MAGNETIC_FORCES],
                -(2.0 + 0.5 * norm2)[:, None] * spins,
            )
        )

    def test_rejects_legacy_direction_only_spin_state(self, mock_state):
        """A lossy legacy spin representation must not enter this Hamiltonian."""
        mock_state.register_extension(
            SpinExtension(cp.asarray([[1.0e-6, 0.0, 0.0]] * mock_state.local.n_owned))
        )
        model = LandauHeisenbergForceModel(a=2.0, b=0.0, J=0.0)

        with pytest.raises(TypeError, match="CanonicalSpinExtension"):
            model.compute(mock_state, SimulationContext(), [MAGNETIC_FORCES])

    def test_rejects_canonical_spin_atom_count_mismatch(self, mock_state):
        """Direct model calls must not return one magnetic force per spin only."""
        mock_state.register_extension(
            CanonicalSpinExtension(
                cp.ones((mock_state.local.n_owned - 1, 3)),
                inertias=cp.ones(mock_state.local.n_owned - 1),
            )
        )
        model = LandauHeisenbergForceModel(
            a=1.0,
            J=0.0,
            cutoff=0.1,
        )

        with pytest.raises(ValueError, match="expected 3 atoms, got 2"):
            model.compute(mock_state, SimulationContext(), [MAGNETIC_FORCES])

    def test_onsite_energy_and_force_use_full_cartesian_spins(self, mock_state):
        """Changing the onsite Landau terms must change both energy and field."""
        spins = cp.asarray(
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.5]]
        )
        mock_state.register_extension(CanonicalSpinExtension(spins, inertias=1.0))
        model = LandauHeisenbergForceModel(a=2.0, b=0.5, J=0.0)

        model.compute(
            mock_state, SimulationContext(), [MAGNETIC_FORCES, MAGNETIC_ENERGY]
        )

        norm2 = cp.sum(spins**2, axis=1)
        expected_energy = cp.sum(1.0 * norm2 + 0.125 * norm2**2)
        expected_force = -(2.0 + 0.5 * norm2)[:, None] * spins
        assert float(model.results[MAGNETIC_ENERGY]) == pytest.approx(
            float(expected_energy)
        )
        assert bool(cp.allclose(model.results[MAGNETIC_FORCES], expected_force))

    def test_keeps_all_results_produced_by_one_hamiltonian_evaluation(
        self, mock_state
    ):
        """A later force request must reuse the force already evaluated with energy."""
        mock_state.register_extension(
            CanonicalSpinExtension(cp.ones((3, 3)), inertias=1.0)
        )
        model = LandauHeisenbergForceModel()

        model.compute(mock_state, SimulationContext(), [MAGNETIC_ENERGY])

        assert set(model.results) == {MAGNETIC_FORCES, MAGNETIC_ENERGY}

    def test_exchange_uses_full_spins_and_counts_pair_once(self):
        """Dropping or double-counting one pair must change energy and both fields."""
        state = State(
            r=cp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            p=cp.zeros((2, 3)),
            m=cp.ones(2),
            box=cp.eye(3) * 10.0,
            atomic_number=cp.asarray([1, 1]),
            pbc=cp.asarray([False, False, False]),
        )
        spins = cp.asarray([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        state.register_extension(CanonicalSpinExtension(spins, inertias=1.0))
        model = LandauHeisenbergForceModel(a=0.0, b=0.0, J=0.25, cutoff=2.0)

        model.compute(state, SimulationContext(), [MAGNETIC_FORCES, MAGNETIC_ENERGY])

        assert float(model.results[MAGNETIC_ENERGY]) == pytest.approx(-1.5)
        assert bool(
            cp.allclose(
                model.results[MAGNETIC_FORCES],
                cp.asarray([[0.75, 0.0, 0.0], [0.5, 0.0, 0.0]]),
            )
        )

    def test_periodic_self_image_exchange_bond_is_counted_once(self):
        """Opposite images of one periodic self bond must not double its weight."""
        state = State(
            r=cp.asarray([[0.0, 0.0, 0.0]]),
            p=cp.zeros((1, 3)),
            m=cp.ones(1),
            box=cp.diag(cp.asarray([1.0, 10.0, 10.0])),
            atomic_number=cp.asarray([1]),
            pbc=cp.asarray([True, False, False]),
        )
        state.register_extension(
            CanonicalSpinExtension([[2.0, 0.0, 0.0]], inertias=1.0)
        )
        model = LandauHeisenbergForceModel(
            a=0.0,
            b=0.0,
            J=0.25,
            cutoff=1.1,
            neighbor_list=SmallCellNeighborList(cutoff=1.1),
        )

        model.compute(
            state,
            SimulationContext(),
            [MAGNETIC_FORCES, MAGNETIC_ENERGY],
        )

        assert float(model.results[MAGNETIC_ENERGY]) == pytest.approx(-1.0)
        assert bool(
            cp.allclose(
                model.results[MAGNETIC_FORCES],
                cp.asarray([[1.0, 0.0, 0.0]]),
            )
        )

    def test_triclinic_periodic_cell_requires_capable_neighbor_list(self):
        """The simple fallback must reject a cell it cannot wrap correctly."""
        state = State(
            r=cp.asarray([[0.0, 0.0, 0.0], [2.7, 1.8, 0.0]]),
            p=cp.zeros((2, 3)),
            m=cp.ones(2),
            box=cp.asarray(
                [[2.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 10.0]]
            ),
            atomic_number=cp.asarray([1, 1]),
            pbc=cp.asarray([True, True, False]),
        )
        state.register_extension(
            CanonicalSpinExtension([[1.0, 0.0, 0.0]] * 2, inertias=1.0)
        )

        default_model = LandauHeisenbergForceModel(
            a=0.0,
            b=0.0,
            J=1.0,
            cutoff=0.5,
        )
        with pytest.raises(ValueError, match="SmallCellNeighborList"):
            default_model.compute(
                state,
                SimulationContext(),
                [MAGNETIC_FORCES, MAGNETIC_ENERGY],
            )

        general_model = LandauHeisenbergForceModel(
            a=0.0,
            b=0.0,
            J=1.0,
            cutoff=0.5,
            neighbor_list=SmallCellNeighborList(cutoff=0.5),
        )
        general_model.compute(
            state,
            SimulationContext(),
            [MAGNETIC_FORCES, MAGNETIC_ENERGY],
        )
        assert float(general_model.results[MAGNETIC_ENERGY]) == pytest.approx(-1.0)
        assert bool(
            cp.allclose(
                general_model.results[MAGNETIC_FORCES],
                cp.asarray([[1.0, 0.0, 0.0]] * 2),
            )
        )

    def test_small_periodic_cell_requires_capable_neighbor_list(self):
        """The minimum-image fallback must reject periodic self-image ranges."""
        state = State(
            r=cp.asarray([[0.0, 0.0, 0.0]]),
            p=cp.zeros((1, 3)),
            m=cp.ones(1),
            box=cp.diag(cp.asarray([1.0, 10.0, 10.0])),
            atomic_number=cp.asarray([1]),
            pbc=cp.asarray([True, False, False]),
        )
        state.register_extension(
            CanonicalSpinExtension([[2.0, 0.0, 0.0]], inertias=1.0)
        )
        model = LandauHeisenbergForceModel(
            a=0.0,
            b=0.0,
            J=0.25,
            cutoff=1.1,
        )

        with pytest.raises(ValueError, match=r"2 \* cutoff.*SmallCellNeighborList"):
            model.compute(
                state,
                SimulationContext(),
                [MAGNETIC_FORCES, MAGNETIC_ENERGY],
            )

    def test_magnetic_forces_match_centered_energy_difference(self):
        """An incorrect onsite or exchange derivative must disagree with energy."""
        positions = cp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        spins = cp.asarray([[1.2, -0.5, 0.7], [-0.3, 0.9, 1.1]])
        epsilon = 1e-6

        def energy_for(spin_coordinates):
            state = State(
                r=positions,
                p=cp.zeros((2, 3)),
                m=cp.ones(2),
                box=cp.eye(3) * 10.0,
                atomic_number=cp.asarray([1, 1]),
                pbc=cp.asarray([False, False, False]),
            )
            state.register_extension(
                CanonicalSpinExtension(spin_coordinates, inertias=1.0)
            )
            model = LandauHeisenbergForceModel(a=1.3, b=0.4, J=0.25, cutoff=2.0)
            model.compute(state, SimulationContext(), [MAGNETIC_ENERGY])
            return float(model.results[MAGNETIC_ENERGY])

        state = State(
            r=positions,
            p=cp.zeros((2, 3)),
            m=cp.ones(2),
            box=cp.eye(3) * 10.0,
            atomic_number=cp.asarray([1, 1]),
            pbc=cp.asarray([False, False, False]),
        )
        state.register_extension(CanonicalSpinExtension(spins, inertias=1.0))
        model = LandauHeisenbergForceModel(a=1.3, b=0.4, J=0.25, cutoff=2.0)
        model.compute(state, SimulationContext(), [MAGNETIC_FORCES])

        for atom_index in range(2):
            for component in range(3):
                spins_plus = spins.copy()
                spins_minus = spins.copy()
                spins_plus[atom_index, component] += epsilon
                spins_minus[atom_index, component] -= epsilon
                numeric = -(
                    energy_for(spins_plus) - energy_for(spins_minus)
                ) / (2.0 * epsilon)
                assert float(model.results[MAGNETIC_FORCES][atom_index, component]) == (
                    pytest.approx(numeric, rel=2e-5, abs=2e-6)
                )

    @pytest.mark.parametrize("exchange", [0.0, 0.25])
    def test_local_spin_delta_matches_full_energy_difference(self, exchange):
        """A local delta must include onsite and every bond touching the site."""
        state = State(
            r=cp.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                ]
            ),
            p=cp.zeros((4, 3)),
            m=cp.ones(4),
            box=cp.eye(3) * 10.0,
            atomic_number=cp.ones(4, dtype=int),
            pbc=cp.asarray([False, False, False]),
        )
        spins = cp.asarray(
            [
                [1.0, 0.2, -0.1],
                [0.3, -0.7, 1.1],
                [-0.5, 0.4, 0.8],
                [1.2, -0.2, 0.6],
            ]
        )
        state.register_extension(CanonicalSpinExtension(spins, inertias=1.0))
        model = LandauHeisenbergForceModel(
            a=1.3, b=0.4, J=exchange, cutoff=1.1
        )
        old_spin = state.spin.spins[1].copy()
        new_spin = cp.asarray([0.9, -0.1, 0.2])
        proposal = PatchProposal(
            state,
            [ArrayPatch(state.spin.spins, 1, old_spin, new_spin)],
            metadata={
                "domain": "canonical_spin",
                "site": 1,
                "old_spin": old_spin.copy(),
                "new_spin": new_spin.copy(),
            },
        )

        model.compute(state, SimulationContext(), [MAGNETIC_ENERGY])
        current = float(model.results[MAGNETIC_ENERGY])
        local_delta = model.delta_energy(
            state, proposal, SimulationContext(), MAGNETIC_ENERGY
        )
        proposal.apply()
        model.compute(state, SimulationContext(), [MAGNETIC_ENERGY])
        full_delta = float(model.results[MAGNETIC_ENERGY]) - current

        assert local_delta == pytest.approx(full_delta, abs=1e-12)

    @staticmethod
    def _spin_delta_proposal(state, site, new_spin):
        old_spin = state.spin.spins[site].copy()
        return PatchProposal(
            state,
            [ArrayPatch(state.spin.spins, site, old_spin, new_spin)],
            metadata={
                "domain": "canonical_spin",
                "site": site,
                "old_spin": old_spin.copy(),
                "new_spin": cp.asarray(new_spin),
            },
        )

    def test_neighbor_topology_is_cached_and_rebuilt_on_position_change(self):
        """Repeated delta evaluations must not rerun the neighbor search."""
        class CountingNeighborList:
            def __init__(self, cutoff):
                self.inner = SmallCellNeighborList(cutoff)
                self.calls = 0

            def find_neighbor(self, state):
                self.calls += 1
                return self.inner.find_neighbor(state)

        state = State(
            r=cp.asarray(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
            ),
            p=cp.zeros((4, 3)),
            m=cp.ones(4),
            box=cp.diag(cp.asarray([4.0, 10.0, 10.0])),
            atomic_number=cp.ones(4, dtype=int),
            pbc=cp.asarray([True, False, False]),
        )
        state.register_extension(
            CanonicalSpinExtension(
                cp.asarray(
                    [[1.0, 0.2, 0.0], [0.5, -0.4, 0.3], [0.2, 0.1, -0.6], [0.7, 0.0, 0.1]]
                ),
                inertias=1.0,
            )
        )
        counter = CountingNeighborList(cutoff=1.1)
        model = LandauHeisenbergForceModel(
            a=1.1, b=0.3, J=0.25, cutoff=1.1, neighbor_list=counter
        )

        model.compute(state, SimulationContext(), [MAGNETIC_ENERGY])
        assert counter.calls == 1

        for site in range(4):
            proposal = self._spin_delta_proposal(
                state, site, cp.asarray([0.1 * site, -0.2, 0.3])
            )
            model.delta_energy(state, proposal, SimulationContext(), MAGNETIC_ENERGY)
        assert counter.calls == 1

        state.local.r[3] = cp.asarray([3.0, 5.0, 0.0])
        proposal = self._spin_delta_proposal(state, 0, cp.asarray([0.9, 0.0, 0.0]))
        model.delta_energy(state, proposal, SimulationContext(), MAGNETIC_ENERGY)
        assert counter.calls == 2

        model.compute(state, SimulationContext(), [MAGNETIC_ENERGY])
        fresh = LandauHeisenbergForceModel(
            a=1.1,
            b=0.3,
            J=0.25,
            cutoff=1.1,
            neighbor_list=SmallCellNeighborList(cutoff=1.1),
        )
        fresh.compute(state, SimulationContext(), [MAGNETIC_ENERGY])
        assert float(model.results[MAGNETIC_ENERGY]) == pytest.approx(
            float(fresh.results[MAGNETIC_ENERGY]), rel=1e-12
        )

    def test_local_delta_counts_periodic_self_bond(self):
        """The adjacency path must keep periodic self-pair contributions."""
        state = State(
            r=cp.asarray([[0.0, 0.0, 0.0]]),
            p=cp.zeros((1, 3)),
            m=cp.ones(1),
            box=cp.diag(cp.asarray([1.0, 10.0, 10.0])),
            atomic_number=cp.asarray([1]),
            pbc=cp.asarray([True, False, False]),
        )
        state.register_extension(
            CanonicalSpinExtension([[2.0, 0.0, 0.0]], inertias=1.0)
        )
        model = LandauHeisenbergForceModel(
            a=0.0,
            b=0.0,
            J=0.25,
            cutoff=1.1,
            neighbor_list=SmallCellNeighborList(cutoff=1.1),
        )
        proposal = self._spin_delta_proposal(state, 0, cp.asarray([1.0, 0.0, 0.0]))

        model.compute(state, SimulationContext(), [MAGNETIC_ENERGY])
        current = float(model.results[MAGNETIC_ENERGY])
        local_delta = model.delta_energy(
            state, proposal, SimulationContext(), MAGNETIC_ENERGY
        )
        proposal.apply()
        model.compute(state, SimulationContext(), [MAGNETIC_ENERGY])
        full_delta = float(model.results[MAGNETIC_ENERGY]) - current

        assert local_delta == pytest.approx(full_delta, abs=1e-12)
        assert local_delta == pytest.approx(0.75, abs=1e-12)

    def test_neighbor_cache_rebuilds_on_cutoff_or_neighbor_list_change(self):
        """Model and neighbor-list configuration are part of the cache key."""
        class CountingNeighborList:
            def __init__(self, cutoff):
                self.inner = SmallCellNeighborList(cutoff)
                self.calls = 0

            @property
            def cutoff(self):
                return self.inner.cutoff

            def find_neighbor(self, state):
                self.calls += 1
                return self.inner.find_neighbor(state)

        state = State(
            r=cp.asarray(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
            ),
            p=cp.zeros((4, 3)),
            m=cp.ones(4),
            box=cp.diag(cp.asarray([4.0, 10.0, 10.0])),
            atomic_number=cp.ones(4, dtype=int),
            pbc=cp.asarray([True, False, False]),
        )
        state.register_extension(
            CanonicalSpinExtension(
                cp.asarray(
                    [[1.0, 0.2, 0.0], [0.5, -0.4, 0.3], [0.2, 0.1, -0.6], [0.7, 0.0, 0.1]]
                ),
                inertias=1.0,
            )
        )
        counter = CountingNeighborList(cutoff=3.0)
        model = LandauHeisenbergForceModel(
            a=1.1, b=0.3, J=0.25, cutoff=1.1, neighbor_list=counter
        )
        model.compute(state, SimulationContext(), [MAGNETIC_ENERGY])
        assert counter.calls == 1

        model.cutoff = 2.5
        proposal = self._spin_delta_proposal(state, 1, cp.asarray([0.9, -0.1, 0.2]))
        local_delta = model.delta_energy(
            state, proposal, SimulationContext(), MAGNETIC_ENERGY
        )
        assert counter.calls == 2

        fresh = LandauHeisenbergForceModel(
            a=1.1,
            b=0.3,
            J=0.25,
            cutoff=2.5,
            neighbor_list=SmallCellNeighborList(cutoff=3.0),
        )
        fresh.compute(state, SimulationContext(), [MAGNETIC_ENERGY])
        before = float(fresh.results[MAGNETIC_ENERGY])
        proposal.apply()
        fresh.compute(state, SimulationContext(), [MAGNETIC_ENERGY])
        assert local_delta == pytest.approx(
            float(fresh.results[MAGNETIC_ENERGY]) - before, abs=1e-12
        )

        counter.inner.cutoff = 1.1
        proposal = self._spin_delta_proposal(state, 0, cp.asarray([0.3, 0.3, 0.0]))
        with pytest.raises(ValueError, match="does not cover"):
            model.delta_energy(state, proposal, SimulationContext(), MAGNETIC_ENERGY)
        assert counter.calls == 2

        counter.inner.cutoff = 2.6
        model.delta_energy(state, proposal, SimulationContext(), MAGNETIC_ENERGY)
        assert counter.calls == 3

        replacement = CountingNeighborList(cutoff=2.6)
        model.neighbor_list = replacement
        proposal = self._spin_delta_proposal(state, 2, cp.asarray([0.0, 0.5, 0.5]))
        model.delta_energy(state, proposal, SimulationContext(), MAGNETIC_ENERGY)
        assert replacement.calls == 1

    def test_local_delta_returns_none_for_non_spin_proposal(self, mock_state):
        mock_state.register_extension(
            CanonicalSpinExtension(cp.ones((mock_state.local.n_owned, 3)), inertias=1.0)
        )
        proposal = PatchProposal(
            mock_state,
            [ArrayPatch(mock_state.local.r, 0, mock_state.local.r[0].copy(), cp.ones(3))],
            metadata={"domain": "atomic_position", "site": 0},
        )

        assert (
            LandauHeisenbergForceModel().delta_energy(
                mock_state,
                proposal,
                SimulationContext(),
                MAGNETIC_ENERGY,
            )
            is None
        )

    def test_local_delta_skips_revalidating_full_spin_arrays(self, mock_state, monkeypatch):
        mock_state.register_extension(
            CanonicalSpinExtension(cp.ones((mock_state.local.n_owned, 3)), inertias=1.0)
        )
        model = LandauHeisenbergForceModel(a=1.0, b=0.5, J=0.0)
        model.compute(mock_state, SimulationContext(), [MAGNETIC_ENERGY])
        old_spin = mock_state.spin.spins[0].copy()
        new_spin = cp.asarray([1.2, 0.8, 1.1])
        proposal = PatchProposal(
            mock_state,
            [ArrayPatch(mock_state.spin.spins, 0, old_spin, new_spin)],
            metadata={
                "domain": "canonical_spin",
                "site": 0,
                "old_spin": old_spin,
                "new_spin": new_spin,
            },
        )

        def reject_hot_path_validation(*args, **kwargs):
            raise AssertionError("delta_energy repeated full spin validation")

        monkeypatch.setattr(
            mock_state.spin, "validate_atom_count", reject_hot_path_validation
        )

        assert math.isfinite(
            model.delta_energy(
                mock_state,
                proposal,
                SimulationContext(),
                MAGNETIC_ENERGY,
            )
        )


class TestForceEvaluator:
    @pytest.mark.parametrize("properties", [None, [FORCES]])
    def test_fresh_falls_back_to_ordinary_provider(self, mock_state, properties):
        model = PropertyForceModel({FORCES: lambda state: cp.ones_like(state.local.r)})
        model.implemented_properties = [FORCES]
        evaluator = ForceEvaluator.from_model(model)
        results = evaluator.compute_fresh(mock_state, SimulationContext(), properties)
        assert FORCES in results
        assert len(model.calls) == 1

    def test_fresh_preserves_grouping_and_result_validation(self, mock_state):
        class FreshModel(IncompleteForceModel):
            def compute_fresh(self, state, context, properties=None):
                self.requested = properties
                self.results = {FORCES: cp.ones_like(state.local.r)}

        model = FreshModel()
        evaluator = ForceEvaluator(ForceRegistry({FORCES: model, VIRIAL: model}))
        with pytest.raises(ValueError, match="missing requested results.*virial"):
            evaluator.compute_fresh(mock_state, SimulationContext(), [FORCES, VIRIAL])
        assert model.requested == [FORCES, VIRIAL]

    def test_batch_notifies_shared_provider_once(self):
        class BatchModel:
            def __init__(self):
                self.events = []

            def begin_batch(self):
                self.events.append("begin")

            def end_batch(self):
                self.events.append("end")

        model = BatchModel()
        evaluator = ForceEvaluator(ForceRegistry({FORCES: model, VIRIAL: model}, default_model=model))
        evaluator.begin_batch()
        evaluator.end_batch()
        assert model.events == ["begin", "end"]

    """Test routing force properties to one or more providers."""

    def test_from_model_creates_default_registry(self, mock_state):
        model = PropertyForceModel({FORCES: lambda state: cp.ones_like(state.local.r)})
        evaluator = ForceEvaluator.from_model(model)

        assert isinstance(evaluator, ForceEvaluator)
        assert evaluator.registry.default_model is model

        results = evaluator.compute(
            mock_state,
            SimulationContext(),
            properties=[FORCES],
        )

        assert model.calls == [[FORCES]]
        assert bool(cp.allclose(results[FORCES], cp.ones_like(mock_state.local.r)))

    def test_validate_properties_accepts_explicitly_registered_properties(self):
        model = PropertyForceModel({FORCES: lambda state: cp.ones_like(state.local.r)})
        evaluator = ForceEvaluator(ForceRegistry({FORCES: model}))

        evaluator.validate_properties([FORCES])

    def test_validate_properties_accepts_default_model_without_declared_properties(self):
        model = PropertyForceModel({SPIN_TORQUES: lambda state: cp.ones_like(state.local.r)})
        evaluator = ForceEvaluator.from_model(model)

        evaluator.validate_properties([SPIN_TORQUES])

    def test_validate_properties_reads_instance_declared_properties(self):
        model = PropertyForceModel({SPIN_TORQUES: lambda state: cp.ones_like(state.local.r)})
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
            {FORCES: lambda state: cp.ones_like(state.local.r)}
        )
        spin_model = PropertyForceModel(
            {SPIN_TORQUES: lambda state: cp.ones_like(state.local.r) * 2}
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
        assert bool(cp.allclose(results[SPIN_TORQUES], cp.ones_like(mock_state.local.r) * 2))

    def test_groups_properties_for_the_same_model(self, mock_state):
        model = PropertyForceModel(
            {
                FORCES: lambda state: cp.ones_like(state.local.r),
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
                FORCES: lambda state: cp.ones_like(state.local.r),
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
            {FORCES: lambda state: cp.ones_like(state.local.r) * 0.1}
        )
        registry = ForceRegistry({FORCES: model})
        op = MomentumOp(ForceEvaluator(registry))
        p0 = mock_state.local.p.copy()

        op.apply(mock_state, SimulationContext(), dt=0.5)

        assert model.calls == [[FORCES]]
        assert not bool(cp.allclose(mock_state.local.p, p0))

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
        force_model = PropertyForceModel({FORCES: lambda state: cp.ones_like(state.local.r)})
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


def test_fresh_rejects_provider_without_refresh_capability(mock_state):
    class OpaqueProvider:
        results = {}
        def compute(self, state, context, properties=None):
            raise AssertionError('ordinary compute is not a force-refresh contract')
    evaluator = ForceEvaluator.from_model(OpaqueProvider())
    with pytest.raises(TypeError, match='invalidate_results'):
        evaluator.compute_fresh(mock_state, None, [FORCES])
