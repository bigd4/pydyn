"""Plugin system tests.
插件系统测试。

Tests verify plugin registration, retrieval, listing, and error handling.
"""

from abc import abstractmethod

import pytest
import cupy as cp

from pydyn.plugins import (
    ForcePlugin, EnsemblePlugin, clear_plugins, create_ensemble,
    create_force_model, create_plugin, register_plugin, list_plugins,
    get_plugin
)
from pydyn.context import SimulationContext
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.properties import FORCES
from pydyn.dynamics.driver import Simulation


class SimpleForcePlugin(ForcePlugin):
    """Simple test force plugin.
    简单的测试力插件。
    """
    name = "simple_force"
    version = "1.0"
    description = "A simple test force plugin"
    implemented_properties = [FORCES]

    def __init__(self, value=1.0):
        super().__init__()
        self.value = value

    def compute(self, state, context, properties=None):
        """Dummy compute method.
        虚拟计算方法。
        """
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return
        if FORCES in properties:
            self.results[FORCES] = cp.zeros_like(state.local.r) + self.value


class SimpleEnsemblePlugin(EnsemblePlugin):
    """Simple test ensemble plugin.
    简单的测试系综插件。
    """
    name = "simple_ensemble"
    version = "1.0"
    description = "A simple test ensemble plugin"

    def step(self, state, context, dt):
        """Dummy step method.
        虚拟步方法。
        """
        pass


@pytest.fixture(autouse=True)
def cleanup_plugins():
    """Clean up plugins after each test.
    清理每个测试后的插件。
    """
    yield
    # Clear the registries through the public management API
    # 通过公共管理 API 清空注册表
    clear_plugins()


class TestPluginRegistration:
    """Test plugin registration.
    测试插件注册。
    """

    def test_register_force_plugin(self):
        """Test registering a force plugin.
        测试注册力插件。
        """
        register_plugin(SimpleForcePlugin, plugin_type="force")

        assert get_plugin("simple_force", plugin_type="force") is SimpleForcePlugin

    def test_register_ensemble_plugin(self):
        """Test registering an ensemble plugin.
        测试注册系综插件。
        """
        register_plugin(SimpleEnsemblePlugin, plugin_type="ensemble")

        assert get_plugin("simple_ensemble", plugin_type="ensemble") is SimpleEnsemblePlugin

    def test_register_invalid_type_raises(self):
        """Test that invalid plugin_type raises ValueError.
        测试无效的 plugin_type 抛出 ValueError。
        """
        with pytest.raises(ValueError, match="Invalid plugin_type"):
            register_plugin(SimpleForcePlugin, plugin_type="invalid")

    def test_register_wrong_force_plugin_type_raises(self):
        """Test force registry rejects non-ForcePlugin classes."""
        with pytest.raises(TypeError, match="ForcePlugin"):
            register_plugin(SimpleEnsemblePlugin, plugin_type="force")

    def test_register_wrong_ensemble_plugin_type_raises(self):
        """Test ensemble registry rejects non-EnsemblePlugin classes."""
        with pytest.raises(TypeError, match="EnsemblePlugin"):
            register_plugin(SimpleForcePlugin, plugin_type="ensemble")

    def test_register_abstract_force_plugin_raises(self):
        """Test abstract force plugin classes cannot be registered."""
        class AbstractForcePlugin(ForcePlugin):
            name = "abstract_force"

        with pytest.raises(TypeError, match="abstract"):
            register_plugin(AbstractForcePlugin, plugin_type="force")

    def test_register_abstract_ensemble_plugin_raises(self):
        """Test abstract ensemble plugin classes cannot be registered."""
        class AbstractEnsemblePlugin(EnsemblePlugin):
            name = "abstract_ensemble"

            @abstractmethod
            def configure(self):
                pass

        with pytest.raises(TypeError, match="abstract"):
            register_plugin(AbstractEnsemblePlugin, plugin_type="ensemble")

    def test_register_without_name_raises(self):
        """Test that plugin without name raises ValueError.
        测试没有名称的插件抛出 ValueError。
        """
        class BadPlugin(ForcePlugin):
            name = None

            def compute(self, state, context, properties=None):
                pass

        with pytest.raises(ValueError, match="must define a 'name'"):
            register_plugin(BadPlugin, plugin_type="force")

    def test_register_duplicate_name_raises(self):
        """Test that duplicate name raises KeyError.
        测试重复的名称抛出 KeyError。
        """
        register_plugin(SimpleForcePlugin, plugin_type="force")

        with pytest.raises(ValueError, match="already registered"):
            register_plugin(SimpleForcePlugin, plugin_type="force")

    def test_clear_plugins_uses_public_management_api(self):
        """Test clearing plugins through the public management API.
        测试通过公共管理 API 清空插件。
        """
        register_plugin(SimpleForcePlugin, plugin_type="force")
        register_plugin(SimpleEnsemblePlugin, plugin_type="ensemble")

        clear_plugins(plugin_type="force")

        plugins = list_plugins()
        assert plugins["force"] == {}
        assert "simple_ensemble" in plugins["ensemble"]

        clear_plugins()

        assert list_plugins() == {"force": {}, "ensemble": {}}

    def test_register_multiple_plugins(self):
        """Test registering multiple plugins.
        测试注册多个插件。
        """
        class ForcePluginA(ForcePlugin):
            name = "force_a"
            version = "1.0"

            def compute(self, state, context, properties=None):
                pass

        class ForcePluginB(ForcePlugin):
            name = "force_b"
            version = "1.0"

            def compute(self, state, context, properties=None):
                pass

        register_plugin(ForcePluginA, plugin_type="force")
        register_plugin(ForcePluginB, plugin_type="force")

        plugins = list_plugins(plugin_type="force")
        assert "force_a" in plugins["force"]
        assert "force_b" in plugins["force"]


class TestPluginListing:
    """Test plugin listing.
    测试插件列表。
    """

    def test_list_plugins_empty(self):
        """Test listing plugins when none are registered.
        测试未注册插件时列出插件。
        """
        plugins = list_plugins()
        assert isinstance(plugins, dict)
        assert plugins.get("force", {}) == {}
        assert plugins.get("ensemble", {}) == {}

    def test_list_force_plugins(self):
        """Test listing force plugins.
        测试列出力插件。
        """
        register_plugin(SimpleForcePlugin, plugin_type="force")

        plugins = list_plugins(plugin_type="force")

        assert "force" in plugins
        assert "simple_force" in plugins["force"]
        assert plugins["force"]["simple_force"]["version"] == "1.0"

    def test_list_ensemble_plugins(self):
        """Test listing ensemble plugins.
        测试列出系综插件。
        """
        register_plugin(SimpleEnsemblePlugin, plugin_type="ensemble")

        plugins = list_plugins(plugin_type="ensemble")

        assert "ensemble" in plugins
        assert "simple_ensemble" in plugins["ensemble"]
        assert plugins["ensemble"]["simple_ensemble"]["version"] == "1.0"

    def test_list_all_plugins(self):
        """Test listing all plugins.
        测试列出所有插件。
        """
        register_plugin(SimpleForcePlugin, plugin_type="force")
        register_plugin(SimpleEnsemblePlugin, plugin_type="ensemble")

        plugins = list_plugins(plugin_type="all")

        assert "force" in plugins
        assert "ensemble" in plugins
        assert "simple_force" in plugins["force"]
        assert "simple_ensemble" in plugins["ensemble"]

    def test_list_plugins_invalid_type_raises(self):
        """Test that invalid plugin_type raises ValueError.
        测试无效的 plugin_type 抛出 ValueError。
        """
        with pytest.raises(ValueError, match="Invalid plugin_type"):
            list_plugins(plugin_type="invalid")

    def test_list_plugins_metadata(self):
        """Test that plugin metadata is included in listing.
        测试插件元数据包含在列表中。
        """
        register_plugin(SimpleForcePlugin, plugin_type="force")

        plugins = list_plugins()

        entry = plugins["force"]["simple_force"]
        assert "version" in entry
        assert "description" in entry
        assert entry["version"] == "1.0"
        assert entry["description"] == "A simple test force plugin"


class TestPluginRetrieval:
    """Test plugin retrieval.
    测试插件检索。
    """

    def test_get_registered_force_plugin(self):
        """Test getting a registered force plugin.
        测试获取已注册的力插件。
        """
        register_plugin(SimpleForcePlugin, plugin_type="force")

        plugin = get_plugin("simple_force", plugin_type="force")

        assert plugin is SimpleForcePlugin

    def test_get_registered_ensemble_plugin(self):
        """Test getting a registered ensemble plugin.
        测试获取已注册的系综插件。
        """
        register_plugin(SimpleEnsemblePlugin, plugin_type="ensemble")

        plugin = get_plugin("simple_ensemble", plugin_type="ensemble")

        assert plugin is SimpleEnsemblePlugin

    def test_get_nonexistent_plugin_returns_none(self):
        """Test that getting nonexistent plugin returns None.
        测试获取不存在的插件返回 None。
        """
        plugin = get_plugin("nonexistent", plugin_type="force")

        assert plugin is None

    def test_get_plugin_wrong_type_returns_none(self):
        """Test that getting plugin with wrong type returns None.
        测试使用错误类型获取插件返回 None。
        """
        register_plugin(SimpleForcePlugin, plugin_type="force")

        plugin = get_plugin("simple_force", plugin_type="ensemble")

        assert plugin is None


class TestPluginValidation:
    """Test plugin validation.
    测试插件验证。
    """

    def test_plugin_validate_method_default(self):
        """Test that default validate returns True for valid plugin.
        测试默认验证对有效插件返回 True。
        """
        plugin = SimpleForcePlugin()
        assert plugin.validate() is True

    def test_plugin_without_name_fails_validation(self):
        """Test that plugin without name fails validation.
        测试没有名称的插件验证失败。
        """
        class BadPlugin(ForcePlugin):
            name = None

            def compute(self, state, context, properties=None):
                pass

        plugin = BadPlugin()
        assert plugin.validate() is False

    def test_custom_validation(self):
        """Test custom validation in plugin.
        测试插件中的自定义验证。
        """
        class ValidatedPlugin(ForcePlugin):
            name = "validated"
            version = "1.0"

            def validate(self):
                return self.name == "validated"

            def compute(self, state, context, properties=None):
                pass

        plugin = ValidatedPlugin()
        assert plugin.validate() is True

    def test_create_plugin_rejects_invalid_instance(self):
        """Test factory calls validate after constructing a plugin."""
        class RuntimeValidatedPlugin(ForcePlugin):
            name = "runtime_validated"

            def __init__(self, usable):
                super().__init__()
                self.usable = usable

            def validate(self):
                return self.usable

            def compute(self, state, context, properties=None):
                pass

        register_plugin(RuntimeValidatedPlugin, plugin_type="force")

        with pytest.raises(ValueError, match="failed validation"):
            create_force_model("runtime_validated", False)

        assert create_force_model("runtime_validated", True).usable is True

    def test_create_plugin_missing_name_raises(self):
        """Test factory reports missing registered plugin names."""
        with pytest.raises(KeyError, match="missing"):
            create_plugin("missing", plugin_type="force")


class TestForcePluginInterface:
    """Test ForcePlugin interface.
    测试 ForcePlugin 接口。
    """

    def test_force_plugin_abstract_compute(self):
        """Test that ForcePlugin compute is abstract.
        测试 ForcePlugin compute 是抽象的。
        """
        # Cannot instantiate abstract class with unimplemented abstract method
        # 无法实例化具有未实现的抽象方法的抽象类
        with pytest.raises(TypeError, match="abstract"):
            plugin = ForcePlugin()

    def test_force_plugin_default_attributes(self):
        """Test ForcePlugin default attributes.
        测试 ForcePlugin 默认属性。
        """
        plugin = SimpleForcePlugin()

        assert plugin.name == "simple_force"
        assert plugin.version == "1.0"
        assert isinstance(plugin.description, str)
        assert hasattr(plugin, "results")
        assert plugin.results == {}


class TestEnsemblePluginInterface:
    """Test EnsemblePlugin interface.
    测试 EnsemblePlugin 接口。
    """

    def test_ensemble_plugin_default_op_list(self):
        """Test that EnsemblePlugin provides the runtime op_list attribute."""
        plugin = EnsemblePlugin()

        assert plugin.op_list == ()
        assert plugin.validate() is False

    def test_ensemble_plugin_default_methods(self):
        """Test EnsemblePlugin default optional methods.
        测试 EnsemblePlugin 默认可选方法。
        """
        plugin = SimpleEnsemblePlugin()

        assert plugin.get_conserved_energy(None, None) is None
        assert plugin.get_pressure(None, None) is None

    def test_ensemble_plugin_custom_conserved_energy(self):
        """Test EnsemblePlugin can provide conserved energy.
        测试 EnsemblePlugin 可以提供守恒能量。
        """
        class EnsembleWithEnergy(EnsemblePlugin):
            name = "with_energy"
            version = "1.0"

            def step(self, state, context, dt):
                pass

            def get_conserved_energy(self, state, context):
                return 42.0

        plugin = EnsembleWithEnergy()
        energy = plugin.get_conserved_energy(None, None)

        assert energy == 42.0


class TestPluginWorkflow:
    """Test complete plugin workflows.
    测试完整的插件工作流。
    """

    def test_register_and_retrieve_workflow(self):
        """Test registering and retrieving a plugin.
        测试注册和检索插件。
        """
        register_plugin(SimpleForcePlugin, plugin_type="force")

        # Retrieve via get_plugin
        # 通过 get_plugin 检索
        plugin_class = get_plugin("simple_force", plugin_type="force")
        assert plugin_class is SimpleForcePlugin

        # Also appears in list
        # 也出现在列表中
        plugins = list_plugins()
        assert "simple_force" in plugins["force"]

    def test_multiple_plugin_types_workflow(self):
        """Test handling multiple plugin types.
        测试处理多个插件类型。
        """
        register_plugin(SimpleForcePlugin, plugin_type="force")
        register_plugin(SimpleEnsemblePlugin, plugin_type="ensemble")

        force = get_plugin("simple_force", plugin_type="force")
        ensemble = get_plugin("simple_ensemble", plugin_type="ensemble")

        assert force is SimpleForcePlugin
        assert ensemble is SimpleEnsemblePlugin
        assert force != ensemble

    def test_create_force_model_integrates_with_force_evaluator(self, mock_state):
        """Test force plugins can be created and used at runtime."""
        register_plugin(SimpleForcePlugin, plugin_type="force")

        model = create_force_model("simple_force", 0.25)
        evaluator = ForceEvaluator.from_model(model)
        results = evaluator.compute(
            mock_state, SimulationContext(), properties=[FORCES]
        )

        assert isinstance(model, ForcePlugin)
        assert bool(cp.allclose(results[FORCES], cp.zeros_like(mock_state.local.r) + 0.25))

    def test_create_force_model_keeps_positional_args_separate_from_plugin_type(self):
        """Test positional constructor args do not collide with plugin_type."""
        register_plugin(SimpleForcePlugin, plugin_type="force")

        model = create_force_model("simple_force", 0.5)

        assert model.value == 0.5

    def test_create_custom_step_ensemble_runs(self, mock_state):
        """Test custom-step ensemble plugins can be created and stepped."""
        register_plugin(SimpleEnsemblePlugin, plugin_type="ensemble")
        ensemble = create_ensemble("simple_ensemble")

        ensemble.step(mock_state, SimulationContext(), dt=0.1)

        assert isinstance(ensemble, EnsemblePlugin)
        assert ensemble.op_list == ()

    def test_create_operator_splitting_ensemble_reuses_base_step(self, mock_state):
        """Test op_list-only plugins can reuse Ensemble.step."""
        class ShiftOp:
            required_properties = ()
            required_extensions = ()
            modifies = ("r",)

            def apply(self, state, context, dt):
                state.local.r += dt

        class SplitEnsemblePlugin(EnsemblePlugin):
            name = "split_ensemble"
            op_list = ((ShiftOp(), 1.0),)

        register_plugin(SplitEnsemblePlugin, plugin_type="ensemble")
        ensemble = create_ensemble("split_ensemble")
        r0 = mock_state.local.r.copy()

        ensemble.step(mock_state, SimulationContext(), dt=0.2)

        assert bool(cp.allclose(mock_state.local.r, r0 + 0.2))

    def test_create_ensemble_rejects_noop_default(self):
        """Test empty op_list with inherited step is rejected at factory time."""
        class NoOpEnsemblePlugin(EnsemblePlugin):
            name = "noop_ensemble"

        register_plugin(NoOpEnsemblePlugin, plugin_type="ensemble")

        with pytest.raises(ValueError, match="override step.*op_list"):
            create_ensemble("noop_ensemble")

    def test_created_ensemble_integrates_with_simulation_initialize(self, mock_state):
        """Test created ensemble plugins satisfy Simulation initialization."""
        register_plugin(SimpleEnsemblePlugin, plugin_type="ensemble")
        ensemble = create_ensemble("simple_ensemble")
        sim = Simulation(
            mock_state,
            SimulationContext(),
            dt=0.1,
            initializer=[],
            ensemble=ensemble,
        )

        sim.initialize()

        assert sim._initialized is True
