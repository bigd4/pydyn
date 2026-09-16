"""Plugin and extension system for PyDyn extensibility.
PyDyn 可扩展性的插件和扩展系统。

This module provides base classes and utilities for extending PyDyn with
custom force models and ensemble integrators through a plugin architecture.
/ 此模块为通过插件架构使用自定义力模型和系综积分器
扩展 PyDyn 提供基类和实用程序。
"""
import inspect
from typing import Dict, Type, Optional, Any
from abc import ABC, abstractmethod

from .dynamics.ensembles.base import Ensemble
from .forces.base import ForceModel


# Global plugin registry
# 全局插件注册表
_force_plugins: Dict[str, Type[Any]] = {}
_ensemble_plugins: Dict[str, Type[Any]] = {}
_PLUGIN_REGISTRIES = {
    "force": _force_plugins,
    "ensemble": _ensemble_plugins,
}


class ForcePlugin(ForceModel, ABC):
    """Base class for custom force model plugins.
    自定义力模型插件的基类。

    Subclass this to create custom force models that can be registered and
    used within PyDyn simulations. Force plugins encapsulate potential
    energy calculations, atomic forces, and related properties.
    / 子类化以创建可在 PyDyn 模拟中注册和使用的自定义力模型。
    力插件封装势能计算、原子力和相关属性。

    Example:
        class MyCustomForceModel(ForcePlugin):
            name = "custom_force"
            version = "1.0"

            def compute(self, state, context, properties=None):
                # Implementation of force calculation
                pass
    """

    name: str = None  # Must be overridden in subclass
    # 必须在子类中覆盖
    version: str = "1.0"  # Plugin version
    # 插件版本
    description: str = ""  # Human-readable description
    # 人类可读的描述

    @abstractmethod
    def compute(self, state: Any, context: Any, properties: Optional[list] = None) -> None:
        """Compute forces and properties for the system.
        计算系统的力和属性。

        This method must be implemented to compute forces, potential energy,
        virials, or other properties as specified in the properties list.
        / 必须实现此方法以计算力、势能、维里或 properties
        列表中指定的其他属性。

        Args:
            state: Current simulation state with positions, momenta, etc.
                / 当前模拟状态（包含位置、动量等）。
            context: Simulation context with cell, temperature, etc.
                / 模拟环境（包含盒、温度等）。
            properties: Optional list of properties to compute.
                If None, compute all available properties.
                / 要计算的可选属性列表。如果为 None，则计算所有可用属性。
        """
        pass

    def validate(self) -> bool:
        """Validate plugin configuration and compatibility.
        验证插件配置和兼容性。

        Override this method to perform custom validation. Return False
        if the plugin cannot be used in the current environment.
        / 重写此方法以执行自定义验证。如果插件不能在当前环境中使用，
        则返回 False。

        Returns:
            True if plugin is valid and usable. / 如果插件有效且可用则为 True。
        """
        return self.name is not None


class EnsemblePlugin(Ensemble, ABC):
    """Base class for custom ensemble integrator plugins.
    自定义系综积分器插件的基类。

    Subclass this to create custom ensemble integrators (e.g., NVT, NPT,
    spin systems) that can be registered and used within PyDyn. Plugins can
    either override step() directly or provide op_list and reuse Ensemble.step().
    / 子类化以创建可在 PyDyn 中注册和使用的自定义系综积分器
    （例如 NVT、NPT、自旋系统）。

    Example:
        class MyCustomEnsemble(EnsemblePlugin):
            name = "custom_ensemble"
            version = "1.0"

            def __init__(self, force_model, parameters):
                self.force_model = force_model
                # Initialize with parameters

            def step(self, state, context, dt):
                # Implementation of integration step
                pass

        class MySplitEnsemble(EnsemblePlugin):
            name = "custom_split"
            op_list = ((my_operator, 1.0),)
    """

    name: str = None  # Must be overridden in subclass
    # 必须在子类中覆盖
    version: str = "1.0"  # Plugin version
    # 插件版本
    description: str = ""  # Human-readable description
    # 人类可读的描述
    op_list = ()

    def validate(self) -> bool:
        """Validate plugin configuration and compatibility.
        验证插件配置和兼容性。
        """
        return self.name is not None


def _registry_for(plugin_type: str) -> Dict[str, Type[Any]]:
    """Return the registry for a supported plugin type."""
    try:
        return _PLUGIN_REGISTRIES[plugin_type]
    except KeyError as exc:
        raise ValueError(
            f"Invalid plugin_type '{plugin_type}'. Must be 'force' or 'ensemble'."
        ) from exc


def _plugin_base_for(plugin_type: str) -> Type[Any]:
    """Return the required base class for a supported plugin type."""
    _registry_for(plugin_type)
    return ForcePlugin if plugin_type == "force" else EnsemblePlugin


def _validate_plugin_class(plugin_class: Type[Any], plugin_type: str) -> str:
    """Validate common plugin metadata and return its registry name."""
    expected_base = _plugin_base_for(plugin_type)
    if not inspect.isclass(plugin_class):
        raise TypeError("plugin_class must be a class")
    if not issubclass(plugin_class, expected_base):
        raise TypeError(
            f"{plugin_type.title()} plugins must inherit from "
            f"{expected_base.__name__}."
        )
    if inspect.isabstract(plugin_class):
        raise TypeError(
            f"Cannot register abstract plugin class {plugin_class.__name__}."
        )
    name = getattr(plugin_class, "name", None)
    if name is None:
        raise ValueError(
            f"Plugin class {plugin_class.__name__} must define a 'name' attribute."
        )
    return name


def register_plugin(
    plugin_class: Type[Any],
    plugin_type: str = "force"
) -> None:
    """Register a force or ensemble plugin.
    注册力或系综插件。

    Plugins must have a unique 'name' attribute and implement the required
    interface for the selected plugin type. Call this function before using a
    plugin by name.
    / 插件必须具有唯一的 'name' 属性，并实现所选插件类型所需接口。
    在按名称使用插件之前调用此函数。
    """
    registry = _registry_for(plugin_type)
    name = _validate_plugin_class(plugin_class, plugin_type)

    if name in registry:
        raise ValueError(f"{plugin_type.title()} plugin '{name}' is already registered.")

    registry[name] = plugin_class


def clear_plugins(plugin_type: str = "all") -> None:
    """Clear registered plugins.
    清空已注册插件。

    Args:
        plugin_type: Type of plugins to clear: "force", "ensemble", or "all".
            / 要清空的插件类型："force"、"ensemble" 或 "all"。
    """
    if plugin_type == "all":
        for registry in _PLUGIN_REGISTRIES.values():
            registry.clear()
        return
    _registry_for(plugin_type).clear()


def list_plugins(plugin_type: str = "all") -> Dict[str, Dict[str, str]]:
    """List all registered plugins.
    列出所有已注册的插件。

    Args:
        plugin_type: Type of plugins to list: "force", "ensemble", or "all".
            / 要列出的插件类型："force"、"ensemble" 或 "all"。

    Returns:
        Dictionary mapping plugin names to metadata (name, version, description).
        / 将插件名称映射到元数据（名称、版本、描述）的字典。
    """
    if plugin_type == "all":
        selected = _PLUGIN_REGISTRIES.items()
    else:
        selected = [(plugin_type, _registry_for(plugin_type))]

    return {
        registry_name: {
            name: {
                "version": getattr(plugin_class, "version", "1.0"),
                "description": getattr(plugin_class, "description", ""),
            }
            for name, plugin_class in registry.items()
        }
        for registry_name, registry in selected
    }


def get_plugin(name: str, plugin_type: str = "force") -> Optional[Type[Any]]:
    """Retrieve a registered plugin by name.
    按名称检索已注册的插件。

    Args:
        name: Name of the plugin. / 插件的名称。
        plugin_type: Type of plugin: "force" or "ensemble".
            / 插件类型："force" 或 "ensemble"。

    Returns:
        The plugin class, or None if not found.
        / 插件类，或如果未找到则返回 None。
    """
    return _registry_for(plugin_type).get(name)


def create_plugin(
    name: str,
    *args,
    plugin_type: str = "force",
    **kwargs,
) -> Any:
    """Instantiate a registered plugin and validate the runtime instance.
    实例化已注册插件并验证运行时实例。
    """
    plugin_class = get_plugin(name, plugin_type=plugin_type)
    if plugin_class is None:
        raise KeyError(f"No {plugin_type} plugin registered with name '{name}'.")

    plugin = plugin_class(*args, **kwargs)
    validate = getattr(plugin, "validate", None)
    if validate is not None and not validate():
        raise ValueError(f"{plugin_type.title()} plugin '{name}' failed validation.")
    if plugin_type == "ensemble":
        _validate_ensemble_runtime(plugin)
    return plugin


def create_force_model(name: str, *args, **kwargs) -> ForcePlugin:
    """Instantiate a registered force plugin."""
    return create_plugin(name, *args, plugin_type="force", **kwargs)


def create_ensemble(name: str, *args, **kwargs) -> EnsemblePlugin:
    """Instantiate a registered ensemble plugin."""
    return create_plugin(name, *args, plugin_type="ensemble", **kwargs)


def _validate_ensemble_runtime(plugin: EnsemblePlugin) -> None:
    """Reject ensemble plugins that would inherit a no-op empty split step."""
    has_custom_step = type(plugin).step is not Ensemble.step
    has_ops = bool(getattr(plugin, "op_list", ()))
    if not has_custom_step and not has_ops:
        raise ValueError(
            f"Ensemble plugin '{plugin.name}' must override step() or define "
            "a non-empty op_list."
        )


__all__ = [
    "ForcePlugin",
    "EnsemblePlugin",
    "register_plugin",
    "clear_plugins",
    "list_plugins",
    "get_plugin",
    "create_plugin",
    "create_force_model",
    "create_ensemble",
]
