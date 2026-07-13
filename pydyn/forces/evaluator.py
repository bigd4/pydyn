"""Force property routing and evaluation helpers.
力属性路由和评估辅助工具。
"""

from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional

from ..protocols import ForceProviderLike


class ForceRegistry:
    """Map requested force properties to provider models.
    将请求的力属性映射到提供这些属性的模型。

    A registry allows one dynamics ensemble to use different providers for
    different quantities, for example atomic forces from an ML potential and
    spin torques from a spin Hamiltonian.
    / registry 允许一个动力学系综为不同物理量使用不同模型，例如原子力来自
    ML 势，自旋力矩来自自旋哈密顿量。
    """

    def __init__(
        self,
        mapping: Optional[Dict[str, ForceProviderLike]] = None,
        default_model: Optional[ForceProviderLike] = None,
    ) -> None:
        self._providers: Dict[str, Any] = {}
        self.default_model = default_model
        if mapping:
            for prop, model in mapping.items():
                self.register(prop, model)

    @classmethod
    def from_model(cls, model: ForceProviderLike) -> "ForceRegistry":
        """Create a registry that routes all properties to one model."""
        return cls(default_model=model)

    def register(self, properties, model: ForceProviderLike) -> None:
        """Register one model for one property or an iterable of properties."""
        if isinstance(properties, str):
            properties = [properties]
        for prop in properties:
            self._providers[prop] = model

    def model_for(self, prop: str) -> ForceProviderLike:
        """Return the model responsible for a property."""
        if prop in self._providers:
            return self._providers[prop]
        if self.default_model is not None:
            return self.default_model
        known = sorted(self._providers)
        raise KeyError(
            f"No force provider registered for property '{prop}'. "
            f"Registered properties: {known}"
        )

    def validate_properties(self, properties: Iterable[str]) -> None:
        """Validate that requested properties can be routed to providers."""
        missing = []
        for prop in properties:
            model = self.model_for(prop)
            if prop in self._providers:
                continue
            implemented = self._declared_properties(model)
            if implemented is not None and prop not in implemented:
                missing.append((prop, model, implemented))
        if missing:
            parts = []
            for prop, model, implemented in missing:
                model_name = model.__class__.__name__
                parts.append(
                    f"'{prop}' from {model_name} "
                    f"(implemented_properties={sorted(implemented)})"
                )
            raise ValueError(
                "Force provider cannot provide required properties: "
                + "; ".join(parts)
            )

    @staticmethod
    def _declared_properties(model: ForceProviderLike) -> Optional[set]:
        """Return subclass-declared implemented_properties, or None if absent."""
        if (
            "implemented_properties" not in getattr(model, "__dict__", {})
            and "implemented_properties" not in model.__class__.__dict__
        ):
            return None
        implemented = getattr(model, "implemented_properties", None)
        if implemented is None:
            return None
        return set(implemented)

    def group_by_model(
        self, properties: Iterable[str]
    ) -> "OrderedDict[ForceProviderLike, List[str]]":
        """Group requested properties by provider while preserving order."""
        grouped: "OrderedDict[ForceProviderLike, List[str]]" = OrderedDict()
        for prop in properties:
            model = self.model_for(prop)
            grouped.setdefault(model, []).append(prop)
        return grouped


class ForceEvaluator:
    """Evaluate requested properties through a ForceRegistry.
    通过 ForceRegistry 评估请求的属性。
    """

    def __init__(self, registry: ForceRegistry) -> None:
        self.registry = registry
        self.results: Dict[str, Any] = {}

    @classmethod
    def from_model(cls, model: ForceProviderLike) -> "ForceEvaluator":
        """Create an evaluator that routes all properties to one model."""
        return cls(ForceRegistry.from_model(model))

    def validate_properties(self, properties: Iterable[str]) -> None:
        """Validate that this evaluator can provide all requested properties."""
        self.registry.validate_properties(properties)

    def compute(
        self,
        state: Any,
        context: Any,
        properties: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compute requested properties and return a merged result dict."""
        if properties is None:
            if self.registry.default_model is None:
                raise ValueError(
                    "ForceEvaluator.compute(properties=None) requires a "
                    "default force model"
                )
            self.registry.default_model.compute(state, context, properties=None)
            self.results = dict(self.registry.default_model.results)
            return self.results

        self.validate_properties(properties)
        grouped = self.registry.group_by_model(properties)
        results: Dict[str, Any] = {}
        for model, props in grouped.items():
            model.compute(state, context, properties=props)
            self._validate_results(model, props)
            for prop in props:
                results[prop] = model.results[prop]
        self.results = results
        return self.results

    @staticmethod
    def _validate_results(model: ForceProviderLike, properties: Iterable[str]) -> None:
        """Validate that a provider returned all explicitly requested results."""
        missing = [prop for prop in properties if prop not in model.results]
        if missing:
            model_name = model.__class__.__name__
            available = sorted(model.results)
            raise ValueError(
                f"{model_name} missing requested results: {missing}. "
                f"Available results: {available}"
            )
