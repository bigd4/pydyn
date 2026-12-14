"""Live force dispatch for a bead property, used to validate bead packet cache keys."""
from dataclasses import dataclass
from typing import Any

from ...forces.composite import LinearCombinationForceModel, _EXECUTION_ORIGINALS
from ...forces.evaluator import ForceEvaluator, _checked_force_registry
from ...forces.properties import POTENTIAL_ENERGY


@dataclass(frozen=True, eq=False)
class RouteMember:
    path: tuple
    role: str
    owner: Any
    configuration: tuple = ()


@dataclass(frozen=True, eq=False)
class PropertyRoute:
    property: str
    model: Any  # Direct selection, before any transformation or composition.
    members: tuple


def _declares_forwarding(node):
    # A subclass that replaces the implementation needs its own declaration.
    return getattr(node, "__dict__", {}).get(
        "bead_route_passthrough", vars(type(node)).get("bead_route_passthrough")) is True


def _selected_child(model_for, prop):
    try:
        return model_for(prop)
    except (KeyError, NotImplementedError):
        return None


def describe_force_routes(evaluator, properties, *, check_capabilities=False):
    """Resolve requested routes and preserve layers that affect provider values."""
    registry = _checked_force_registry(evaluator)
    children = {}

    def declared_children(node, providers):
        if id(node) not in children:
            declared = providers()
            children[id(node)] = tuple(declared) if declared is not None else ()
        return children[id(node)]

    def visit(node, prop, path, ancestors):
        if node is None or id(node) in ancestors:
            return [RouteMember(path, "unresolved", node)]
        ancestors = ancestors | {id(node)}
        if isinstance(node, ForceEvaluator):
            current = registry if node is evaluator else _checked_force_registry(node)
            if current is None:
                return [RouteMember(path, "unresolved", node)]
            if check_capabilities:
                try:
                    current.validate_properties((prop,))
                except (KeyError, ValueError):
                    return [RouteMember(path, "unresolved", node)]
            try:
                model = current.model_for(prop)
            except KeyError:
                model = None
            return [RouteMember(path, "dispatch", node)] + visit(
                model, prop, path + ("registry",), ancestors)
        if isinstance(node, LinearCombinationForceModel):
            if type(node) is not LinearCombinationForceModel or any(
                name in vars(node) or getattr(type(node), name) is not original
                for name, original in _EXECUTION_ORIGINALS.items()
            ):
                return [RouteMember(path, "unresolved", node)]
            weights = tuple(node.weights.items())
            members = [RouteMember(path, "sum", node, (weights, node.retain_component_energy))]
            for index, (name, child) in enumerate(node.components.items()):
                component_path = path + (index, name)
                members.extend(visit(child, prop, component_path, ancestors))
                if node.retain_component_energy and prop != POTENTIAL_ENERGY:
                    members.extend(visit(child, POTENTIAL_ENERGY,
                                         component_path + ("retained_energy",), ancestors))
            return members

        model_for = getattr(node, "model_for", None)
        if not callable(model_for):
            model_for = getattr(getattr(node, "registry", None), "model_for", None)
        providers = getattr(node, "providers", None)
        if not callable(model_for) and not callable(providers):
            return [RouteMember(path, "model", node)]
        if callable(model_for):
            child = _selected_child(model_for, prop)
        else:
            entries = declared_children(node, providers)
            child = entries[0] if len(entries) == 1 else None
        if child is node:
            return [RouteMember(path, "model", node)]
        role = "forward" if _declares_forwarding(node) else "transform"
        return [RouteMember(path, role, node)] + visit(child, prop, path + ("child",), ancestors)

    routes = []
    for prop in properties:
        members = tuple(visit(evaluator, prop, (), set()))
        model = members[1].owner if registry is not None and len(members) > 1 else evaluator
        routes.append(PropertyRoute(prop, model, members))
    return registry, tuple(routes)



def same_force_routes(previous, current):
    """Compare materialized routing snapshots after a callback read mutable metadata."""
    if len(previous) != len(current):
        return False
    for old, new in zip(previous, current):
        if (old.property != new.property or old.model is not new.model
                or len(old.members) != len(new.members)):
            return False
        for left, right in zip(old.members, new.members):
            if (left.owner is not right.owner or left.role != right.role
                    or left.path != right.path or left.configuration != right.configuration):
                return False
    return True
