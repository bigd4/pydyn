"""Live force dispatch for a bead property, shared by caching and checkpoint provenance."""
from dataclasses import dataclass
from typing import Any

from ...forces.composite import LinearCombinationForceModel, _EXECUTION_ORIGINALS
from ...forces.evaluator import ForceEvaluator, ForceRegistry, _checked_force_registry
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


def describe_force_routes(evaluator, properties, *, bead_wrappers=False, inspect_candidates=False,
                          check_capabilities=False, variable_cell=False):
    """Resolve only requested properties and retain every layer that changes their values.

    A custom adapter can explicitly declare pure dispatch with
    `bead_route_passthrough = True`. Its model_for(property), or a single
    providers() entry, identifies the live child. Additional declared dependencies
    and parameter keys still apply. Ambiguous or overridden routing stays opaque.
    Safety checks may inspect declared candidates behind an unresolved route.
    Those candidates never establish dispatch for caching or execution.
    When rechecking a cached route, an unavailable registry property forces
    scalar dispatch so that the actual adapter can handle or reject the request.
    """
    if variable_cell:
        bead_wrappers = inspect_candidates = True
    registry = _checked_force_registry(evaluator)
    children = {}

    def declared_children(node, providers):
        if id(node) not in children:
            declared = providers()
            children[id(node)] = tuple(declared) if declared is not None else ()
        return children[id(node)]

    def unresolved(node, prop, path, ancestors, candidates):
        members = [RouteMember(path, "unresolved", node)]
        for index, child in enumerate(candidates):
            members.extend(visit(child, prop, path + ("candidate", index), ancestors))
        return members

    def visit(node, prop, path, ancestors):
        if node is None or id(node) in ancestors:
            return [RouteMember(path, "unresolved", node)]
        ancestors = ancestors | {id(node)}
        if bead_wrappers:
            from .beadforce import BeadForceEvaluator, _original_bead_routing

            if callable(getattr(node, "bias_component_name", None)):
                return [RouteMember(path, "bias", node)]
            if (variable_cell and isinstance(node, (BeadForceEvaluator, ForceEvaluator))
                    and type(node) not in (BeadForceEvaluator, ForceEvaluator)
                    and _declares_forwarding(node)):
                model_for = getattr(node, "model_for", None)
                child = _selected_child(model_for, prop) if callable(model_for) else None
                if child is not None and child is not node:
                    return [RouteMember(path, "forward", node)] + visit(
                        child, prop, path + ("child",), ancestors)
            if isinstance(node, BeadForceEvaluator):
                role = "dispatch" if _original_bead_routing(node) else "unresolved"
                if role == "unresolved" and variable_cell:
                    providers = getattr(node, "providers", None)
                    candidates = declared_children(node, providers) if callable(providers) else ()
                    return unresolved(node, prop, path, ancestors,
                                      (*candidates, getattr(node, "_evaluator", None)))
                return [RouteMember(path, role, node)] + visit(
                    node._evaluator, prop, path + ("beads",), ancestors)
        if isinstance(node, ForceEvaluator):
            current = registry if node is evaluator else _checked_force_registry(node)
            if current is None:
                candidates = ()
                if inspect_candidates:
                    providers = getattr(node, "providers", None)
                    if callable(providers):
                        candidates = declared_children(node, providers)
                    # An override can omit registered models still reachable by scalar routing.
                    if (type(getattr(node, "registry", None)) is ForceRegistry
                            and getattr(providers, "__func__", None) is not ForceEvaluator.providers):
                        candidates = (*candidates, *ForceEvaluator.providers(node))
                return unresolved(node, prop, path, ancestors, candidates)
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
                candidates = node.components.values() if inspect_candidates else ()
                return unresolved(node, prop, path, ancestors, candidates)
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
            inner = getattr(node, "evaluator", None) if bead_wrappers else None
            if inner is not None:
                return [RouteMember(path, "transform", node)] + visit(
                    inner, prop, path + ("evaluator",), ancestors)
            return [RouteMember(path, "model", node)]
        if callable(model_for):
            child = _selected_child(model_for, prop)
        else:
            entries = declared_children(node, providers)
            child = entries[0] if len(entries) == 1 else None
        if child is None and inspect_candidates and callable(providers):
            return unresolved(node, prop, path, ancestors, declared_children(node, providers))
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


def centroid_bias_name(evaluators, *, variable_cell=False):
    """Find a routed centroid bias, optionally including candidates on unresolved routes."""
    from ...forces.properties import FORCES, VIRIAL
    seen = set()
    for evaluator in evaluators:
        if evaluator is None or id(evaluator) in seen:
            continue
        seen.add(id(evaluator))
        properties = getattr(evaluator, "properties", (FORCES, POTENTIAL_ENERGY, VIRIAL))
        _, routes = describe_force_routes(
            evaluator, properties, bead_wrappers=True, variable_cell=variable_cell
        )
        for route in routes:
            for member in route.members:
                if member.role == "bias":
                    return member.owner.bias_component_name()
    return None
