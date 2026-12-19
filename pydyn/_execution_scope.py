"""Trajectory scope is independent of the optimization backend and live arrays."""

from inspect import getattr_static


SINGLE_GPU = "single_gpu"


def bind_scope(scope):
    """Select a supported scope without creating a communicator or probing devices."""
    if not isinstance(scope, str) or scope != SINGLE_GPU:
        raise ValueError(f"Unsupported execution_scope {scope!r}. Only {SINGLE_GPU!r} is available")
    return SINGLE_GPU


def check_components(scope, components):
    """Visit configured owners once, including children exposed by built-in wrappers."""
    seen = {}
    missing = object()

    def check(component):
        if component is None or id(component) in seen:
            return
        seen[id(component)] = component
        # A dynamic proxy's __getattr__ is not an explicit capability declaration.
        if getattr_static(component, "supported_execution_scopes", missing) is missing:
            supported = (SINGLE_GPU,)
        else:
            supported = component.supported_execution_scopes
            if not isinstance(supported, (tuple, list, set, frozenset)) or not all(
                isinstance(value, str) for value in supported
            ):
                raise TypeError("supported_execution_scopes must be a collection of scope names")
        if scope not in supported:
            raise ValueError(f"{type(component).__name__} does not support execution_scope={scope!r}")
        children = getattr(type(component), "_scope_components", None)
        if children is not None:
            for child in children(component):
                check(child)

    for component in components:
        check(component)


def check_registrations(scope, previous, current):
    """Check only new owners. Keep references to avoid equality and recycled IDs."""
    if not current:
        return ()
    if len(current) == len(previous) and all(a is b for a, b in zip(current, previous)):
        return previous
    snapshot = tuple(current)
    known = {id(item) for item in previous}
    check_components(scope, (item for item in snapshot if id(item) not in known))
    return snapshot
