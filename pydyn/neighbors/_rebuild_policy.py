"""Scope neighbor checks to force calls that visit independent geometries."""

from contextlib import contextmanager
from contextvars import ContextVar


geometry_check_required = ContextVar("neighbor_geometry_check_required", default=False)


@contextmanager
def check_independent_geometries(count):
    """Use the build geometry to decide reuse when a force call visits multiple states."""
    if count <= 1:
        yield
        return
    token = geometry_check_required.set(True)
    try:
        yield
    finally:
        geometry_check_required.reset(token)
