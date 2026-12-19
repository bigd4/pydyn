"""Opt-in single-force-evaluation Velocity-Verlet fast path."""

from __future__ import annotations

import cupy as cp

from ...constants import Constants
from ...forces.properties import FORCES
from ...forces.cache import GEOMETRY_FIELDS, fields_intersect, copy_key, exact_equal
from .base import Ensemble
from ._cupy_kernels import kick_drift_fp64, momentum_update_fp64


class OptimizedVelocityVerlet(Ensemble):
    """Velocity-Verlet with an explicit geometry-only force contract.

    The standard operator composition asks the force provider twice per step
    and relies on provider-side state comparison to skip the first evaluation.
    This opt-in path retains the previous step's final force directly, so one
    real force evaluation and no redundant cache comparison occur per step.

    It is intentionally limited to a single default provider declaring
    ``geometry_only=True``, with no constraints and no simulation hooks. It is
    therefore suitable for physical NVE benchmarks and production runs, but
    not for history/step-dependent bias forces or callback-driven sampling.
    """

    required_properties = (FORCES,)
    required_extensions = ()
    reads = ("atom.momentum", "atom.position", "atom.mass")
    modifies = ("atom.momentum", "atom.position")
    op_list = ()

    def __init__(self, force_evaluator):
        registry = force_evaluator.registry
        provider = registry.default_model
        if provider is None or registry._providers:
            raise ValueError(
                "OptimizedVelocityVerlet requires one default force provider"
            )
        if not getattr(provider, "geometry_only", False):
            raise ValueError(
                "The force provider must explicitly declare geometry_only=True"
            )
        self.force_evaluator = force_evaluator
        self._current_forces = None
        self._force_state = None
        self._force_parameters = None

    def invalidate_forces(self):
        """Call after editing geometry/species/cell outside this integrator.

        Read-only observers and momentum changes do not need invalidation.
        Geometry-changing observers should use the standard integrator.
        """
        self._current_forces = None
        self._force_state = None
        self._force_parameters = None

    def on_state_modified(self, fields):
        if fields_intersect(fields, GEOMETRY_FIELDS | {"n_global"}):
            self.invalidate_forces()

    def begin_run(self):
        """Open a provider batch so device checks can flush once per run."""
        self.force_evaluator.begin_batch()

    def end_run(self):
        """Flush pending provider checks before ``Simulation.run`` returns."""
        self.force_evaluator.end_batch()

    def step(self, state, context, dt, *, hooks=()):
        if hooks:
            raise ValueError("OptimizedVelocityVerlet does not support hooks")
        if context.constraints:
            raise ValueError("OptimizedVelocityVerlet does not support constraints")
        atoms = state.local
        if not (
            isinstance(atoms.r, cp.ndarray)
            and isinstance(atoms.p, cp.ndarray)
            and isinstance(atoms.m, cp.ndarray)
            and atoms.r.dtype == atoms.p.dtype == atoms.m.dtype == cp.float64
            and atoms.r.shape == atoms.p.shape == (atoms.n_owned, 3)
            and atoms.m.shape == (atoms.n_owned,)
            and atoms.r.device.id == atoms.p.device.id == atoms.m.device.id
        ):
            raise ValueError("OptimizedVelocityVerlet requires FP64 CuPy r/p/m")

        provider = self.force_evaluator.registry.default_model
        parameter_key = getattr(provider, "cache_parameter_key", lambda: ())
        parameters = (id(provider), state.local.n_owned, parameter_key())
        if self._force_state is not state or not exact_equal(self._force_parameters, parameters):
            self.invalidate_forces()
        if self._current_forces is None:
            self._current_forces = self.force_evaluator.compute(
                state, context, properties=[FORCES]
            )[FORCES].copy()
            self._force_state = state
        # A failed drift/force/kick leaves no force valid for retrying this state.
        self._force_state = None
        half_scale = 0.5 * dt * Constants.e_to_mv2
        kick_drift_fp64(self._current_forces, state.local.m[:, None], half_scale, dt, state.local.p, state.local.r)
        self._current_forces = self.force_evaluator.compute_fresh(
            state, context, properties=[FORCES]
        )[FORCES].copy()
        momentum_update_fp64(self._current_forces, half_scale, state.local.p)
        self._force_parameters = copy_key(parameters)
        self._force_state = state


__all__ = ["OptimizedVelocityVerlet"]
