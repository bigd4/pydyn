"""Lazily imported CuPy kernels for the lightweight ensemble core."""

import cupy as cp


position_update_fp64 = cp.ElementwiseKernel(
    "float64 p, float64 m, float64 dt",
    "float64 r",
    "r += dt * p / m",
    "pydyn_position_update_fp64",
)

momentum_update_fp64 = cp.ElementwiseKernel(
    "float64 force, float64 scale",
    "float64 p",
    "p += scale * force",
    "pydyn_momentum_update_fp64",
)


kick_drift_fp64 = cp.ElementwiseKernel(
    "float64 force, float64 m, float64 scale, float64 dt",
    "float64 p, float64 r",
    "p += scale * force; r += dt * p / m;",
    "pydyn_kick_drift_fp64",
)


def is_cupy_fp64(*values):
    return all(
        isinstance(value, cp.ndarray) and value.dtype == cp.float64
        for value in values
    )


__all__ = ["position_update_fp64", "momentum_update_fp64", "kick_drift_fp64", "is_cupy_fp64"]
