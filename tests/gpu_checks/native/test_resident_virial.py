"""Kinetic virial capture checks against the installed FP64 BLAS implementations."""

import cupy as cp
import numpy as np
import pytest

from pydyn.dynamics import _resident_virial as virial
from pydyn.dynamics._resident_execution import CapturedSegment


@pytest.mark.parametrize("n", [64, 100, 1000, 2500, 6400, 6401])
def test_ordered_kinetic_capture(n):
    native = pytest.importorskip("pydyn.dynamics._native_npt")
    blas = native.CaptureBlas()
    rng = np.random.default_rng(831)
    with cp.cuda.Stream(non_blocking=True) as stream:
        parts = virial.select(blas, n)
        if parts is None:
            pytest.skip("Active BLAS uses a different reduction for this shape")
        p = cp.ones((n, 3), dtype=cp.float64)
        mass = cp.asarray(rng.uniform(.1, 10., n))
        out = cp.empty((3, 3), dtype=cp.float64)
        expected = cp.empty_like(out)

        def drive():
            velocity = p / mass[:, None]
            virial.kinetic(p, velocity, out, parts)
            return velocity

        segment = CapturedSegment(native, drive, drive)
        for scale in (1., 1.e-6, 1.e6):
            p[:] = cp.asarray(rng.standard_normal(p.shape)) * scale
            segment.graph.launch(stream)
            velocity = p / mass[:, None]
            blas.kinetic(p.data.ptr, velocity.data.ptr, expected.data.ptr, n, stream.ptr)
            cp.testing.assert_array_equal(out.view(cp.uint64), expected.view(cp.uint64))
            cp.testing.assert_array_equal(out.view(cp.uint64), (p.T @ velocity).view(cp.uint64))


def test_kinetic_probe_rejects_unsupported_reductions(monkeypatch):
    native = pytest.importorskip("pydyn.dynamics._native_npt")
    blas = native.CaptureBlas()
    assert virial.select(blas, 63) is None
    assert virial.select(blas, 9217) is None

    def incompatible(p, velocity, out, parts):
        out.fill(0.)

    monkeypatch.setattr(virial, "kinetic", incompatible)
    assert virial.select(blas, 100) is None
