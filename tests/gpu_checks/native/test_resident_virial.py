"""Kinetic virial capture checks against the installed FP64 BLAS implementations."""

import cupy as cp
import numpy as np
import pytest

from pydyn.dynamics import _resident_virial as virial
from pydyn.dynamics._resident_execution import CapturedSegment


@pytest.mark.parametrize("n", [32000, 100000])
def test_split_k_workspace_keeps_fp64_blas_results(n):
    native = pytest.importorskip("pydyn.dynamics._native_npt")
    blas = native.CaptureBlas()
    with cp.cuda.Stream(non_blocking=True) as stream:
        workspace = virial.verified_workspace(blas, n)
        if workspace is None:
            pytest.skip("Installed BLAS or extension did not verify a private workspace")
        assert workspace.nbytes == 4 * 1024 * 1024
        rng = np.random.default_rng(41)
        p = cp.asarray(rng.standard_normal((n, 3)))
        velocity = p / cp.asarray(rng.uniform(1., 25., (n, 1)))
        out = cp.empty((3, 3))

        def drive():
            blas.kinetic_workspace(p.data.ptr, velocity.data.ptr, out.data.ptr, n,
                                   cp.cuda.get_current_stream().ptr,
                                   workspace.data.ptr, workspace.nbytes)
            return workspace

        segment = CapturedSegment(native, drive, drive)
        p *= .125
        segment.graph.launch(stream)
        cp.testing.assert_array_equal(out.view(cp.uint64), (p.T @ velocity).view(cp.uint64))


def test_workspace_rejection_retains_regular_blas():
    native = pytest.importorskip("pydyn.dynamics._native_npt")
    assert virial.verified_workspace(object(), 100000) is None
    assert virial.verified_workspace(native.CaptureBlas(), 6400) is None

    class Mismatch:
        def __init__(self):
            self.kinetic = native.CaptureBlas().kinetic

        def kinetic_workspace(self, p, velocity, out, n, stream, workspace, size):
            cp.cuda.runtime.memsetAsync(out, 0, 9 * 8, stream)

    assert virial.verified_workspace(Mismatch(), 32000) is None


def test_pressure_drive_preserves_cell_bits_and_units():
    from pydyn.constants import Constants

    native = pytest.importorskip("pydyn.dynamics._native_npt")
    with cp.cuda.Stream(non_blocking=True) as stream:
        box = cp.eye(3, dtype=cp.float64)
        raw, kinetic, lu = (cp.zeros_like(box) for _ in range(3))

        def prepare():
            virial.prepare_drive(raw, box, Constants.mv2_to_e, kinetic, lu)

        segment = CapturedSegment(native, prepare, prepare)
        box[:] = cp.asarray([[9., -0., .25], [0., 8., -.125], [0., 0., 7.]])
        raw[:] = cp.asarray(np.random.default_rng(123).normal(size=(3, 3)))
        segment.graph.launch(stream)
        cp.testing.assert_array_equal(lu.view(cp.uint64), box.view(cp.uint64))
        expected = raw * Constants.mv2_to_e
        cp.testing.assert_array_equal(kinetic.view(cp.uint64), expected.view(cp.uint64))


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
