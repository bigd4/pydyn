"""Read-only operator probes expose each physical NPT boundary before projection."""
import cupy as cp
import pytest

from pydyn import ForceEvaluator
from pydyn.dynamics import Operator
from tests._ordered_npt import assert_frame, reference_frames, snapshot, split_simulation
from tests.test_force_cache import CountingForceModel


@pytest.mark.parametrize("backend", [None, "checked", "auto", "device"])
def test_npt_substeps_with_readonly_probes(mock_state, backend):
    if backend == "device":
        pytest.importorskip("pydyn.dynamics._native_npt")
        if cp.__version__ != "13.6.0":
            pytest.skip("Pressure graph capture requires the verified CuPy 13.6.0 LU interface")
    frames = []

    class Probe(Operator):
        modifies = ()

        def apply(self, state, context, dt):
            frames.append(snapshot(state))

    mock_state.local.p[:] = cp.asarray([[5., 3., 7.], [1., -2., 4.], [3., 5., -6.]])
    mock_state.local.m[:] = cp.asarray([1., 2., 3.])
    sim = split_simulation(mock_state, ForceEvaluator.from_model(CountingForceModel()))
    probe = Probe()
    ops = sim.ensemble.op_list
    ops[:] = [entry for original in ops for entry in (original, (probe, 1.))]
    sim.initialize()
    expected = reference_frames(sim.state, lambda r, box: (-r.copy(), -r.T @ r))
    if backend:
        report = sim.prepare(backend=backend)
        if backend == "device":
            assert report["execution_type"] == "hybrid", report
        if backend == "checked":
            assert not report["optimized"] and not report["captured"]
    sim.step()
    frames.append(snapshot(sim.state))
    for actual, reference in zip(frames, expected, strict=True):
        assert_frame(actual, reference)
