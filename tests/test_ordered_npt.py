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


@pytest.mark.parametrize("native", [False, True])
def test_auto_npt_repeated_operators_at_dispatch_boundaries(monkeypatch, native):
    """Use the same kick, drive and chain objects on both sides of the drift."""
    from ase.calculators.emt import EMT
    from pydyn import TargetStress
    from pydyn.dynamics import BarostatConfig, _execution
    from tests.test_npt_emt import make_copper_simulation
    from tools._native_execution_reference import native_path

    sim = make_copper_simulation(target_stress=TargetStress.constant(dict.fromkeys("xyz", 0.)),
                                 barostat=BarostatConfig.aniso(.1))
    sim.state.local.r[0, 0] += .015
    ops = sim.ensemble.op_list
    ops[0][0].ploop = ops[1][0].tloop = 2
    ops[6:] = reversed(ops[:4])
    sim.initialize()
    atoms = sim.state.to_atoms()
    atoms.calc = EMT()

    def packet(r, box):
        atoms.set_cell(box)
        atoms.set_positions(r)
        return atoms.get_forces(), -atoms.get_volume() * atoms.get_stress(voigt=False)

    expected = reference_frames(sim.state, packet, split=False)
    # Observe after selection. Inserting Probe operators would disable fusion.
    frames = []
    compile_executor = _execution.compile_executor

    def trace(apply):
        def record(state, context, dt):
            apply(state, context, dt)
            frames.append(snapshot(state))
        return record

    def observe(nodes, validate):
        return compile_executor([(trace(call), *args) for call, *args in nodes], validate)

    monkeypatch.setattr(_execution, "compile_executor", observe)
    with native_path(native):
        sim.prepare(backend="auto")
    plan = sim._execution_plan
    fragment = plan.nodes[3][0]
    assert fragment.sources == plan.program[3:5]
    if plan.native_executor is not None:
        for i in (5, 6):
            assert plan.nodes[i - 1][0] is fragment.native_nodes[plan.program[i]]
    sim.step()
    if plan.chain_executors:
        assert [node.call_count for node in plan.chain_executors] == [1] * 4
    # The fused drift publishes its kick momentum together with the new positions.
    frames.append(snapshot(sim.state))
    for actual, reference in zip(frames, expected[:3] + expected[4:], strict=True):
        assert_frame(actual, reference)
