"""NVT diagnostics at real pyGAS metadynamics deposition boundaries."""
import cupy as cp
import numpy as np
import pytest
import torch

from pydyn.dynamics import NVTNoseHoover
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY

from ._frame import assert_frame_equal
from .engine import HarmonicPair, make_sim
from .models import PairMetaD, fixture_config


class _CountingPair(HarmonicPair):
    """The fixture has no cache, so each request is one physical evaluation."""

    def __init__(self):
        super().__init__()
        self.requests = []

    def compute(self, state, context, properties=None):
        self.requests.append(tuple(self.resolve_properties(properties)))
        super().compute(state, context, properties)


def _nvt():
    sim, bias, _ = make_sim(PairMetaD(), fixture_config("metad"), "nvt")
    physical = _CountingPair()
    combined = LinearCombinationForceModel({"physical": physical, "bias": bias})
    sim.ensemble = NVTNoseHoover(.1, ForceEvaluator.from_model(combined))
    return sim, bias.runtime, physical


@pytest.mark.parametrize("prepared", [False, True], ids=["checked", "prepared"])
def test_observation_after_deposition(prepared):
    """Logging NVT energy preserves the committed packet and the next kick.
    沉积后记录 NVT 能量应保留已提交的力和历史，下一步动量不变。
    """
    sim, runtime, physical = _nvt()
    control, reference, unobserved = _nvt()
    seen = []

    def observe(current):
        step = current.step_count
        assert runtime.last_step == step
        assert runtime.state["saved_cv_nums"].item() == step // 2
        assert np.isfinite(current.ensemble.get_conserved_energy(current.state, current.conditions))
        assert physical.requests[-1] == (POTENTIAL_ENERGY,)
        seen.append(step)

    sim.attach(observe, interval=2)
    if prepared:
        sim.prepare()
        control.prepare()
    plan = sim._execution_plan
    for step in (2, 3, 4, 5):
        control.run(step - control.step_count)
        sim.run(step - sim.step_count)
        assert sim._execution_plan is plan
        assert sim.step_count == control.step_count == runtime.last_step == reference.last_step == step
        assert sim.time == control.time
        assert runtime.model_calls == reference.model_calls == step + 1
        assert runtime.revision == reference.revision == step + 1
        torch.testing.assert_close(runtime.state, reference.state, rtol=0, atol=0)
        torch.testing.assert_close(runtime.current, reference.current, rtol=0, atol=0)
        assert_frame_equal(sim.state, control.state)
        for name in ("eta", "p_eta", "Q"):
            cp.testing.assert_array_equal(getattr(sim.state.nh_thermostat, name),
                                          getattr(control.state.nh_thermostat, name))

    assert seen == [2, 4]
    assert unobserved.requests == [(FORCES,)] * 10
    assert physical.requests == ([(FORCES,)] * 4 + [(POTENTIAL_ENERGY,)]) * 2 + [(FORCES,)] * 2


@pytest.mark.parametrize("legacy", [False, True], ids=["linear", "legacy"])
def test_public_snapshots_across_deposition_and_restore(tmp_path, legacy):
    """Even after invalidation, read the old-history packet and preserve the next kick.
    沉积后即便缓存失效也须读取沉积前的结果，恢复后的首次动量更新保持一致。
    """
    def make():
        sim, bias, physical = make_sim(PairMetaD(), fixture_config("metad"), "nvt")
        if not legacy:
            mixed = LinearCombinationForceModel({"physical": physical, "bias": bias})
            sim.ensemble = NVTNoseHoover(.1, ForceEvaluator.from_model(mixed))
        sim.ensemble.force_evaluator.registry.default_model.set_weights({"physical": 1., "bias": .5})
        return sim, bias.runtime

    def read(sim):
        return [getter(component="bias") for getter in
                (sim.get_forces, sim.get_potential_energy, sim.get_virial)]

    observed, runtime = make()
    quiet, reference = make()
    samples = []

    def record(sim):
        samples.append(read(sim))
        sim.get_forces(component="bias").fill(0.)
        sim.get_forces().fill(0.)

    observed.attach(record, interval=2)
    with pytest.raises(RuntimeError, match="initialization"):
        observed.get_forces()
    assert runtime.model_calls == 0
    observed.prepare()
    quiet.prepare()
    for step in (2, 4):
        quiet.run(2)
        observed.run(2)
        assert runtime.state["saved_cv_nums"].item() == step // 2
        observed.invalidate_caches()
        expected = [reference.current[key].detach().cpu().numpy() for key in ("forces", "bias", "virial")]
        expected[2] = expected[2][[0, 3, 4, 6, 1, 5, 7, 8, 2]].reshape(3, 3)
        for values in (samples[-1], read(observed)):
            for value, target in zip(values, expected):
                np.testing.assert_array_equal(value.get(), target)
        cp.testing.assert_array_equal(observed.get_forces(),
                                      observed.get_forces(component="physical") + .5 * samples[-1][0])
        assert runtime.model_calls == runtime.revision == step + 1
        torch.testing.assert_close(runtime.state, reference.state, atol=0, rtol=0)
        assert_frame_equal(observed.state, quiet.state)

    path = observed.save_checkpoint(tmp_path / "deposited.npz")
    resumed, restored = make()
    resumed.restore_checkpoint(path)
    for value, target in zip(read(resumed), samples[-1]):
        cp.testing.assert_array_equal(value, target)
    assert restored.model_calls == 0
    resumed.prepare()
    resumed.step()
    quiet.step()
    assert restored.model_calls == 1
    assert_frame_equal(resumed.state, quiet.state)
    torch.testing.assert_close(restored.state, reference.state, atol=0, rtol=0)

    # A trajectory edit cannot be interpreted as another sampling event.
    resumed.state.local.r[0, 0] += .01
    with pytest.raises(ValueError, match="Geometry changed"):
        resumed.get_forces()
    assert restored.model_calls == 1 and restored.last_step == 5
