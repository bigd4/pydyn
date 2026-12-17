"""NVT diagnostics at real pyGAS metadynamics deposition boundaries."""
import cupy as cp
import numpy as np
import pytest
import torch

from pydyn.dynamics import NVTNoseHoover
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY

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
        for name in ("r", "p", "box"):
            cp.testing.assert_array_equal(getattr(sim.state, name), getattr(control.state, name))
        for name in ("eta", "p_eta", "Q"):
            cp.testing.assert_array_equal(getattr(sim.state.nh_thermostat, name),
                                          getattr(control.state.nh_thermostat, name))

    assert seen == [2, 4]
    assert unobserved.requests == [(FORCES,)] * 10
    assert physical.requests == ([(FORCES,)] * 4 + [(POTENTIAL_ENERGY,)]) * 2 + [(FORCES,)] * 2
