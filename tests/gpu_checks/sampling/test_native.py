"""Python-defined CVs use the same runtime contract as deployed artifacts."""
import cupy as cp
import pytest
import torch

from .models import PairCV, PairUmbrella, PairMetaD, PairOPES, fixture_config, MODES
from .engine import make_sim


def model_for(mode):
    cls = {"cvonly": PairCV, "static": PairUmbrella, "opes": PairOPES}.get(mode)
    return cls() if cls else PairMetaD(mode == "wtmetad")


@pytest.mark.parametrize("mode", MODES)
def test_native_model_is_private_and_restartable(mode, tmp_path):
    model = model_for(mode)
    config = fixture_config(mode)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    sim, bias, _ = make_sim(model, config)
    sim.run(3)
    path = sim.save_checkpoint(tmp_path / "checkpoint.npz")
    sim.run(4)
    resumed, second_bias, _ = make_sim(model_for(mode), config)
    resumed.restore_checkpoint(path)
    resumed.run(4)
    assert cp.array_equal(sim.state.local.r, resumed.state.local.r)
    assert cp.array_equal(sim.state.local.p, resumed.state.local.p)
    assert bias.runtime.last_step == second_bias.runtime.last_step == 7
    for name in bias.runtime.state:
        torch.testing.assert_close(bias.runtime.state[name], second_bias.runtime.state[name], rtol=0, atol=0)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert not list(tmp_path.glob("*.pt"))  # No intermediate deployment file.
