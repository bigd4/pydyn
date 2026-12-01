"""Strict PIMD checkpoint identity for real CUDA TorchScript force providers."""

from io import BytesIO
from shutil import copyfile
from typing import Dict, List

import cupy as cp
import numpy as np
import pytest
import torch

from pydyn.dynamics.pimd import (
    BeadForceEvaluator,
    capture_simulation,
    load_checkpoint,
    restore_simulation,
    save_checkpoint,
)
from pydyn.forces import ForceEvaluator
from pydyn.forces.hotpp_force import MiaoForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.neighbors import SmallCellNeighborList
from pydyn.state import use_backend
from tests.test_pimd_checkpoint_regressions import _simulation_snapshot
from tests.test_pimd_resume_end_to_end import _atoms, _driver


CUTOFF = 3.0
PROPERTIES = (FORCES, POTENTIAL_ENERGY, VIRIAL)


class ScriptedHarmonic(torch.nn.Module):
    __constants__ = ("extra_gain",)

    def __init__(self, gain, extra_gain):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(gain, dtype=torch.float32), requires_grad=False)
        self.register_buffer("cutoff", torch.tensor(CUTOFF, dtype=torch.float32))
        self.extra_gain = extra_gain

    def forward(
        self, inputs: Dict[str, torch.Tensor], properties: List[str],
        create_graph: bool = False,
    ) -> Dict[str, torch.Tensor]:
        r = inputs["coordinate"]
        spring = self.gain + self.extra_gain
        force = -spring * r
        energy = 0.5 * spring * (r * r).sum()
        return {
            "forces_p": force,
            "energy_p": energy.reshape(1),
            "virial_p": (r.T @ force).reshape(1, 3, 3),
        }


def _save_model(path, gain, extra_gain):
    model = torch.jit.script(ScriptedHarmonic(gain, extra_gain).eval())
    # The filename must not influence the archive's internal prefix.
    archive = BytesIO()
    torch.jit.save(model, archive)
    path.write_bytes(archive.getvalue())
    return model.state_dict()


def _simulation(path, *, initialize, model_type=MiaoForceModel):
    model = model_type(SmallCellNeighborList(CUTOFF), str(path))
    evaluator = BeadForceEvaluator(ForceEvaluator.from_model(model), PROPERTIES)
    sim, _, _ = _driver(_atoms(), initialize=initialize, force_evaluator=evaluator)
    return sim


@pytest.fixture
def cuda_backend():
    if not torch.cuda.is_available():
        pytest.skip("CUDA Torch required")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA unavailable in CuPy: {error}")
    if count == 0:
        pytest.skip("No CuPy CUDA device")
    with use_backend("cupy"), torch.cuda.device(cp.cuda.Device().id):
        yield


@pytest.mark.parametrize(
    ("gain", "extra_gain", "capture_options"),
    [
        pytest.param(3.0, 0.0, {"provenance": True}, id="changed-weights-provenance"),
        pytest.param(3.0, 0.0, {"require_weights": True}, id="changed-weights-required"),
        pytest.param(
            2.0, 1.0, {"provenance": True, "require_weights": True},
            id="same-tensors-changed-forward",
        ),
    ],
)
def test_strict_pimd_restore_checks_cuda_torchscript_identity(
    cuda_backend, tmp_path, gain, extra_gain, capture_options
):
    original_file = tmp_path / "original.pt"
    equivalent_file = tmp_path / "equivalent.pt"
    changed_file = tmp_path / "changed.pt"
    original_tensors = _save_model(original_file, 2.0, 0.0)
    copyfile(original_file, equivalent_file)
    changed_tensors = _save_model(changed_file, gain, extra_gain)
    if extra_gain:
        assert original_tensors.keys() == changed_tensors.keys()
        for name, tensor in original_tensors.items():
            torch.testing.assert_close(tensor, changed_tensors[name], rtol=0, atol=0)
    else:
        assert not torch.equal(original_tensors["gain"], changed_tensors["gain"])

    source = _simulation(original_file, initialize=True)
    source.run(2)
    changed = _simulation(changed_file, initialize=False)
    positions = source.state.ring_polymer.bead_r
    for sim, spring in ((source, 2.0), (changed, gain + extra_gain)):
        packet = sim.ensemble.force_evaluator.compute(source.state, source.conditions)
        assert isinstance(packet.forces, cp.ndarray)
        cp.testing.assert_allclose(packet.forces, -spring * positions, rtol=2e-7, atol=1e-10)

    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(capture_simulation(source, **capture_options), checkpoint)
    payload = load_checkpoint(checkpoint)

    resumed = _simulation(equivalent_file, initialize=False)
    assert restore_simulation(payload, resumed) == payload["clock"]
    source.step()
    resumed.step()
    assert resumed.step_count == source.step_count == 3
    np.testing.assert_equal(_simulation_snapshot(resumed), _simulation_snapshot(source))

    before = _simulation_snapshot(changed)
    with pytest.raises(ValueError, match=r"(?i)provider|model|artifact"):
        restore_simulation(payload, changed)
    np.testing.assert_equal(_simulation_snapshot(changed), before)



def test_custom_hotpp_identity_uses_its_independent_declaration(cuda_backend, tmp_path):
    class Declared(MiaoForceModel):
        def parameters(self):
            return {"program": self.model.save_to_buffer(), "spin": self.spin,
                    "cutoff": self.cutoff, "neighbors": self.neighbor_list.cutoff,
                    "inputs": str(self.model_dtype), "outputs": str(cp.dtype(self.result_dtype)),
                    "properties": self.property_map}

    class Unknown(MiaoForceModel):
        pass

    original_file, changed_file = tmp_path / "original.pt", tmp_path / "changed.pt"
    _save_model(original_file, 2.0, 0.0)
    _save_model(changed_file, 3.0, 0.0)
    source = _simulation(original_file, initialize=True, model_type=Declared)
    source.step()
    payload = capture_simulation(source, require_weights=True)
    resumed = _simulation(original_file, initialize=False, model_type=Declared)
    assert restore_simulation(payload, resumed)["step"] == 1
    source.step()
    resumed.step()
    np.testing.assert_equal(_simulation_snapshot(source), _simulation_snapshot(resumed))

    changed = _simulation(changed_file, initialize=False, model_type=Declared)
    before = _simulation_snapshot(changed)
    with pytest.raises(ValueError, match="provider"):
        restore_simulation(payload, changed)
    np.testing.assert_equal(_simulation_snapshot(changed), before)

    unknown = _simulation(original_file, initialize=True, model_type=Unknown)
    weak = capture_simulation(unknown, provenance=True)
    assert any("Unknown[structural-only]" in entry for entry in weak["signature"]["provider"])
    with pytest.raises(ValueError, match="identify the executing model"):
        capture_simulation(unknown, require_weights=True)
