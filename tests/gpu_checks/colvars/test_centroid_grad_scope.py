import numpy as np
import pytest
import torch

from pydyn.bias.base.switch import LessThanCubic
from pydyn.bias.colvars import CartesianPCVectorLB, CoordinationRestraint, MolecularCount


class WeightedDistance(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vectors = CartesianPCVectorLB()
        self.gain = torch.nn.Parameter(torch.tensor(1.25, dtype=torch.float64))
        self.register_buffer("scale", torch.tensor(0.3, dtype=torch.float64))

    def cache_parameter_key(self):
        return ("weighted-distance",)

    def forward(self, pos, cell, pairs):
        assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        assert all(not tensor.is_inference() for tensor in (pos, cell, pairs))
        vec = self.vectors(pos, cell, pairs)
        return self.gain * self.scale * vec.norm(dim=1).mean() + 0.2 * cell[0, 0]


def _gradient_mode():
    return torch.is_grad_enabled(), torch.is_inference_mode_enabled()


@pytest.mark.parametrize("scope", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("custom", [False, True], ids=["coordination", "weighted"])
def test_restraint_restores_gradients_with_external_inference(scope, custom):
    cv = (WeightedDistance() if custom else
          MolecularCount(2, LessThanCubic(0.91, 1.04), lower=0.45, upper=1.35))
    restraint = CoordinationRestraint(cv, target=0.75, kappa=1.0)
    positions = np.array([[0.0, 0.0, 0.0], [1.18, 0.11, 0.0]])
    cell = np.diag([2.15, 8.0, 8.0])
    pairs = np.array([[0, 1], [1, 0]])
    reference = restraint.evaluate(positions, cell, pairs)
    assert abs(reference["forces"][0, 0]) > 1e-3
    assert abs(reference["virial"][0, 1]) > 1e-3
    settings = restraint.evaluation_configuration()

    outside = _gradient_mode()
    with scope():
        inside = _gradient_mode()
        inputs = tuple(torch.tensor(array) for array in (positions, cell, pairs))
        packet = restraint.evaluate(*inputs)
        assert _gradient_mode() == inside
        assert restraint.evaluation_configuration() == settings
    assert _gradient_mode() == outside
    for name in ("energy", "cv", "forces", "virial"):
        np.testing.assert_array_equal(packet[name], reference[name])
    if custom:
        assert cv.gain.grad is None and not cv.gain.is_inference()
        assert not cv.scale.is_inference()


@pytest.mark.parametrize("scope", [torch.no_grad, torch.inference_mode])
def test_restraint_restores_mode_when_cv_fails(scope):
    class FailingCV(torch.nn.Module):
        def forward(self, pos, cell, pairs):
            assert _gradient_mode() == (True, False)
            raise RuntimeError("CV failed")

    restraint = CoordinationRestraint(FailingCV(), target=0.0, kappa=1.0)
    outside = _gradient_mode()
    with scope():
        inside = _gradient_mode()
        with pytest.raises(RuntimeError, match="CV failed"):
            restraint.evaluate(np.zeros((2, 3)))
        assert _gradient_mode() == inside
    assert _gradient_mode() == outside
