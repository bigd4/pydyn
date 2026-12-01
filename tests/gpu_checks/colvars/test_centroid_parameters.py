"""Torch parameter semantics and centroid CV evaluation identity."""

import io
from typing import Optional, Tuple

import numpy as np
import pytest
import torch
from ase import Atoms

from pydyn.bias.base.switch import LessThanCubic
from pydyn.bias.centroid import CentroidBiasBeadEvaluator
from pydyn.bias.colvars import CoordinationRestraint, MolecularCount
from pydyn.dynamics import BeadForceEvaluator
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import use_backend
from tests.test_pimd_ops import HarmonicProvider
from tests.test_pimd_resume_end_to_end import _driver


class WeightedSwitch(LessThanCubic):
    def __init__(self):
        super().__init__(0.91, 1.04)
        self.amplitude = torch.nn.Parameter(torch.ones((), dtype=torch.float64))
        self.extra_scale = 1.0
        self.transform = torch.nn.Identity()

    def forward(self, distance):
        return self.transform(self.amplitude * self.extra_scale * super().forward(distance))


def _trajectory(restraint, *, pairs_provider=None, pbc=True):
    atoms = Atoms(
        "H2", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]],
        cell=np.diag([8.0, 9.0, 1.75]), pbc=pbc,
    )
    physical = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
    evaluator = CentroidBiasBeadEvaluator(physical, restraint, pairs_provider=pairs_provider)
    sim, _, _ = _driver(atoms, initialize=True, force_evaluator=evaluator)
    return sim, evaluator


def test_molecular_count_uses_standard_torch_parameter_iteration():
    switch = WeightedSwitch()
    cv = MolecularCount(2, switch)
    assert list(cv.parameters(recurse=False)) == []
    (weight,) = cv.parameters(recurse=True)
    assert weight is switch.amplitude
    assert dict(cv.named_parameters()) == {"coord.switch.amplitude": weight}
    assert cv.requires_grad_(False) is cv
    assert not weight.requires_grad
    assert cv.cv_configuration()["switch_parameters"] == {"d0": 0.91, "dmax": 1.04}


def test_nested_switch_configuration_weights_and_hooks_affect_live_umbrella():
    switch = WeightedSwitch()
    restraint = CoordinationRestraint(
        MolecularCount(2, switch, lower=0.45, upper=1.35).requires_grad_(False),
        target=0.75, kappa=1.0,
    )
    pairs = np.array([[0, 1], [1, 0]])
    with use_backend("numpy"):
        sim, evaluator = _trajectory(
            restraint, pairs_provider=lambda positions, cell: pairs, pbc=(True, True, False)
        )

        def evaluate():
            packet = evaluator.compute(sim.state, sim.conditions)
            assert evaluator.last_evaluation(sim.state)["energy"] == packet.bias_energy
            return packet.cv

        initial_settings, reusable = restraint.evaluation_configuration()
        assert not reusable
        first = evaluate()
        switch.dmax = 1.08
        assert initial_settings["cv"]["switch_parameters"]["dmax"] == 1.04
        assert restraint.parameters()["cv"]["switch_parameters"]["dmax"] == 1.08
        with pytest.raises(ValueError, match="stale"):
            evaluator.last_evaluation(sim.state)
        after_cutoff = evaluate()
        assert after_cutoff != pytest.approx(first)
        switch.extra_scale = 0.9
        with pytest.raises(ValueError, match="stale"):
            evaluator.last_evaluation(sim.state)
        after_scale = evaluate()
        assert after_scale != pytest.approx(after_cutoff)
        switch.amplitude.fill_(0.85)
        with pytest.raises(ValueError, match="stale"):
            evaluator.last_evaluation(sim.state)
        after_weight = evaluate()
        assert after_weight != pytest.approx(after_scale)

        scale = [0.9]
        hook = switch.transform.register_forward_hook(lambda module, args, result: result * scale[0])
        try:
            first_hook = evaluate()
            assert first_hook != pytest.approx(after_weight)
            scale[0] = 0.8
            assert evaluate() != pytest.approx(first_hook)
        finally:
            hook.remove()


@pytest.mark.parametrize("style", ["legacy", "explicit"])
def test_descriptive_settings_do_not_opt_in_without_a_complete_key(style):
    gain = [1.0]

    class Distance(torch.nn.Module):
        def cache_parameter_key(self):
            return None

        def forward(self, positions, cell, pairs):
            return gain[0] * (positions[1] - positions[0]).norm()

    class LegacyDistance(Distance):
        def parameters(self):
            return {"name": "distance"}

    class DescribedDistance(Distance):
        def cv_configuration(self):
            return {"name": "distance"}

    cv = LegacyDistance() if style == "legacy" else DescribedDistance()
    restraint = CoordinationRestraint(cv, target=0.0, kappa=1.0)
    settings, reusable = restraint.evaluation_configuration()
    assert settings["cv"] == {"name": "distance"}
    assert not reusable
    with use_backend("numpy"):
        sim, evaluator = _trajectory(restraint)
        first = evaluator.compute(sim.state, sim.conditions).cv
        gain[0] = 2.0
        assert evaluator.compute(sim.state, sim.conditions).cv == pytest.approx(2.0 * first)


def test_loaded_scripted_cv_reports_through_centroid_route_without_cache_reuse():
    class AxialDistance(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.ones((), dtype=torch.float64))

        @torch.jit.export
        def cache_parameter_key(self) -> Tuple[str]:
            return ("distance",)

        def forward(
            self,
            pos: torch.Tensor,
            cell: torch.Tensor,
            pairs: Optional[torch.Tensor],
            pbc: Optional[Tuple[bool, bool, bool]] = None,
        ) -> torch.Tensor:
            delta = pos[1, 2] - pos[0, 2]
            if pbc is None or pbc[2]:
                length = cell[2, 2]
                delta = delta - torch.round(delta / length) * length
            return self.scale * delta.abs()

    with io.BytesIO() as artifact:
        torch.jit.save(torch.jit.script(AxialDistance()), artifact)
        artifact.seek(0)
        cv = torch.jit.load(artifact)

    restraint = CoordinationRestraint(cv, target=0.5, kappa=2.0)
    assert not restraint.evaluation_configuration()[1]
    with use_backend("numpy"):
        sim, evaluator = _trajectory(restraint, pbc=(True, True, False))
        first = evaluator.compute(sim.state, sim.conditions)
        assert first.cv == pytest.approx(0.97)
        assert evaluator.last_evaluation(sim.state)["energy"] == first.bias_energy
        cv.scale.fill_(2.0)
        with pytest.raises(ValueError, match="stale"):
            evaluator.last_evaluation(sim.state)
        estimators = sim.ensemble.get_estimators(sim.state, sim.conditions)
        assert estimators["CV"] == pytest.approx(1.94)
        assert estimators["U_bias"] == pytest.approx((1.94 - restraint.target)**2)
        assert evaluator.last_evaluation(sim.state) == {
            "cv": estimators["CV"], "energy": estimators["U_bias"],
        }
