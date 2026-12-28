"""Real Torch results from a Python provider alongside a CuPy spin model."""

from contextlib import nullcontext

import cupy as cp
import pytest
import torch
from ase import Atoms

from pydyn import SimulationContext, State
from pydyn.forces import (
    MAGNETIC_ENERGY, MAGNETIC_FORCES, POTENTIAL_ENERGY,
    ForceEvaluator, ForceModel, ForceRegistry, LandauHeisenbergForceModel,
)
from pydyn.mc import (
    CanonicalTarget, ForceEvaluatorEnergy, MetropolisSampler, MonteCarlo, SpinRotationMove,
)
from pydyn.state import CanonicalSpinExtension

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Torch required")


class TorchPair(ForceModel):
    """Expose one energy under both names as a spin model can do."""

    implemented_properties = (POTENTIAL_ENERGY, MAGNETIC_ENERGY)

    def __init__(self):
        super().__init__()
        self.k = torch.nn.Parameter(torch.tensor(2., device="cuda", dtype=torch.float64))
        self.calls = 0

    def compute(self, state, context, properties=None):
        self.calls += 1
        # The provider can differentiate a parameter inside an inference loop.
        with torch.inference_mode(False), torch.enable_grad():
            r = torch.from_dlpack(state.local.r)
            d = torch.linalg.vector_norm(r[1] - r[0])
            energy = self.k * (d - 2.25)**2 / 2
        self.results = dict.fromkeys(self.resolve_properties(properties), energy)


@pytest.fixture
def pair():
    state = State().from_atoms(Atoms(
        "Fe2", positions=[[0., 0., 0.], [2.5, 0., 0.]], cell=[10., 10., 10.], pbc=True,
    ))
    spins = cp.asarray([[1., 0., 0.], [1., 0., 0.]])
    state.register_extension(CanonicalSpinExtension(spins, inertias=cp.ones(2)))
    return state, TorchPair(), LandauHeisenbergForceModel(a=0., J=0.25)


@pytest.mark.parametrize("torch_first", [True, False])
@pytest.mark.parametrize("mode", [nullcontext, torch.no_grad, torch.inference_mode])
def test_mc_initializes_with_differentiable_energy(pair, torch_first, mode):
    state, spring, exchange = pair
    evaluator = ForceEvaluator(ForceRegistry({POTENTIAL_ENERGY: spring, MAGNETIC_ENERGY: exchange}))
    props = [POTENTIAL_ENERGY, MAGNETIC_ENERGY]
    sampler = MetropolisSampler(
        moves=[SpinRotationMove(theta_max=0.2)], target=CanonicalTarget(),
        energy=ForceEvaluatorEnergy(evaluator, props if torch_first else props[::-1]),
    )
    mc = MonteCarlo(state, SimulationContext(target_temp=300.), sampler)
    with mode():
        mc.initialize()
        assert torch.is_grad_enabled() == (mode is nullcontext)
        assert torch.is_inference_mode_enabled() == (mode is torch.inference_mode)
    assert mc.step_count == mc.attempt_count == 0
    assert sampler.current_energy == -0.1875
    assert spring.calls == 1
    energy = evaluator.results[POTENTIAL_ENERGY]
    original = spring.results[POTENTIAL_ENERGY]
    assert energy is original
    assert torch.autograd.grad(energy, spring.k)[0].item() == 0.03125


@pytest.mark.parametrize("mode", [nullcontext, torch.no_grad, torch.inference_mode])
def test_ordinary_and_fresh_keep_tensor_aliases_and_gradients(pair, mode):
    state, spring, exchange = pair
    evaluator = ForceEvaluator(ForceRegistry({MAGNETIC_FORCES: exchange}, default_model=spring))
    props = [POTENTIAL_ENERGY, MAGNETIC_ENERGY]
    single = evaluator.compute(state, None, props)
    assert single[POTENTIAL_ENERGY] is spring.results[POTENTIAL_ENERGY]
    for distance, method in [(2.5, evaluator.compute), (2.625, evaluator.compute_fresh)]:
        state.local.r[1, 0] = distance
        with mode():
            packet = method(state, None, [*props, MAGNETIC_FORCES])
        energy = packet[POTENTIAL_ENERGY]
        original = spring.results[POTENTIAL_ENERGY]
        assert energy is packet[MAGNETIC_ENERGY]
        assert energy is original
        assert energy.dtype == original.dtype and energy.device == original.device
        assert energy.item() == (distance - 2.25)**2
        assert torch.autograd.grad(energy, spring.k)[0].item() == (distance - 2.25)**2 / 2
        assert packet[MAGNETIC_FORCES] is exchange.results[MAGNETIC_FORCES]
    assert spring.calls == 3
