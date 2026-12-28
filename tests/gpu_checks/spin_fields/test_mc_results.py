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
    assert (energy.data_ptr() != original.data_ptr()) == torch_first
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
        assert energy.data_ptr() != original.data_ptr()
        assert energy.dtype == original.dtype and energy.device == original.device
        assert energy.item() == (distance - 2.25)**2
        assert torch.autograd.grad(energy, spring.k)[0].item() == (distance - 2.25)**2 / 2
        assert packet[MAGNETIC_FORCES] is exchange.results[MAGNETIC_FORCES]
    assert spring.calls == 3


class ScratchEnergy:
    """A Python model that lends its scalar until the next evaluation."""

    def __init__(self, out, delay=None):
        self.out = out
        self.delay = delay
        self.results = {}
        self.calls = 0

    def compute(self, state, context, properties):
        self.calls += 1
        if isinstance(self.out, torch.Tensor):
            self.out.fill_(0.0625)
        else:
            spins = state.get_extension("spin").spins
            cp.multiply(-0.25, cp.dot(spins[0], spins[1]), out=self.out)
        if self.delay is not None:
            # Simulate queued work between producing the scalar and retaining it.
            with torch.cuda.stream(self.delay):
                torch.cuda._sleep(8_000_000)
        self.results = {properties[0]: self.out}

    compute_fresh = compute


@pytest.mark.parametrize("torch_first", [True, False])
def test_cross_stream_workspace_reuse(pair, torch_first):
    """Preserve both energies and the seeded MC path under DLPack reuse.
    两个提供器跨流复用标量时，两项能量和固定种子的 MC 轨迹应与独立存储一致。
    """
    state, _, _ = pair
    t = torch.cuda.Stream()
    c = cp.cuda.Stream(non_blocking=True)
    c.wait_event(cp.cuda.get_current_stream().record())
    props = [POTENTIAL_ENERGY, MAGNETIC_ENERGY]
    if not torch_first:
        props.reverse()

    def run(shared):
        trial = state.copy()
        work = cp.empty((), dtype=cp.float64)
        tensor = torch.from_dlpack(work if shared else cp.empty_like(work))
        spring = ScratchEnergy(tensor, t if torch_first else None)
        exchange = ScratchEnergy(work, None if torch_first else torch.cuda.ExternalStream(c.ptr))
        evaluator = ForceEvaluator(ForceRegistry({
            POTENTIAL_ENERGY: spring, MAGNETIC_ENERGY: exchange,
        }))
        for evaluate in (evaluator.compute, evaluator.compute_fresh):
            packet = evaluate(trial, None, props)
            assert packet[POTENTIAL_ENERGY].item() == 0.0625
            assert packet[MAGNETIC_ENERGY].item() == -0.25
            assert packet[props[-1]] is evaluator.registry.model_for(props[-1]).out

        sampler = MetropolisSampler(
            [SpinRotationMove(theta_max=0.85)], ForceEvaluatorEnergy(evaluator, props),
            CanonicalTarget(), seed=7,
        )
        mc = MonteCarlo(trial, SimulationContext(target_temp=300.), sampler, attempts_per_sweep=1)
        mc.initialize()
        assert sampler.current_energy == -0.1875
        path = []
        for _ in range(6):
            mc.step()
            path.append((mc.acceptance_rate, sampler.current_energy))
        assert mc.attempt_count == 6 and spring.calls == exchange.calls == 9
        return path, trial.get_extension("spin").spins.get()

    with c, torch.cuda.stream(t):
        expected, reference = run(False)
        actual, spins = run(True)
        assert actual == expected
        assert (spins == reference).all()
