"""Optional native affine NPT fragments; all public/callback boundaries stay live."""
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace
import cupy as cp
from ..constants import Constants
from ..forces.properties import FORCES


def _extension(name, entry):
    """Only an absent module permits fallback. Never hide a missing dependency."""
    fullname = f"{__package__}.{name}"
    spec = find_spec(fullname)
    if spec is None:
        return None
    try:
        if name == "_native_device":
            import torch  # Load the active LibTorch before resolving the extension.
        module = import_module(fullname)
        if not hasattr(module, entry):
            raise ImportError(f"missing required entry point {entry}")
    except (ImportError, OSError, RuntimeError) as exc:
        raise ImportError(
            f"Cannot load installed {fullname} at {spec.origin}. "
            f"Rebuild in the active Python environment. {exc}", name=fullname, path=spec.origin
        ) from exc
    return module


def load_native():
    return _extension("_native_npt", "Executor")


def load_device():
    """Check the resident binary before allocating buffers or capturing graphs."""
    module = _extension("_native_device", "ResidentProgram")
    if module is None:
        return None
    import torch
    if getattr(module, "operator_plan_abi", None) != 4:
        raise RuntimeError("Native operator-plan ABI mismatch; rebuild the device extensions")
    cuda = torch.version.cuda
    if not cuda:
        raise RuntimeError("Installed _native_device requires a CUDA build of Torch")
    major, minor = map(int, cuda.split(".")[:2])
    expected = (torch.__version__.split("+")[0], major * 1000 + minor * 10,
                torch._C._GLIBCXX_USE_CXX11_ABI)
    found = tuple(getattr(module, key, None) for key in ("torch_version", "cuda_version", "cxx11_abi"))
    if found != expected:
        raise RuntimeError(
            f"Installed _native_device Torch/CUDA/C++ ABI mismatch at {module.__file__}. "
            f"Built for {found}, active {expected}. Rebuild in this environment."
        )
    return module


def prepare_native(state, config, dt):
    module=load_native()
    if module is None or state.local.n_owned > (2**31-1)//3:
        return None
    if len(config.active_normal_components) < 3 and not getattr(module, 'active_axis_mtk', False):
        return None
    axes=[config.components.index(a) if a in config.components else -1 for a in ('x','y','z')]
    executor=module.Executor(state.n_global,axes,dt,Constants.e_to_mv2)
    # Warm the kernels/allocator only on unrelated arrays, without force calls.
    from ..state import State
    dummy=State(r=cp.zeros((2,3)),p=cp.zeros((2,3)),m=cp.ones(2),box=cp.eye(3))
    chain=SimpleNamespace(box_p=cp.zeros(len(config.components)),W=cp.ones(len(config.components)))
    warm=module.Executor(2,axes,dt,Constants.e_to_mv2)
    forces=cp.zeros((2,3))
    warm.flow(dummy,chain,forces);warm.box(dummy,chain);warm.momentum(dummy,chain,forces)
    cp.cuda.get_current_stream().synchronize()
    return executor


def remaining_nodes(executor, cell, kick):
    box_op = cell.operator
    momentum = kick.operator
    evaluator = kick.effects.force_evaluator
    def box(state,context,dt):
        chain=state.get_extension('mttk_barostat',required=True)
        result=executor.box(state,chain)
        if result is None:
            retain_storage(state, ('box',), lambda: box_op.apply(state,context,dt)) if isinstance(executor, ResidentAffine) else box_op.apply(state,context,dt)
        else:
            state.box=result
    def second_momentum(state,context,dt):
        chain=state.get_extension('mttk_barostat',required=True)
        forces=evaluator.compute(state,context,properties=[FORCES])[FORCES]
        result=executor.momentum(state,chain,forces)
        if result is None:
            apply = lambda: momentum._apply_forces(state,context,dt,forces)
            retain_storage(state.local, ('p',), apply) if isinstance(executor, ResidentAffine) else apply()
        else:
            state.local.p=result
    return {cell: box, kick: second_momentum}


def retain_storage(owner, names, apply):
    """Publish reference outputs into resident buffers before the next node."""
    owned = {name: getattr(owner, name) for name in names}
    try:
        apply()
    finally:
        for name, original in owned.items():
            result = getattr(owner, name)
            if result is not original:
                if (type(result) is not cp.ndarray or result.shape != original.shape
                        or result.dtype != original.dtype or result.device != original.device):
                    raise RuntimeError('Reference fallback changed resident storage layout')
                cp.copyto(original, result)
                setattr(owner, name, original)


class ResidentAffine:
    """Same native arithmetic, writing only backend-owned state arrays."""
    def __init__(self, executor):
        self.executor = executor

    @property
    def launch_count(self):
        return self.executor.launch_count

    def flow(self, state, chain, forces):
        return self.executor.flow_into(state, chain, forces)

    def box(self, state, chain):
        return self.executor.box_into(state, chain)

    def momentum(self, state, chain, forces):
        return self.executor.momentum_into(state, chain, forces)
