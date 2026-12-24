"""Owned FP64 momentum/position outputs for a standard normal-only NPT fragment."""
import cupy as cp
import numpy as np
from ..constants import Constants
from ..forces.properties import FORCES
from .ensembles import npt, nhc
from .ensembles.base import original_effects
from .ensembles.barostat import BarostatConfig

_COEFFICIENTS = cp.RawKernel(r'''
extern "C" __global__ void fused_coefficients(const double* p, const double* w,
    int ax, int ay, int az, int count, long long n, double dtp, double dtr, double* out) {
    int axis=threadIdx.x; if(axis>=3) return;
    int index=axis==0?ax:(axis==1?ay:az);
    double rate=index<0?0.0:p[index]/w[index];
    double correction=0.0;
    for(int k=0;k<count;++k) correction+=p[k]/w[k];
    correction/=(double)(count*n);
    double z=index<0?0.0:-(rate+correction)*dtp;
    out[axis]=exp(z);
    out[3+axis]=fabs(z)<1e-12?1.0+z/2.0+z*z/6.0:expm1(z)/z;
    z=rate*dtr;
    out[6+axis]=exp(z);
    out[9+axis]=fabs(z)<1e-12?1.0+z/2.0+z*z/6.0:expm1(z)/z;
}
''', 'fused_coefficients', options=('--fmad=false',))
_FLOW = cp.ElementwiseKernel(
    'float64 p, float64 r, float64 force, raw float64 mass, raw float64 c, '
    'float64 dtp, float64 dtr, float64 force_scale', 'float64 new_p, float64 new_r', r'''
    int axis=i%3;
    new_p=p*c[axis];
    double b=force_scale*force;
    new_p+=(dtp*b)*c[3+axis];
    new_r=r*c[6+axis];
    b=new_p/mass[i/3];
    new_r+=(dtr*b)*c[9+axis];
''', 'pydyn_fused_npt_momentum_position', options=('--fmad=false',))


def supported(config, state, barostat, forces=None):
    from .ensembles.barostat import _COMPILER_METHODS
    method = getattr(config, 'rate_tensor', None)
    if (type(config) is not BarostatConfig or getattr(method, '__func__', method) is not _COMPILER_METHODS['rate_tensor']
            or not config.components or config.components != tuple(c for c in ('x','y','z') if c in config.components)):
        return False
    n=state.local.n_owned;count=len(config.components)
    specs=[(state.local.r,(n,3)),(state.local.p,(n,3)),(state.local.m,(n,)),(state.box,(3,3)),
           (barostat.box_p,(count,)),(barostat.W,(count,))]
    if forces is not None:specs.append((forces,(n,3)))
    device=cp.cuda.runtime.getDevice()
    return n>0 and all(type(a) is cp.ndarray and a.dtype==cp.float64 and a.shape==shape
        and a.flags.c_contiguous and a.device.id==device for a,shape in specs)


def flow(config,state,barostat,forces,dtp,dtr):
    if not supported(config,state,barostat,forces):return None
    axes=[config.components.index(a) if a in config.components else -1 for a in ('x','y','z')]
    coefficients=cp.empty(12,dtype=cp.float64)
    _COEFFICIENTS((1,),(32,),(barostat.box_p,barostat.W,*(np.int32(a) for a in axes),
        np.int32(len(config.components)),np.int64(state.n_global),np.float64(dtp),np.float64(dtr),coefficients))
    return _FLOW(state.local.p,state.local.r,forces,state.local.m,coefficients,dtp,dtr,Constants.e_to_mv2)


# Eligibility only. The native affine executor takes a single full timestep
# and derives both half kicks from it. Other splittings keep normal dispatch.
_STANDARD = (
    (nhc.MTTKNPTBarostatOp, .5), (nhc.NoseHooverChainThermostatOp, .5),
    (npt.BoxMomentumOp, .5), (npt.MomentumOp, .5), (npt.PositionOp, 1.),
    (npt.BoxOp, 1.), (npt.MomentumOp, .5), (npt.BoxMomentumOp, .5),
    (nhc.NoseHooverChainThermostatOp, .5), (nhc.MTTKNPTBarostatOp, .5),
)
_MOMENTUM_FORCES=npt._COMPILER_MOMENTUM_FORCES


def compile_fragment(sim, program, *, resident=False):
    from ._execution import trusted_hook, trusted_evaluator, function
    if type(sim.ensemble) is not npt.MTTKNPT:return None
    if len(program) != len(_STANDARD) or any(
        type(item.operator) is not cls or item.scale != scale or not original_effects(item.operator)
        for item, (cls, scale) in zip(program, _STANDARD)
    ):
        return None
    if any(not trusted_hook(h) for h in sim.hooks):return None
    kick, drift, cell, second = program[3:7]
    momentum, position = kick.operator, drift.operator
    evaluator = kick.effects.force_evaluator
    if not trusted_evaluator(evaluator):return None
    config=momentum.config
    if position.config is not config or function(momentum._apply_forces) is not _MOMENTUM_FORCES:return None
    barostat=sim.state.get_extension('mttk_barostat',required=True)
    if not supported(config,sim.state,barostat):return None
    # Compile/launch on unrelated small arrays. Never evaluate a real force,
    # mutate real state, or commit any sampling history during preparation.
    from types import SimpleNamespace
    from ..state import State
    dummy=State(r=cp.zeros((2,3)),p=cp.zeros((2,3)),m=cp.ones(2),box=cp.eye(3))
    chain=SimpleNamespace(box_p=cp.zeros_like(barostat.box_p),W=cp.ones_like(barostat.W))
    flow(config,dummy,chain,cp.zeros((2,3)),.001,.002)
    cp.cuda.get_current_stream().synchronize()
    from ._native_execution import prepare_native, remaining_nodes
    native=None
    position_dt = sim.dt * drift.scale
    if (cell.operator.config is config and second.operator.config is config
            and function(second.operator._apply_forces) is _MOMENTUM_FORCES
            and trusted_evaluator(second.effects.force_evaluator)):
        native = prepare_native(sim.state, config, position_dt)
        if native is not None and resident:
            from ._native_execution import ResidentAffine
            native=ResidentAffine(native)
    axes=tuple(np.int32(config.components.index(a) if a in config.components else -1)
               for a in ('x','y','z'))
    count=np.int32(len(config.components))
    n_global = np.int64(sim.state.n_global)
    n_owned = sim.state.local.n_owned
    half_dt = np.float64(sim.dt * kick.scale)
    full_dt = np.float64(position_dt)
    shapes=((n_owned,3),(n_owned,3),(n_owned,), (3,3),
            (len(config.components),),(len(config.components),),(n_owned,3))
    def apply(state,context,dtp):
        chain=state.get_extension('mttk_barostat',required=True)
        result=evaluator.compute(state,context,properties=[FORCES])
        forces=result[FORCES]
        if native is not None:
            output=native.flow(state,chain,forces)
            if output is not None:
                state.local.p,state.local.r=output
                return
            def reference():
                momentum._apply_forces(state,context,dtp,forces)
                position.apply(state,context,position_dt)
            if resident:
                from ._native_execution import retain_storage
                retain_storage(state.local, ('p', 'r'), reference)
            else:
                reference()
            return
        # One complete current-storage check, including the returned force.
        # Static axis/count/time argument construction belongs to preparation.
        arrays=(state.local.r,state.local.p,state.local.m,state.box,chain.box_p,chain.W,forces)
        device=cp.cuda.runtime.getDevice()
        compatible = state.local.n_owned == n_owned and state.n_global == n_global
        for array, shape in zip(arrays, shapes):
            if (type(array) is not cp.ndarray or array.dtype != cp.float64
                    or array.shape != shape or not array.flags.c_contiguous
                    or array.device.id != device):
                compatible=False
                break
        if not compatible:
            momentum._apply_forces(state,context,dtp,forces)
            position.apply(state,context,position_dt)
            return
        coefficients=cp.empty(12,dtype=cp.float64)
        _COEFFICIENTS((1,),(32,),(chain.box_p,chain.W,*axes,count,n_global,
                                      half_dt,full_dt,coefficients))
        state.local.p,state.local.r=_FLOW(state.local.p,state.local.r,forces,state.local.m,coefficients,
                             dtp,position_dt,Constants.e_to_mv2)
    apply.native_executor=native
    apply.sources = (kick, drift)
    apply.native_nodes = {}
    if native is not None:
        from ._native_chains import compile_nodes
        apply.native_nodes = remaining_nodes(native, cell, second)
        apply.native_nodes.update(compile_nodes(sim, program))
    return apply
