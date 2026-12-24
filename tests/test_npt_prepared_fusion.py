from operator import attrgetter
from types import SimpleNamespace
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest
from pydyn.constants import Constants
from pydyn.state import State
from pydyn import TargetStress
from pydyn.dynamics import _npt_fusion as fusion
from pydyn.dynamics.ensembles import _linear_kernels as reference
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from tests.test_npt_emt import make_copper_simulation


@pytest.mark.parametrize('components',[('x',),('y',),('z',),('x','z'),('x','y','z')])
@pytest.mark.parametrize('dt',[0.,.001,-.001])
@pytest.mark.parametrize('zero',[False,True])
def test_fused_matches_separate(components,dt,zero):
    with cp.cuda.Stream(non_blocking=True) as stream:
        n=13;config=BarostatConfig(components)
        state=State(r=cp.arange(n*3,dtype=cp.float64).reshape(n,3)/7,
            p=cp.ones((n,3)),m=cp.linspace(2,5,n),box=cp.eye(3)*20)
        chain=SimpleNamespace(box_p=cp.asarray(np.linspace(-.2,.3,len(components)))*(not zero),W=cp.ones(len(components)))
        forces=cp.cos(state.local.r);before=[a.copy() for a in (state.local.p,state.local.r,forces)]
        p=reference.direct_evolve(config,chain,state.local.p,dt,state.box,n_owned=n,n_global=n,mode='momentum',source=forces,force_scale=Constants.e_to_mv2)
        r=reference.direct_evolve(config,chain,state.local.r,2*dt,state.box,n_owned=n,n_global=n,mode='position',source=p,masses=state.local.m)
        actual=fusion.flow(config,state,chain,forces,dt,2*dt)
        cp.testing.assert_array_equal(actual[0],p);cp.testing.assert_array_equal(actual[1],r)
        for a,b in zip((state.local.p,state.local.r,forces),before):cp.testing.assert_array_equal(a,b)
        stream.synchronize()


@pytest.mark.parametrize('config',[BarostatConfig.iso(1.),BarostatConfig.aniso(1.),BarostatConfig(('x','z'))])
def test_prepared_npt_trajectory(config):
    target=TargetStress.constant(dict.fromkeys(config.components,0.))
    fast=make_copper_simulation(target_stress=target,barostat=config)
    fast.initialize();p=fast.state.local.p.copy();r=fast.state.local.r.copy()
    report=fast.prepare();assert any('momentum half-step' in x for x in report['optimized'])
    cp.testing.assert_array_equal(fast.state.local.p,p);cp.testing.assert_array_equal(fast.state.local.r,r)
    fast.run(10)
    old=make_copper_simulation(target_stress=target,barostat=config)
    old.run(10)
    for name in ("local.r","local.p","box"):
        cp.testing.assert_allclose(attrgetter(name)(fast.state),attrgetter(name)(old.state),rtol=1e-11,atol=1e-11)


@pytest.mark.parametrize("axes", ["x", "y", "z", "xy", "xz", "yz", "xyz"])
def test_frozen_npt_reference_preserves_inactive_axes(axes):
    from tests._ordered_npt import assert_frame, snapshot
    from tools._prepared_runtime_reference import runtime_path

    def make():
        pressure = {"x": 2., "y": -.5, "z": 1.}
        target = TargetStress.constant({axis: pressure[axis] for axis in axes}, unit="GPa")
        return make_copper_simulation(target_stress=target, barostat=BarostatConfig(tuple(axes), p_tau=.1))

    checked = make()
    checked.prepare(backend="checked")
    frozen = make()
    with runtime_path("reference"):
        report = frozen.prepare()
    fused = "NPT momentum half-step + position full-step" in report["optimized"]
    assert fused == (axes == "xyz")
    if not fused:
        assert any("separate operators" in reason for reason in report["fallbacks"])
    for _ in range(2):
        checked.step()
        frozen.step()
        assert_frame(snapshot(frozen.state), snapshot(checked.state), atol=1e-10)


@pytest.mark.parametrize('kind',['shear','hook','operator','storage'])
def test_compile_fallback(kind):
    config=BarostatConfig.tri(1.) if kind=='shear' else BarostatConfig.iso(1.)
    sim=make_copper_simulation(target_stress=TargetStress.constant(dict.fromkeys(config.components,0.)),barostat=config)
    sim.initialize()
    if kind=='hook':sim.hooks=[SimpleNamespace(geometry_changed=lambda *a:None)]
    if kind=='operator':sim.ensemble.op_list[3][0].apply=lambda *a:None
    if kind=='storage':sim.state.local.r=cp.asfortranarray(sim.state.local.r)
    report=sim.prepare();assert not any('momentum half-step' in x for x in report['optimized'])


def test_unsupported_force_storage_reuses_evaluation():
    config=BarostatConfig.iso(1.)
    sim=make_copper_simulation(target_stress=TargetStress.constant(dict.fromkeys(config.components,0.)),barostat=config)
    sim.prepare()
    fragment = sim._execution_plan.nodes[3][0]
    assert fragment.sources == sim._execution_plan.program[3:5]
    evaluator=sim.ensemble.force_evaluator;original=evaluator.compute;calls=[]
    def strided(*args,**kw):
        calls.append(1);result=dict(original(*args,**kw))
        result['forces']=cp.asfortranarray(result['forces'])
        return result
    with patch.object(evaluator,'compute',new=strided):fragment(sim.state,sim.conditions,sim.dt*.5)
    assert len(calls)==1
