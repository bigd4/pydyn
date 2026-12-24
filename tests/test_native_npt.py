"""Native launch/storage contracts and exact comparison with CuPy affine flow."""
from operator import attrgetter
from types import SimpleNamespace
from unittest.mock import patch
import cupy as cp
import numpy as np
import pytest
from pydyn.constants import Constants
from pydyn.state import State
from pydyn.dynamics import _native_execution
from pydyn.dynamics.ensembles import _linear_kernels as reference
from pydyn.dynamics.ensembles.barostat import BarostatConfig


@pytest.fixture
def native():
    module=_native_execution.load_native()
    if module is None:
        pytest.skip('Optional native NPT extension is not built')
    return module


def data(n,count):
    return (State(r=cp.arange(n*3,dtype=cp.float64).reshape(n,3)/7,
        p=cp.ones((n,3)),m=cp.linspace(2,5,n),box=cp.asarray([[20.,1.,2.],[0.,21.,3.],[1.,2.,22.]])),
        SimpleNamespace(box_p=cp.asarray(np.linspace(-.2,.3,count)),W=cp.linspace(1,2,count)))


@pytest.mark.parametrize('components',[('x',),('y',),('z',),('x','z'),('x','y','z')])
@pytest.mark.parametrize('dt',[0.,.001,-.001])
@pytest.mark.parametrize('zero',[False,True])
def test_native_exact_and_owned(native,components,dt,zero):
    with cp.cuda.Stream(non_blocking=True) as stream:
        n=259;state,chain=data(n,len(components))
        if zero:chain.box_p.fill(0)
        forces=cp.cos(state.local.r)
        before=[a.copy() for a in (state.local.p,state.local.r,state.box,forces)]
        config=BarostatConfig(components)
        axes=[components.index(a) if a in components else -1 for a in ('x','y','z')]
        executor=native.Executor(n,axes,dt,Constants.e_to_mv2)
        p=reference.direct_evolve(config,chain,state.local.p,dt*.5,state.box,n_owned=n,n_global=n,mode='momentum',source=forces,force_scale=Constants.e_to_mv2)
        r=reference.direct_evolve(config,chain,state.local.r,dt,state.box,n_owned=n,n_global=n,mode='position',source=p,masses=state.local.m)
        box=reference.direct_evolve(config,chain,state.box,dt,state.box,n_owned=n,n_global=n,mode='box')
        actual=executor.flow(state,chain,forces)
        cp.testing.assert_array_equal(actual[0],p);cp.testing.assert_array_equal(actual[1],r)
        cp.testing.assert_array_equal(executor.box(state,chain),box)
        cp.testing.assert_array_equal(executor.momentum(state,chain,forces),p)
        # Replaced arrays must be read anew; retained outputs cannot be reused.
        saved=actual[0].copy();state.local.p=state.local.p*2
        other=executor.flow(state,chain,forces)
        assert other[0].data.ptr!=actual[0].data.ptr
        cp.testing.assert_array_equal(actual[0],saved)
        for a,b in zip((state.local.r,state.box,forces),before[1:]):cp.testing.assert_array_equal(a,b)
        stream.synchronize()


@pytest.mark.parametrize('field',['r','p','m','box','forces','box_p','W'])
def test_native_rejects_before_write(native,field):
    state, chain = data(13, 3)
    forces = cp.ones((13, 3))
    if field == 'forces':
        forces = cp.asfortranarray(forces)
    else:
        owner = chain if field in ('box_p', 'W') else state.local
        if field == 'box':
            owner = state
        setattr(owner, field, getattr(owner, field).astype(cp.float32))
    before=state.local.p.copy();executor=native.Executor(13,[0,1,2],.001,Constants.e_to_mv2)
    assert executor.flow(state,chain,forces) is None
    assert executor.momentum(state,chain,forces) is None
    cp.testing.assert_array_equal(state.local.p,before)


def test_missing_extension_retains_cupy():
    from pydyn import TargetStress
    from tests.test_npt_emt import make_copper_simulation
    from tools._native_execution_reference import native_path
    sim=make_copper_simulation(target_stress=TargetStress.constant(dict.fromkeys('xyz',0.)),barostat=BarostatConfig.iso(1.))
    with native_path(False):report=sim.prepare()
    assert any('CuPy fusion retained' in s for s in report['fallbacks'])
    sim.run(2)


def test_older_native_affine_uses_cupy_for_partial_pressure(native, monkeypatch):
    from pydyn import TargetStress
    from tests.test_npt_emt import make_copper_simulation

    monkeypatch.delattr(native, "active_axis_mtk", raising=False)
    config = BarostatConfig(("x", "y"))
    targets = TargetStress.constant({"x": 0.0, "y": 0.0})
    sim = make_copper_simulation(target_stress=targets, barostat=config)
    report = sim.prepare()
    assert any("CuPy fusion retained" in reason for reason in report["fallbacks"])
    assert sim._execution_plan.native_executor is None
    sim.run(2)
    reference = make_copper_simulation(target_stress=targets, barostat=config)
    reference.run(2)
    cp.testing.assert_allclose(sim.state.local.p, reference.state.local.p, rtol=0, atol=1e-11)


def test_native_plan_and_runtime_force_fallback(native):
    from pydyn import TargetStress
    from tests.test_npt_emt import make_copper_simulation
    sim=make_copper_simulation(target_stress=TargetStress.constant(dict.fromkeys('xyz',0.)),barostat=BarostatConfig.iso(1.))
    report=sim.prepare()
    assert any('Native CUDA' in s for s in report['optimized'])
    evaluator=sim.ensemble.force_evaluator;original=evaluator.compute;calls=[]
    def strided(*args,**kw):
        calls.append(1);result=dict(original(*args,**kw))
        if 'forces' in result:result['forces']=cp.asfortranarray(result['forces'])
        return result
    # Exercise both bound nodes directly; public routing mutation would invalidate.
    nodes=sim._execution_plan.nodes
    for index in (3,5):
        calls.clear()
        with patch.object(evaluator,'compute',new=strided):nodes[index][0](sim.state,sim.conditions,sim.dt*.5)
        assert len(calls)==1


def test_config_mismatch_does_not_select_native(native):
    from pydyn import TargetStress
    from tests.test_npt_emt import make_copper_simulation
    sim=make_copper_simulation(target_stress=TargetStress.constant(dict.fromkeys('xyz',0.)),barostat=BarostatConfig.iso(1.))
    sim.ensemble.op_list[5][0].config=BarostatConfig(('x',))
    report=sim.prepare()
    assert not any('Native CUDA' in s for s in report['optimized'])


def test_resident_reference_fallback_preserves_buffers_and_force_lifetime(native, monkeypatch):
    from pydyn import TargetStress
    from tests.test_npt_emt import make_copper_simulation
    from pydyn.dynamics._npt_fusion import compile_fragment
    from pydyn.dynamics.ensembles.base import _operator_program
    sim = make_copper_simulation(target_stress=TargetStress.constant(dict.fromkeys('xyz', 0.)),
                                 barostat=BarostatConfig.iso(1.))
    sim.initialize()
    program = _operator_program(sim.ensemble.op_list, lookahead=True)
    flow = compile_fragment(sim, program, resident=True)
    executor = flow.native_executor
    assert isinstance(executor, _native_execution.ResidentAffine)
    for method in ('flow', 'box', 'momentum'):
        monkeypatch.setattr(executor, method, lambda *args: None)
    arrays = {name: attrgetter(name)(sim.state) for name in ("local.r", "local.p", "box")}
    from pydyn.dynamics._device_execution import ResidentThermostatGraph
    chain = sim.state.nh_thermostat
    graph = ResidentThermostatGraph(native, sim.state, chain, 3, [.0001])
    evaluator = sim.ensemble.force_evaluator
    compute = evaluator.compute
    calls = []
    def counted(*args, **kwargs):
        calls.append(kwargs['properties'])
        return compute(*args, **kwargs)
    monkeypatch.setattr(evaluator, 'compute', counted)
    flow(sim.state, sim.conditions, sim.dt * .5)
    flow.native_nodes[program[5]](sim.state, sim.conditions, sim.dt)
    flow.native_nodes[program[6]](sim.state, sim.conditions, sim.dt * .5)
    assert len(calls) == 2
    assert all(attrgetter(name)(sim.state) is array for name, array in arrays.items())
    # A graph captured on those buffers remains executable after reference fallback.
    assert graph.thermostat(sim.state, chain, 3. * sim.state.n_global, Constants.kB * 300., Constants.mv2_to_e)
