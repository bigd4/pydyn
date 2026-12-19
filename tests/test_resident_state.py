from operator import attrgetter
import cupy as cp
import pytest
from tests.test_native_chains import native, simulation


def test_owned_state_stable_across_steps(native):
    sim=simulation();sim.initialize();before=sim.state.copy()
    report=sim.prepare(backend='device')
    assert report['execution_type']=='hybrid'
    names=('local.r','local.p','local.m','box');arrays={n:attrgetter(n)(sim.state) for n in names}
    for n in names:cp.testing.assert_array_equal(attrgetter(n)(sim.state),attrgetter(n)(before))
    sim.run(3)
    assert all(attrgetter(n)(sim.state) is a for n,a in arrays.items())
    assert sim._execution_plan.resident_state.import_count==0
    saved=sim.state.copy();sim.run(1)
    assert not bool(cp.array_equal(saved.local.r,sim.state.local.r))
    assert saved.local.r.data.ptr!=sim.state.local.r.data.ptr
    replacement=sim.state.local.p.copy();replacement*=.99
    sim.state.local.p=replacement;sim.run(1)
    assert sim.state.local.p is arrays['local.p']
    assert sim._execution_plan.resident_state.import_count==1
    sim.prepare(False)
    assert sim.state.local.p is not arrays['local.p']


def test_species_change_requires_prepare(native):
    sim=simulation();sim.prepare(backend='device')
    sim.state.local.atomic_number[0]+=1
    with pytest.raises(RuntimeError,match='species'):sim.run(1)


def test_device_step_follows_same_layout_ase_import(native):
    """An ASE edit must reach the next captured step and survive plan clearing.
    重新导入同布局的 ASE 坐标后，下一步和清除计划后的状态应与原位修改一致。
    """
    control = simulation()
    assert control.prepare(backend="device")["execution_type"] == "hybrid"
    control.run(1)
    control.state.local.r[0, 1] += 0.01
    control.invalidate_caches({"local.r"})
    control.step()
    control.prepare(False)

    sim = simulation()
    state = sim.state
    assert sim.prepare(backend="device")["execution_type"] == "hybrid"
    sim.run(1)
    resident = state.local.r
    atoms = state.to_atoms()
    atoms.positions[0, 1] += 0.01
    atoms.set_momenta(cp.asnumpy(state.local.p))
    state.from_atoms(atoms, momentum_units="pydyn")
    assert state.local.r is not resident
    sim.invalidate_caches({"local.r"})
    sim.step()
    assert sim.state is state and state.local.r is resident
    cp.testing.assert_array_equal(state.local.r, control.state.local.r)
    sim.prepare(False)
    assert state.local.r is not resident
    cp.testing.assert_array_equal(state.local.r, control.state.local.r)
    cp.testing.assert_array_equal(state.local.p, control.state.local.p)
    cp.testing.assert_array_equal(state.box, control.state.box)
