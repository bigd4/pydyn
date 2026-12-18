"""Copy a populated spin state before branching a Monte Carlo trajectory."""

import cupy as cp
import numpy as np

from pydyn.context import SimulationContext
from pydyn.forces import ForceEvaluator
from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
from pydyn.forces.properties import MAGNETIC_ENERGY
from pydyn.mc import (
    CanonicalTarget,
    CartesianSpinMove,
    ForceEvaluatorEnergy,
    MetropolisSampler,
    MonteCarlo,
)
from pydyn.state import CanonicalSpinExtension, State


def _state():
    return State(
        r=cp.array([[3., 3., 4.], [5.5, 3., 4.], [4.25, 5.1, 4.]]),
        m=cp.full(3, 55.845),
        atomic_number=cp.full(3, 26),
        box=cp.diag(cp.array([14., 14., 16.])),
        pbc=np.array([True, True, False]),
    )


def _spin(cls=CanonicalSpinExtension):
    return cls(
        spins=cp.array([[0.2, -0.1, 0.05], [0.12, 0.04, 0.02], [-0.15, 0.08, 0.03]]),
        inertias=cp.ones(3),
    )


def _driver(state):
    model = LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0)
    energy = ForceEvaluatorEnergy(ForceEvaluator.from_model(model), [MAGNETIC_ENERGY])
    sampler = MetropolisSampler([CartesianSpinMove(0.25)], energy, CanonicalTarget(), seed=23)
    return MonteCarlo(state, SimulationContext(target_temp=300.0), sampler, attempts_per_sweep=3)


def _arrays(state):
    return {
        "r": state.local.r,
        "m": state.local.m,
        "atomic_number": state.local.atomic_number,
        "box": state.box,
        "spins": state.spin.spins,
        "momenta": state.spin.momenta,
        "inertias": state.spin.inertias,
        "active_mask": state.spin.active_mask,
    }


def test_spin_mc_branch_updates_both_names_and_leaves_source_unchanged():
    """Both names must follow accepted moves without changing the source trajectory.
    副本的两个注册名须同步反映已接受的移动，源轨迹保持不变。
    """
    source = _state()
    spin = _spin()
    source.register_extension(spin)
    source.register_extension(spin, name="moments")
    driver = _driver(source)
    driver.run(3)
    progress = driver.sampler.state_dict()
    original = _arrays(source)
    snapshot = {name: value.copy() for name, value in original.items()}
    pbc = source.pbc.copy()

    copied = source.copy()
    assert copied.spin is copied.moments and copied.spin is not spin
    assert copied.local.p is None
    assert isinstance(copied.pbc, np.ndarray) and not np.shares_memory(copied.pbc, source.pbc)
    np.testing.assert_array_equal(copied.pbc, pbc)
    for name, value in _arrays(copied).items():
        assert value.data.ptr != original[name].data.ptr
        cp.testing.assert_array_equal(value, snapshot[name])

    branch = _driver(copied)
    branch.run(3)
    assert branch.step_count == 3 and branch.attempt_count == 9
    assert branch.acceptance_rate > 0
    assert copied.spin is copied.moments and copied.spin is not spin
    assert not cp.array_equal(copied.spin.spins, snapshot["spins"])
    cp.testing.assert_array_equal(copied.moments.spins, copied.spin.spins)

    assert driver.state is source and source.spin is source.moments is spin
    assert driver.step_count == 3 and driver.sampler.state_dict() == progress
    assert source.local.p is None
    np.testing.assert_array_equal(source.pbc, pbc)
    for name, value in _arrays(source).items():
        assert value is original[name]
        cp.testing.assert_array_equal(value, snapshot[name])


def test_interleaved_slots_copy_each_distinct_spin_once():
    """Keep a separate reference spin editable even when its values match.
    参考自旋和活动自旋数值相同时也应分别复制，交错注册顺序不变。
    """
    calls = []

    class TracedSpin(CanonicalSpinExtension):
        def copy(self):
            calls.append(self)
            return super().copy()

    source = _state()
    spin, reference = _spin(TracedSpin), _spin(TracedSpin)
    source.register_extension(spin)
    source.register_extension(reference, name="reference")
    source.register_extension(spin, name="moments")

    copied = source.copy()
    assert calls == [spin, reference]
    assert [name for name, _ in copied.iter_extensions()] == ["spin", "reference", "moments"]
    assert copied.spin is copied.moments and copied.spin is not copied.reference
    assert copied.reference is not reference
    copied.reference.spins[0, 0] += 0.1
    assert not cp.array_equal(copied.reference.spins, reference.spins)
    cp.testing.assert_array_equal(copied.spin.spins, reference.spins)
