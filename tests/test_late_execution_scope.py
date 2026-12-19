"""Supported changes to a running single-GPU trajectory."""

from dataclasses import replace

import cupy as cp
import pytest

from pydyn import FORCES, SimulationContext
from pydyn.constants import Constants
from pydyn.constraints import RemoveCOMMomentum
from pydyn.dynamics import BarostatConfig
from tests.checkpoint_workers.physical_state import InitialFrameRestraint, create
from tests.test_classical_nph import simulation


@pytest.mark.parametrize("kind", ["verlet", "mc", "fire"])
def test_observer_added_after_restore(tmp_path, kind):
    source, _ = create(kind)
    source.step()
    path = source.save_checkpoint(tmp_path / "driver.npz")
    driver, _ = create(kind)
    driver.restore_checkpoint(path)

    frames = []
    driver.observers.append(lambda d: frames.append((d.step_count, d.execution_scope)))
    driver.step()
    assert frames == [(2, "single_gpu")]


@pytest.mark.parametrize("prepared", [False, True])
def test_com_projection_enabled_on_second_step(prepared):
    class StagedContext(SimulationContext):
        def resolve(self, *, step, time):
            current = super().resolve(step=step, time=time)
            return replace(current, constraints=(RemoveCOMMomentum(),)) if step else current

    sim, _ = create("verlet")
    sim.context = StagedContext(target_temp=300)
    momenta = []
    sim.attach(lambda d: momenta.append(d.state.local.p.sum(axis=0)))
    if prepared:
        sim.prepare()
    sim.run(2)

    assert sim.execution_scope == "single_gpu"
    assert float(momenta[0][0]) > 0
    cp.testing.assert_allclose(momenta[1], 0, atol=1e-12)


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
def test_pressure_schedule_replaced_between_steps(npt):
    class Ramp:
        def value_at(self, *, step, time):
            return 1.0 + 0.25 * step

    sim = simulation(BarostatConfig(("x",), p_tau=0.15), npt=npt)
    sim.step()
    sim.context.update_target_stress({"x": Ramp()}, unit="GPa")
    sim.step()

    assert sim.execution_scope == "single_gpu"
    assert sim.conditions.get_target_stress("x", "GPa") == pytest.approx(1.25)


def test_verlet_reanchors_restraint_between_runs():
    sim, _ = create("verlet")
    sim.run(1)
    r, p = sim.state.local.r.copy(), sim.state.local.p.copy()
    new = InitialFrameRestraint()
    sim.ensemble.force_evaluator.registry.register(FORCES, new)
    sim.run(1)

    assert sim.execution_scope == "single_gpu"
    cp.testing.assert_array_equal(new.reference, r)
    # The first kick is zero. The second takes half a step with F = -2 (r_new - r).
    expected = p - sim.dt * Constants.e_to_mv2 * (sim.state.local.r - r)
    cp.testing.assert_allclose(sim.state.local.p, expected, rtol=1e-13, atol=1e-13)
