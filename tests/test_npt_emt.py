"""Physical trend checks for directional NPT using ASE EMT."""

import math

import cupy as cp
import pytest
from ase.build import bulk

from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext, TargetStress
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.dynamics.ensembles.npt import MTTKNPT
from pydyn.forces.emt_force import EMTForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.dynamics.initializer import MaxwellBoltzmannDistribution
from pydyn.schedules import LinearRamp
from pydyn.dynamics.driver import Simulation
from pydyn.state import State


DT = 0.0005


def make_copper_simulation(
    *,
    target_stress,
    barostat,
    seed=7,
    slab=False,
):
    cp.random.seed(seed)
    atoms = bulk("Cu", "fcc", a=3.70, cubic=True)
    if slab:
        cell = atoms.cell.array.copy()
        cell[2] *= 3.0
        atoms.set_cell(cell, scale_atoms=False)
    state = State().from_atoms(atoms)
    context = SimulationContext(
        target_temp=300.0,
        target_stress=target_stress,
        constraints=[RemoveCOMMomentum()],
    )
    evaluator = ForceEvaluator.from_model(EMTForceModel())
    ensemble = MTTKNPT(
        t_tau=0.05,
        barostat=barostat,
        force_evaluator=evaluator,
    )
    return Simulation(
        state=state,
        context=context,
        dt=DT,
        initializer=[MaxwellBoltzmannDistribution(300.0)],
        ensemble=ensemble,
    )


def box_diagonal(sim):
    return tuple(float(sim.state.box[index, index]) for index in range(3))


def test_emt_positive_hydrostatic_pressure_reduces_volume():
    sim = make_copper_simulation(
        target_stress=TargetStress.constant(
            {"x": 20.0, "y": 20.0, "z": 20.0},
            unit="GPa",
        ),
        barostat=BarostatConfig.iso(p_tau=0.05),
    )
    initial_volume = float(sim.state.volume)
    initial_box = box_diagonal(sim)

    sim.run(200)

    final_volume = float(sim.state.volume)
    assert final_volume < initial_volume, (
        f"expected compression: box {initial_box} -> {box_diagonal(sim)}, "
        f"volume {initial_volume} -> {final_volume}"
    )


def test_emt_x_only_control_keeps_y_and_z_fixed():
    sim = make_copper_simulation(
        target_stress=TargetStress.constant({"x": 20.0}, unit="GPa"),
        barostat=BarostatConfig(("x",), "none", p_tau=0.05),
    )
    initial = sim.state.box.copy()

    sim.run(200)

    assert not cp.allclose(sim.state.box[:, 0], initial[:, 0])
    assert cp.array_equal(sim.state.box[:, 1:], initial[:, 1:]), (
        f"inactive columns changed:\n{initial}\n->\n{sim.state.box}"
    )


def test_emt_xy_coupled_slab_preserves_vacuum_and_aspect_ratio():
    sim = make_copper_simulation(
        target_stress=TargetStress.constant(
            {"x": 5.0, "y": 5.0},
            unit="GPa",
        ),
        barostat=BarostatConfig(("x", "y"), "xy", p_tau=0.05),
        slab=True,
    )
    initial = sim.state.box.copy()
    initial_ratio = float(initial[0, 0] / initial[1, 1])

    sim.run(200)

    final_ratio = float(sim.state.box[0, 0] / sim.state.box[1, 1])
    assert final_ratio == pytest.approx(initial_ratio, rel=1e-10)
    assert cp.array_equal(sim.state.box[:, 2], initial[:, 2]), (
        f"vacuum direction changed:\n{initial}\n->\n{sim.state.box}"
    )


def test_emt_uncoupled_xy_can_change_aspect_ratio():
    sim = make_copper_simulation(
        target_stress=TargetStress.constant(
            {"x": 20.0, "y": -5.0},
            unit="GPa",
        ),
        barostat=BarostatConfig(("x", "y"), "none", p_tau=0.05),
    )
    initial_ratio = float(sim.state.box[0, 0] / sim.state.box[1, 1])

    sim.run(200)

    final_ratio = float(sim.state.box[0, 0] / sim.state.box[1, 1])
    assert abs(final_ratio - initial_ratio) > 1e-5, (
        f"independent targets did not change aspect ratio: "
        f"{initial_ratio} -> {final_ratio}"
    )


def test_emt_static_xy_nonhydrostatic_reports_conserved_energy():
    sim = make_copper_simulation(
        target_stress=TargetStress.constant(
            {"x": 10.0, "y": -2.0},
            unit="GPa",
        ),
        barostat=BarostatConfig(("x", "y"), "none", p_tau=0.05),
    )
    sim.initialize()

    initial = sim.ensemble.get_conserved_energy(sim.state, sim.conditions)
    sim.run(20)
    final = sim.ensemble.get_conserved_energy(sim.state, sim.conditions)

    assert initial is not None
    assert final is not None
    assert math.isfinite(initial)
    assert math.isfinite(final)


def test_emt_scheduled_pressure_ramp_has_no_conserved_energy():
    ramp = LinearRamp(0.0, 20.0, 0.0, 0.1)
    sim = make_copper_simulation(
        target_stress=TargetStress({"x": ramp, "y": ramp}, unit="GPa"),
        barostat=BarostatConfig(("x", "y"), "xy", p_tau=0.05),
        slab=True,
    )
    sim.initialize()

    assert sim.ensemble.get_conserved_energy(sim.state, sim.conditions) is None


def test_emt_xy_shear_changes_shape_without_vacuum_collapse():
    sim = make_copper_simulation(
        target_stress=TargetStress.constant({"xy": 5.0}, unit="GPa"),
        barostat=BarostatConfig(("xy",), "none", p_tau=0.05),
        slab=True,
    )
    initial = sim.state.box.copy()

    sim.run(200)

    assert abs(float(sim.state.box[0, 1])) > 1e-6
    assert cp.array_equal(sim.state.box[:, 2], initial[:, 2])
    assert math.isfinite(float(sim.state.volume))
    assert float(sim.state.volume) > 0.0


def test_emt_linear_pressure_ramp_is_continuous_across_split_runs():
    ramp = LinearRamp(0.0, 20.0, 0.0, 0.1)
    target = TargetStress(
        {"x": ramp, "y": ramp},
        unit="GPa",
    )
    config = BarostatConfig(("x", "y"), "xy", p_tau=0.05)
    one = make_copper_simulation(
        target_stress=target,
        barostat=config,
        seed=11,
        slab=True,
    )
    one.initialize()
    split = make_copper_simulation(
        target_stress=target,
        barostat=config,
        seed=11,
        slab=True,
    )
    split.initialize()

    one.run(200)
    split.run(80)
    split.run(120)

    assert one.step_count == split.step_count == 200
    assert cp.allclose(one.state.local.r, split.state.local.r, rtol=1e-10, atol=1e-12)
    assert cp.allclose(one.state.local.p, split.state.local.p, rtol=1e-10, atol=1e-12)
    assert cp.allclose(
        one.state.box,
        split.state.box,
        rtol=1e-10,
        atol=1e-12,
    )
