"""Save and continue completed, nonhydrostatic Cu checkpoints on EMT.
在单独进程中保存或续跑非静水压铜体系，核对已生效和待生效的载荷。
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import cupy as cp
import numpy as np
from ase.build import bulk

from pydyn import SimulationContext, State, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPT, Simulation
from pydyn.dynamics.ensembles.barostat_work import external_work_energy, external_work_gradient_tensor
from pydyn.forces import ForceEvaluator
from pydyn.forces.emt_force import EMTForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import MTTKBarostatExtension


DT = 0.0005
CUT = 6
END = 10


def trajectory(case):
    atoms = bulk("Cu", "fcc", a=3.70, cubic=True)
    atoms.positions[0, 0] += .04
    state = State().from_atoms(atoms)
    state.local.p = cp.asarray(np.random.default_rng(1907).normal(0, 80, state.local.r.shape))
    load = {"x": .3 if case == "units" else 1., "y": -.5}
    if case == "coupled":
        load = {"x": 1., "y": 1., "z": -.5}
    target = TargetStress.constant(load, unit="GPa")
    context = SimulationContext(target_temp=300., target_stress=target)
    config = BarostatConfig(load, "xy" if case == "coupled" else "none", p_tau=.1)
    ensemble = MTTKNPT(.05, config, ForceEvaluator.from_model(EMTForceModel()))
    return Simulation(state, context, DT, [], ensemble)


def change(sim, case):
    if case == "load":
        sim.context.update_target_stress({"x": 5.}, unit="GPa")
    elif case == "units":
        sim.context.update_target_stress({"x": 3000.}, unit="bar")


def frame(sim):
    state = sim.state
    piston = state.mttk_barostat
    work = piston.static_external_work()
    requested = sim.context.resolve(step=sim.step_count, time=sim.time).target_stress
    fields = dict(step=sim.step_count, time=sim.time, conditions_clock=sim._conditions_clock,
                  requested=[requested[name] for name in piston.components],
                  applied=[sim.conditions.target_stress[name] for name in piston.components],
                  dof=piston.pressure_dof, hydrostatic=work.hydrostatic_pressure,
                  gradient=external_work_gradient_tensor(work, state.box),
                  external=external_work_energy(work, state.box))
    fields.update(sim.ensemble.force_evaluator.compute(
        state, sim.conditions, [POTENTIAL_ENERGY, FORCES, VIRIAL]))
    fields["extended_energy"] = sim.ensemble.get_conserved_energy(state, sim.conditions)
    for obj, names in (
        (state.local, ("r", "p", "m")), (state, ("box",)),
        (piston, ("W", "box_p", "R", "xi", "p_xi", "reference_box", "reference_volume",
                  "reference_target_stress", "reference_deviatoric_sigma")),
        (state.nh_thermostat, ("eta", "Q", "p_eta")),
    ):
        fields.update({key: getattr(obj, key) for key in names})
    return {key: cp.asnumpy(value) if isinstance(value, cp.ndarray) else np.asarray(value)
            for key, value in fields.items()}


def run(root, case, prepared, leg):
    stem = root / f"{case}-{prepared}"
    checkpoint = stem.with_suffix(".npz")
    sim = trajectory(case)
    if leg != "resume":
        sim.run(CUT)

    events = []
    origin = MTTKBarostatExtension.bind_static_external_work

    def record(owner, work):
        # A staging check may create its own temporary piston.
        if owner is sim.state.get_extension("mttk_barostat"):
            events.append(sim.step_count)
        origin(owner, work)

    with patch.object(MTTKBarostatExtension, "bind_static_external_work", record):
        change(sim, case)
        if leg == "resume":
            sim.restore_checkpoint(checkpoint)
        elif prepared:
            sim.prepare()
        if leg == "prefix":
            sim.save_checkpoint(checkpoint)
        frames = [frame(sim)]
        assert events == ([CUT] if case == "load" and prepared and leg != "resume" else [])
        if leg != "prefix":
            if prepared and leg == "resume":
                # The checkpoint does not carry the execution plan.
                sim.prepare()
            for _ in range(CUT, END):
                sim.step()
                frames.append(frame(sim))
            expect_change = case == "load" and not (prepared and leg == "resume")
            assert events == ([CUT] if expect_change else [])
    sim.finalize()
    np.savez(f"{stem}-{leg}.npz", **{k: np.stack([row[k] for row in frames]) for k in frames[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("leg", choices=("continuous", "prefix", "resume"))
    args = parser.parse_args()
    for case in ("load", "units", "coupled"):
        for prepared in ((False,) if case == "coupled" else (False, True)):
            run(args.directory, case, prepared, args.leg)
