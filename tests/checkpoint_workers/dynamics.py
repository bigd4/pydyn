"""Run one continuation leg using a newly built MD trajectory."""

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import cupy as cp
import numpy as np
from ase.build import bulk

from pydyn.context import SimulationContext, TargetStress
from pydyn.dynamics import (
    BarostatConfig, MaxwellBoltzmannDistribution, MTTKNPH, MTTKNPT, NVTBerendsen, NVTNoseHoover,
    OptimizedVelocityVerlet, RingPolymerInitializer, Simulation,
)
from pydyn.dynamics.ensembles.spin import SIBSpinOp
from pydyn.dynamics.pimd.operators import PILELangevinOp
from pydyn.dynamics.pimd import BeadForceEvaluator, PIMDMTKNPH, PIMDMTKNPT, PIMDNVE, PIMDNVT
from pydyn.forces.emt_force import EMTForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.schedules import LinearRamp
from pydyn.state import RingPolymerExtension, State
from tools._spin_fixture import make as make_spin


CASES = (
    "optimized", "berendsen", "nhc", "npt_ramp", "npt_pressure_edit", "nph", "llg", "spin_nvt",
    "spin_npt", "tspin_nve", "tspin_nvt", "pimd_nve", "pimd_nvt_seeded",
    "pimd_nvt_default", "pimd_nvt_explicit_rng", "pimd_nvt_numpy_rng", "pimd_npt",
    "pimd_nvt_temperature_edit", "pimd_npt_temperature_edit", "pimd_nph",
)
PREFIX = 3
TOTAL = 7
DT = 0.0002


class GeometryOnlyEMT(EMTForceModel):
    """EMT with the explicit geometry-only contract required by optimized Verlet."""

    geometry_only = True

    def checkpoint_identity(self):
        return super().checkpoint_identity()


def make(kind):
    if kind.startswith(("llg", "spin_", "tspin_")):
        return make_spin(kind, pair=True)
    atoms = bulk("Cu", "fcc", a=3.67, cubic=True)
    atoms.positions[0, 0] += 0.04
    state = State().from_atoms(atoms)
    state.local.p = cp.asarray(np.random.default_rng(142).normal(0, 12, state.local.r.shape))
    evaluator = ForceEvaluator.from_model(EMTForceModel())
    barostat = BarostatConfig.iso(0.15)
    temperature = 300.0
    pressure = 0.2
    if kind == "npt_ramp":
        temperature = LinearRamp(280, 350, 0, DT * TOTAL)
        pressure = LinearRamp(0.2, 0.8, 0, DT * TOTAL)
    stress = dict.fromkeys("xyz", pressure)
    if kind in ("nph", "pimd_nph"):
        stress = {"x": 0.2, "y": 0.15, "z": 0.1}
        barostat = BarostatConfig.aniso(0.15)
    context = SimulationContext(
        target_temp=temperature, target_stress=TargetStress(stress, unit="GPa"),
    )
    initializers = []
    root_seed = None
    if kind.startswith("pimd_"):
        state.register_extension(RingPolymerExtension(P=4))
        initializers = [RingPolymerInitializer()]
        evaluator = BeadForceEvaluator(evaluator, properties=(FORCES, POTENTIAL_ENERGY, VIRIAL))
        if kind == "pimd_nve":
            ensemble = PIMDNVE(evaluator)
        elif kind.startswith("pimd_nvt"):
            rng = None
            if kind == "pimd_nvt_explicit_rng":
                rng = cp.random.default_rng(172)
            elif kind == "pimd_nvt_numpy_rng":
                rng = np.random.default_rng(172)
            ensemble = PIMDNVT(evaluator, rng=rng)
        elif kind.startswith("pimd_npt"):
            ensemble = PIMDMTKNPT(evaluator, barostat=barostat, seed=32)
        else:
            ensemble = PIMDMTKNPH(evaluator, barostat=barostat)
        if kind == "pimd_nvt_seeded":
            root_seed = 42
    elif kind == "optimized":
        state.local.p = None
        initializers = [MaxwellBoltzmannDistribution(300)]
        ensemble = OptimizedVelocityVerlet(ForceEvaluator.from_model(GeometryOnlyEMT()))
    elif kind == "berendsen":
        ensemble = NVTBerendsen(0.05, evaluator)
    elif kind == "nhc":
        ensemble = NVTNoseHoover(0.05, evaluator)
    elif kind.startswith("npt_"):
        ensemble = MTTKNPT(0.05, barostat, evaluator)
    else:
        ensemble = MTTKNPH(barostat, evaluator)
    return Simulation(state, context, DT, initializers, ensemble, trajectory_seed=root_seed)


def frame(sim):
    atoms = sim.state.local
    result = {"r": cp.asnumpy(atoms.r), "p": cp.asnumpy(atoms.p), "box": cp.asnumpy(sim.state.box)}
    result["step"] = np.asarray(sim.step_count)
    result["time"] = np.asarray(sim.time)
    result["target_temp"] = np.asarray(sim.conditions.target_temp)
    result["target_stress"] = np.asarray(list(sim.conditions.target_stress.values()))
    for name, ext in sim.state.iter_extensions():
        if isinstance(ext, RingPolymerExtension):
            result[f"{name}.T_ref"] = np.asarray(ext.T_ref)
        for field, value in vars(ext).items():
            if isinstance(value, cp.ndarray):
                result[f"{name}.{field}"] = cp.asnumpy(value)
    for index, (op, _) in enumerate(sim.ensemble.op_list):
        if type(op) in (SIBSpinOp, PILELangevinOp):
            progress = op.state_dict(sim.state, sim.conditions)
            rng = progress.pop("rng")
            digest = hashlib.sha256(repr(progress).encode())
            if rng is not None:
                if "values" in rng:
                    digest.update(rng["values"])
                else:
                    # The NumPy PCG64 state consists of integers and its name.
                    digest.update(repr(rng).encode())
            result[f"op_rng[{index}]"] = np.frombuffer(digest.digest(), dtype=np.uint8)
    energy = sim.ensemble.get_conserved_energy(sim.state, sim.conditions)
    if energy is not None:
        result["run_energy"] = np.asarray(float(energy))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=CASES)
    parser.add_argument("leg", choices=("continuous", "prefix", "resume"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    cp.random.seed(980 + int(args.leg == "resume"))
    sim = make(args.kind)
    history = []
    sim.attach(lambda driver: history.append(frame(driver)))
    checkpoint = args.directory / "restart.npz"
    pending_pressure_edit = args.kind == "npt_pressure_edit"
    temperature_edit = args.kind.endswith("_temperature_edit")
    if args.leg == "resume":
        if temperature_edit:
            sim.context.target_temp = 350.0
        if pending_pressure_edit:
            sim.context.update_target_stress(dict.fromkeys("xyz", 0.5), unit="GPa")
        state = sim.state
        with patch.object(RingPolymerInitializer, "initialize", side_effect=AssertionError("resampled beads")):
            sim.restore_checkpoint(checkpoint)
        assert sim.state is state
        assert sim.step_count == PREFIX
        assert not history
        restored = frame(sim)
        if args.kind == "pimd_nve":
            mismatched = make(args.kind)
            mismatched.state.register_extension(RingPolymerExtension(P=8))
            original = mismatched.state.local.r
            try:
                mismatched.restore_checkpoint(checkpoint)
            except ValueError as error:
                assert "configuration differs: P" in str(error)
            else:
                raise AssertionError("Restore accepted a different ring bead count")
            assert mismatched.state.local.r is original
            assert not mismatched._failed and mismatched.step_count == 0
            mismatched.run(1)
        steps = TOTAL - PREFIX
    elif args.leg == "prefix":
        steps = PREFIX
    else:
        steps = TOTAL

    if pending_pressure_edit and args.leg != "resume":
        sim.run(PREFIX)
        sim.context.update_target_stress(dict.fromkeys("xyz", 0.5), unit="GPa")
        steps -= PREFIX
    if temperature_edit and args.leg != "resume":
        sim.run(1)
        sim.context.target_temp = 350.0
        steps -= 1
    if steps:
        sim.run(steps)
    if args.leg == "prefix":
        sim.save_checkpoint(checkpoint)
    result = {field: np.stack([step[field] for step in history]) for field in history[0]}
    if args.leg == "resume":
        result.update({f"restored_{field}": value for field, value in restored.items()})
    np.savez(args.directory / f"{args.leg}.npz", **result)


if __name__ == "__main__":
    main()
