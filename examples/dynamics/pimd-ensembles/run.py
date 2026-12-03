"""Unified PIMD example: NVE, NVT, isotropic BZP NPT, MTK aniso/shear NPT, NPH, and restart.
统一的 PIMD 示例：NVE、NVT、各向同性 BZP NPT、MTK 各向异性/剪切 NPT、NPH 与断点续跑验收。

Ensembles (``--ensemble``):
    nve      -- PIMDNVE (free ring + physical forces)
    nvt      -- PIMDNVT (PILE-L thermostat)
    npt      -- PIMDNPT (isotropic BZP barostat)
    npt-mtk  -- PIMDMTKNPT (anisotropic / coupled / shear MTK barostat + PILE-L)
    nph      -- PIMDMTKNPH (anisotropic / coupled / shear MTK barostat, no particle thermostat)

Checkpoint & resume (currently supported for ``nvt`` and ``npt``):
    --save-checkpoint PATH   save checkpoint at the end of the run
    --resume-from PATH       restore into a fresh ``initializer=[]`` driver and continue
    --verify-restart         run the restart acceptance check against an uninterrupted trajectory

Example / 示例::

    python examples/dynamics/pimd-ensembles/run.py --structure cell.xyz --model-file model.pt \
        --ensemble npt-mtk --barostat tri --pressure-gpa 5.0 --shear-gpa 1.0 --beads 4 --steps 200
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import cupy as cp
import torch
from ase.io import read

from pydyn import (
    ForceEvaluator,
    MiaoForceModel,
    OptimizedMiaoForceModel,
    RingPolymerExtension,
    SimulationContext,
    State,
    TargetStress,
    VerletCudaNeighborList,
)
from pydyn.constants import Constants
from pydyn.dynamics import (
    BarostatConfig,
    BeadForceEvaluator,
    MaxwellBoltzmannDistribution,
    PIMDNPT,
    PIMDNVE,
    PIMDNVT,
    PIMDMTKNPH,
    PIMDMTKNPT,
    RingPolymerInitializer,
    Simulation,
    build_signature,
    capture_simulation,
    load_checkpoint,
    require_signature,
    restore_simulation_checkpoint,
    save_checkpoint,
)
from pydyn.dynamics.pimd_verify import compare_trajectories
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL

PROPERTIES = (FORCES, POTENTIAL_ENERGY, VIRIAL)
NORMAL_AXES = ("x", "y", "z")
TOLERANCES = {
    "positions": 500.0 * 1.1920929e-07,
    "momenta": 5000.0 * 1.1920929e-07,
    "box": 500.0 * 1.1920929e-07,
    "clock_step": 0.0,
    "clock_time": 1e-12,
    "thermostat_draws": 0.0,
}
NPT_EXTRA_TOLERANCES = {"barostat_draws": 0.0}


def build_barostat_config(mode: str, tau_p: float) -> BarostatConfig:
    """Construct a BarostatConfig for MTK ensembles."""
    if mode == "iso":
        return BarostatConfig.iso(tau_p)
    if mode == "aniso":
        return BarostatConfig.aniso(tau_p)
    if mode == "tri":
        return BarostatConfig.tri(tau_p)
    if mode in ("xy", "xz", "yz"):
        return BarostatConfig(tuple(mode), mode, tau_p)
    if mode == "z-only":
        return BarostatConfig(("z",), "none", tau_p)
    raise ValueError(f"unsupported barostat mode: {mode!r}")


def build_target_stress(kind: str, barostat_mode: str, pressure_gpa: float, shear_gpa: float):
    """Build TargetStress matching the ensemble and active barostat components."""
    if kind in ("nve", "nvt"):
        return None
    if kind == "npt":
        return TargetStress.constant(
            {"x": pressure_gpa, "y": pressure_gpa, "z": pressure_gpa},
            unit="GPa",
        )
    config = build_barostat_config(barostat_mode, 0.5)
    targets = {
        c: (pressure_gpa if c in NORMAL_AXES else shear_gpa)
        for c in config.components
    }
    return TargetStress.constant(targets, unit="GPa")


def build_ensemble(kind: str, evaluator, args):
    """Instantiate the requested PIMD ensemble using public classes."""
    bead_evaluator = BeadForceEvaluator(evaluator, PROPERTIES)
    if kind == "nve":
        return PIMDNVE(bead_evaluator)
    if kind == "nvt":
        return PIMDNVT(bead_evaluator, tau=args.tau, seed=args.seed)
    if kind == "npt":
        return PIMDNPT(
            bead_evaluator,
            pressure=args.pressure_gpa,
            tau_p=args.tau_p,
            tau_t=args.tau,
            seed=args.seed,
        )
    barostat = build_barostat_config(args.barostat, args.tau_p)
    if kind == "npt-mtk":
        return PIMDMTKNPT(bead_evaluator, barostat, tau_t=args.tau, seed=args.seed)
    if kind == "nph":
        return PIMDMTKNPH(bead_evaluator, barostat, tau_t=args.tau, seed=args.seed)
    raise ValueError(f"unsupported ensemble: {kind!r}")


def build_simulation(atoms, evaluator, args, *, initialize: bool):
    """Build State, Context, Ensemble, and Simulation (initialize=False for resume)."""
    cp.random.seed(args.seed)
    state = State().from_atoms(atoms)
    extension = RingPolymerExtension(
        P=args.beads, T_ref=args.temperature, nm_factor=cp.ones(args.beads)
    )
    state.register_extension(extension)
    target_stress = build_target_stress(
        args.ensemble, args.barostat, args.pressure_gpa, args.shear_gpa
    )
    context = SimulationContext(
        target_temp=args.temperature, constraints=[], target_stress=target_stress
    )
    ensemble = build_ensemble(args.ensemble, evaluator, args)
    if initialize:
        initializers = [RingPolymerInitializer()]
        if args.ensemble == "nph":
            initializers.append(MaxwellBoltzmannDistribution(target_temp=args.temperature))
    else:
        initializers = []
    # Derive a separate ring-initialization stream. The explicit OU seeds in
    # build_ensemble also allow existing CLI checkpoints to resume.
    simulation = Simulation(
        state, context, args.dt_fs * 0.001, initializers, ensemble, trajectory_seed=args.seed
    )
    if initialize:
        simulation.initialize()
    return state, extension, ensemble, simulation


def snapshot(state, extension, ensemble, simulation):
    """Capture live arrays and counters for restart verification."""
    values = {
        "positions": cp.array(extension.bead_r, copy=True),
        "momenta": cp.array(extension.bead_p, copy=True),
    }
    if getattr(state, "box", None) is not None:
        values["box"] = cp.array(state.box, copy=True)
    values["clock_step"] = float(simulation.step_count)
    values["clock_time"] = float(simulation.time)
    values["thermostat_draws"] = float(getattr(ensemble.thermostat, "draws", 0))
    if getattr(ensemble, "barostat", None) is not None:
        values["barostat_draws"] = float(getattr(ensemble.barostat, "draws", 0))
    return values


def verify_restart(atoms, evaluator, args) -> int:
    """Checkpoint and resume, verifying continuation against an uninterrupted run."""
    if args.ensemble not in ("nvt", "npt"):
        raise ValueError(
            "--verify-restart is supported only for 'nvt' and 'npt'; "
            f"{args.ensemble!r} is not in the checkpoint schema"
        )
    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp())
    checkpoint = workdir / "checkpoint"
    report = {"failures": []}
    tolerances = dict(TOLERANCES)
    if args.ensemble == "npt":
        tolerances.update(NPT_EXTRA_TOLERANCES)
    status = 0
    try:
        reference = build_simulation(atoms, evaluator, args, initialize=True)
        signature = require_signature(
            build_signature(reference[3], model_fingerprint=args.model_fingerprint),
            args.ensemble,
        )
        report["signature"] = signature
        reference[3].run(args.steps + args.resume_steps)
        reference_values = snapshot(*reference)

        split = build_simulation(atoms, evaluator, args, initialize=True)
        split[3].run(args.steps)
        artifact = capture_simulation(split[3], model_fingerprint=args.model_fingerprint)
        save_checkpoint(artifact, checkpoint)

        resume = build_simulation(atoms, evaluator, args, initialize=False)
        clock = restore_simulation_checkpoint(
            load_checkpoint(checkpoint), resume[3], model_fingerprint=args.model_fingerprint
        )
        report["restored_clock"] = clock
        resume[3].run(args.resume_steps)
        resumed_values = snapshot(*resume)

        gaps, failures = compare_trajectories(resumed_values, reference_values, tolerances)
        report["gaps"] = gaps
        report["failures"] = failures
        if failures:
            status = 1

        wrong = build_simulation(atoms, evaluator, args, initialize=False)
        wrong[3].dt = args.dt_fs * 0.001 * 2.0
        try:
            restore_simulation_checkpoint(
                load_checkpoint(checkpoint), wrong[3], model_fingerprint=args.model_fingerprint
            )
        except ValueError as error:
            report["different_driver_refused"] = str(error)
        else:
            report["failures"].append("a driver with a different dt was accepted")
            status = 1
    except Exception as error:  # noqa: BLE001
        report["failures"].append(f"{type(error).__name__}: {error}")
        report["status"] = "error"
        status = 1
    finally:
        if args.workdir is None:
            shutil.rmtree(workdir, ignore_errors=True)

    report.setdefault("status", "pass" if status == 0 else "fail")
    print(json.dumps(report, indent=2, default=str))
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--force-backend", choices=("optimized", "torchscript"), default="optimized",
                        help="optimized eager HotPP or an atomic-number-indexed TorchScript export")
    parser.add_argument("--bead-batch-size", type=int, default=1,
                        help="maximum beads per TorchScript forward (1 uses scalar evaluation)")
    parser.add_argument("--bead-batch-max-edges", type=int,
                        help="optional directed-edge budget for each multi-bead forward")
    parser.add_argument(
        "--ensemble",
        choices=("nve", "nvt", "npt", "npt-mtk", "nph"),
        default="nvt",
    )
    parser.add_argument(
        "--barostat",
        choices=("iso", "aniso", "tri", "xy", "xz", "yz", "z-only"),
        default="aniso",
        help="cell control mode for npt-mtk and nph",
    )
    parser.add_argument("--beads", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--pressure-gpa", type=float, default=0.0)
    parser.add_argument(
        "--shear-gpa", type=float, default=0.0,
        help="target shear stress in GPa for active off-diagonal components (e.g. tri)",
    )
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--resume-steps", type=int, default=20,
                        help="continuation steps when --verify-restart is enabled")
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--tau-p", type=float, default=0.5)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--max-neighbors", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--save-checkpoint", default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--verify-restart", action="store_true")
    parser.add_argument("--model-fingerprint", default=None)
    parser.add_argument("--workdir", default=None)
    args = parser.parse_args()

    if args.beads < 1 or args.steps < 1 or args.dt_fs <= 0.0:
        parser.error("require beads >= 1, steps >= 1 and dt-fs > 0")
    if args.bead_batch_size < 1:
        parser.error("--bead-batch-size must be positive")
    if args.bead_batch_max_edges is not None and (args.bead_batch_max_edges < 1 or args.bead_batch_size == 1):
        parser.error("--bead-batch-max-edges requires a positive limit and --bead-batch-size > 1")
    if args.bead_batch_size > 1 and args.force_backend != "torchscript":
        parser.error("bead batching requires --force-backend torchscript")
    if args.verify_restart and (args.save_checkpoint or args.resume_from):
        parser.error("--verify-restart cannot be combined with --save-checkpoint/--resume-from")
    if (args.save_checkpoint or args.resume_from or args.verify_restart) and args.ensemble not in ("nvt", "npt"):
        parser.error(
            f"checkpoint/resume currently supports 'nvt' and 'npt' only, not {args.ensemble!r}"
        )

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp.random.seed(args.seed)

    atoms = read(args.structure)
    if args.force_backend == "torchscript":
        cutoff = float(torch.jit.load(args.model_file, map_location="cpu").cutoff)
    else:
        model = torch.load(args.model_file, map_location="cuda", weights_only=False)
        cutoff = float(model.cutoff)
    neighbor = VerletCudaNeighborList(
        atoms.get_global_number_of_atoms(), args.max_neighbors, cutoff,
        skin=args.skin,
    )
    if args.force_backend == "torchscript":
        provider = MiaoForceModel(neighbor, args.model_file, bead_batch_size=args.bead_batch_size,
                                  bead_batch_max_edges=args.bead_batch_max_edges)
    else:
        provider = OptimizedMiaoForceModel(
            neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
        )
    evaluator = ForceEvaluator.from_model(provider)

    if args.verify_restart:
        return verify_restart(atoms, evaluator, args)

    resuming = args.resume_from is not None
    state, extension, ensemble, simulation = build_simulation(
        atoms, evaluator, args, initialize=not resuming
    )
    if resuming:
        restore_simulation_checkpoint(
            load_checkpoint(args.resume_from), simulation, model_fingerprint=args.model_fingerprint
        )
    simulation.run(args.steps)

    if args.save_checkpoint:
        save_checkpoint(
            capture_simulation(simulation, model_fingerprint=args.model_fingerprint),
            args.save_checkpoint,
        )

    estimators = ensemble.get_estimators(state, simulation.context)
    resolved = simulation.context.resolve(
        step=simulation.step_count, time=float(simulation.time)
    )
    conserved = ensemble.get_conserved_energy(state, resolved)
    target = 1.5 * int(state.N) * Constants.kB * args.temperature
    omega_max = 2.0 * args.beads * Constants.kB * args.temperature / Constants.hbar

    print(f"ensemble         : {args.ensemble}")
    if args.ensemble in ("npt-mtk", "nph"):
        print(f"barostat         : {args.barostat}")
    print(f"beads            : {args.beads}")
    print(f"dt (fs)          : {args.dt_fs}")
    print(f"omega_max*dt     : {omega_max * args.dt_fs * 1e-3:.4f}   (dimensionless)")
    print(f"K_cv (eV)        : {float(estimators['K_cv']):.6f}   (1.5*N*k_B*T = {target:.6f})")
    print(f"K_prim (eV)      : {float(estimators['K_prim']):.6f}   (primitive; prefer K_cv)")
    print(f"p_cv (GPa)       : {float(estimators['p_cv']):.6f}")
    print(f"V_spring (eV)    : {float(estimators['V_spring']):.6f}")
    print(f"volume (A^3)     : {float(state.volume):.3f}")
    if conserved is not None:
        print(f"conserved (eV)   : {float(conserved):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
