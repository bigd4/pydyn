"""Check one real Flash He-864 MTTKNPT load change in separate processes.

Run python -m tests.gpu_checks.flash_npt from the checkout, outside mocked
pytest. Only load trusted local models. The short pressure trace checks the
dynamics and continuation. It does not establish NPT equilibration.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from ase import Atoms
from ase.io import read
from ase.neighborlist import neighbor_list

from tests.checkpoint_workers.pressure_reference import KT, chain, work
from tools._hotpp_flash import FLASH_REVISION, build_flash, flash_counters, flash_info
from tools._hotpp_reference import _hotpp_energy, image_digest
from tools.npt_statistics import COLUMNS, digest


DT = .00005  # ps
CUT, END, TRACE, STRIDE = 8, 20, 200, 5
LEGS = ("control", "repeat", "prefix", "resume")
GPA = 160.21766208
MV2_TO_EV = 1.0364269e-4
OLD, NEW = np.array([[74., 74., 72.], [74., 74., 76.]]) / GPA
# Absolute component ceilings. Report repeat differences independently.
LIMITS = dict(energy_eV_atom=1e-4, force_eV_A=1e-3, virial_eV_atom=1e-3,
              pressure_GPa=.05, position_A=1e-5, velocity_A_ps=.005, box_A=1e-5,
              piston_eV_ps=1e-3, chain_position=1e-5, chain_momentum_eV_ps=1e-5)


def write(path, result):
    path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


def trajectory(args, table):
    from pydyn import SimulationContext, State, TargetStress
    from pydyn.dynamics import BarostatConfig, MTTKNPT, Simulation
    from pydyn.forces import ForceEvaluator
    from pydyn.neighbors import SharedNeighborList

    atoms = read(args.structure)
    if (len(atoms) != 864 or not np.all(atoms.numbers == 2) or not atoms.pbc.all()
            or not atoms.has("momenta") or not np.array_equal(atoms.cell.array, np.eye(3)*atoms.cell[0, 0])):
        raise ValueError("Use the P05 fully periodic cubic He-864 structure with ASE momenta")
    model = build_flash(args.model, args.reference_model, table)
    SharedNeighborList.bind({"physical": model}, skin=.3)
    ensemble = MTTKNPT(.05, BarostatConfig("xyz", "xy", p_tau=.1), ForceEvaluator.from_model(model))
    target = TargetStress.constant({"x": 74., "y": 74., "z": 72.}, unit="GPa")
    context = SimulationContext(target_temp=300., target_stress=target)
    return Simulation(State().from_atoms(atoms), context, DT, [], ensemble), model


def change(sim):
    sim.context.update_target_stress({"z": 76.}, unit="GPa")


def reject_other_table(args, checkpoint):
    """A restart script accidentally selects a different radial approximation."""
    sim, model = trajectory(args, "inline" if args.radial_table == "off" else "off")
    change(sim)
    before = (sim.state.local.r.get(), sim.state.local.p.get(), sim.state.box.get())
    try:
        sim.restore_checkpoint(checkpoint)
    except ValueError as exc:
        if "Checkpoint mismatch" not in str(exc) or "radial_table" not in str(exc):
            raise
        if sim.step_count or sim.time or model.evaluation_count or list(sim.state.iter_extensions()):
            raise RuntimeError("Changed the fresh simulation before rejecting the table") from exc
        for array, data in zip((sim.state.local.r, sim.state.local.p, sim.state.box), before):
            np.testing.assert_array_equal(array.get(), data)
        return str(exc)
    raise RuntimeError("Accepted an incompatible radial approximation")


def run(args):
    import cupy as cp
    import pydyn
    import torch
    from tests.checkpoint_workers.pressure import frame

    if Path(pydyn.__file__).resolve().parents[1] != Path(__file__).resolve().parents[2]:
        raise RuntimeError("Imported PyDyn from a different checkout")
    leg, out = args.worker, args.output
    checkpoint = out / "restart.npz"
    sim, model = trajectory(args, args.radial_table)
    rows = []

    def observe(driver):
        pressure = cp.asnumpy(driver.ensemble.get_stress(driver.state, driver.conditions, unit="GPa"))
        rows.append([driver.step_count, driver.conditions.get_temperature(driver.state),
                     pressure.trace()/3, float(driver.state.volume), *pressure.diagonal()])

    def save():
        values = frame(sim)
        pressure = sim.ensemble.get_stress(sim.state, sim.conditions, unit="GPa")
        view = model.neighbor_list
        i, j, _ = view.find_neighbor(sim.state)
        images = image_digest(cp.asnumpy(i), cp.asnumpy(j), cp.asnumpy(view.last_image_shifts))
        np.savez(out / f"{leg}-{sim.step_count}.npz", **values, pressure=cp.asnumpy(pressure),
                 images=images, edges=len(i), z=cp.asnumpy(sim.state.local.atomic_number))

    sim.attach(observe, interval=STRIDE)
    info = dict(flash=flash_info(model), torch=str(torch.__version__), cupy=cp.__version__,
                gpu=torch.cuda.get_device_name(), cuda_driver=cp.cuda.runtime.driverGetVersion())
    try:
        if leg == "resume":
            change(sim)
            sim.restore_checkpoint(checkpoint)
            if model.evaluation_count:
                raise RuntimeError("Loading the checkpoint evaluated the model")
        else:
            sim.initialize()
            save()
            sim.run(CUT)
            change(sim)
        if leg == "prefix":
            sim.save_checkpoint(checkpoint)
        save()
        if leg != "prefix":
            for step in (CUT+1, 2*STRIDE, END):
                sim.run(step - sim.step_count)
                save()
        if leg == "control":
            sim.run(TRACE - END)
            save()
    finally:
        sim.finalize()
    info.update(rows=rows, graph=flash_counters(model), calls=model.evaluation_count)
    if leg == "resume":
        info["rejected"] = reject_other_table(args, checkpoint)
    write(out / f"{leg}.json", info)


def compare(a, b):
    """Compare like-for-like short records, with velocity errors in Å/ps."""
    n = len(a["m"])
    for k in ("step", "time", "conditions_clock", "requested", "applied", "dof", "m", "z", "Q", "W", "R"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)

    def delta(k):
        return float(np.max(np.abs(a[k] - b[k])))

    return dict(energy_eV_atom=delta("potential_energy")/n, force_eV_A=delta("forces"),
                virial_eV_atom=delta("virial")/n, pressure_GPa=delta("pressure"),
                position_A=delta("r"), velocity_A_ps=float(np.max(abs(a["p"]-b["p"])/a["m"][:, None])),
                box_A=delta("box"), piston_eV_ps=delta("box_p"),
                chain_position=max(delta("eta"), delta("xi")),
                chain_momentum_eV_ps=max(delta("p_eta"), delta("p_xi")))


def stage(data, step, initial_box, changed_box):
    """Only the first step *after* the pending stress edit can rebind work."""
    lengths = data["box"].diagonal()
    reference = initial_box if step <= CUT else changed_box
    target = OLD if step <= CUT else NEW
    clock = max(0, step - 1)
    times = np.cumsum([0.] + [DT] * step)
    np.testing.assert_array_equal([data["step"], data["time"], data["dof"]], [step, times[step], 2])
    np.testing.assert_array_equal(data["conditions_clock"], [clock, times[clock]])
    np.testing.assert_array_max_ulp(data["requested"], OLD if step < CUT else NEW, maxulp=2)
    np.testing.assert_array_max_ulp(data["applied"], target, maxulp=2)
    np.testing.assert_array_max_ulp(data["reference_target_stress"], np.diag(target), maxulp=2)
    np.testing.assert_array_equal(data["reference_box"], reference)
    np.testing.assert_array_equal(data["box"], np.diag(lengths))
    np.testing.assert_array_equal(lengths[0], lengths[1])
    energy, gradient = work(lengths, reference.diagonal(), target)
    np.testing.assert_allclose(data["external"], energy, atol=1e-10, rtol=2e-12)
    np.testing.assert_allclose(data["gradient"], gradient, atol=1e-10, rtol=2e-12)


def oracle(model, data):
    atoms = Atoms(numbers=data["z"], positions=data["r"], cell=data["box"], pbc=True)
    edges = neighbor_list("ijS", atoms, float(model.cutoff))
    if image_digest(*edges) != data["images"]:
        raise ValueError("Directed periodic edges differ from ASE")
    energy, force, virial = _hotpp_energy(model, atoms, edges)
    p = data["p"]
    kinetic = p.T @ (p / data["m"][:, None]) * MV2_TO_EV
    pressure = (kinetic + virial) / atoms.get_volume() * GPA
    n = len(atoms)
    return virial, dict(energy_eV_atom=float(abs(data["potential_energy"] - energy))/n,
                        force_eV_A=float(abs(data["forces"] - force).max()),
                        virial_eV_atom=float(abs(data["virial"] - virial).max())/n,
                        pressure_GPa=float(abs(data["pressure"] - pressure).max()))


def half_kick(a, b, virial):
    """Infer the first resumed piston half-kick from the measured box drift."""
    p, box_p, eta, p_eta, xi, p_xi = (a[k].copy() for k in ("p", "box_p", "eta", "p_eta", "xi", "p_xi"))
    n, mass = len(p), a["m"][:, None] / MV2_TO_EV
    W = np.full(3, (n + 1)*KT*.1**2)
    np.testing.assert_allclose(a["W"], W, rtol=2e-12, atol=0)
    chain(box_p, W, 2, xi, p_xi, a["R"], DT)
    chain(p, mass, 3*n, eta, p_eta, a["Q"], DT)
    kinetic = (p**2 / mass).sum(axis=0)
    lengths = a["box"].diagonal()
    # At this boundary the new reference is the deformed cell itself.
    drive = kinetic + virial.diagonal() - NEW*lengths.prod() + kinetic.mean()/n
    drive[:2] = drive[:2].mean()
    predicted = box_p + .5*DT*drive
    inferred = W * np.log(b["box"].diagonal()/lengths) / DT
    return float(abs(inferred - predicted).max())


def analyze(args, plan):
    import torch

    torch.set_num_threads(2)
    ref = torch.jit.load(str(args.reference_model), map_location="cpu").double().eval()
    out = args.output
    legs = {leg: json.loads((out / f"{leg}.json").read_text()) for leg in LEGS}
    route = legs["control"]["flash"]
    if (any(route[k] != plan[k] for k in ("model_sha256", "reference_sha256", "hotpp_revision",
                                          "radial_table")) or route["backend"] != "flash"
            or not route["fused_layers"] or route["compensated"]):
        raise ValueError("Unmatched Flash route")
    for leg, info in legs.items():
        if info["flash"] != route or info["graph"]["captures"] < 1:
            raise ValueError(f"Wrong dispatch or no CUDA Graph capture for {leg}")
        rows = np.asarray(info["rows"])
        first = 2*STRIDE if leg == "resume" else STRIDE
        last = {"control": TRACE, "prefix": CUT}.get(leg, END)
        np.testing.assert_array_equal(rows[:, 0], np.arange(first, last+1, STRIDE))
        if not np.isfinite(rows).all() or np.any(rows[:, [1, 3]] <= 0):
            raise ValueError(f"Nonfinite output or nonpositive temperature/volume in {leg}")
        np.testing.assert_allclose(rows[:, 2], rows[:, 4:].mean(axis=1), atol=1e-10, rtol=0)

    def load(leg, step):
        with np.load(out / f"{leg}-{step}.npz") as saved:
            data = dict(saved)
        for k, value in data.items():
            if k != "images" and not np.isfinite(value).all():
                raise ValueError(f"Nonfinite {leg} step {step} field {k}")
        return data

    errors = {"repeat": {}, "restart": {}, "oracle": {}}
    for leg in ("control", "repeat", "prefix", "resume"):
        initial = load("control" if leg == "resume" else leg, 0)["box"]
        boundary = load(leg, CUT)
        if abs(boundary["box"] - initial).max() < 1e-6:
            raise ValueError("Need a deformed load-change boundary")
        if leg == "resume":
            prefix = load("prefix", CUT)
            for k in ("r", "p", "box", "box_p", "eta", "p_eta", "xi", "p_xi", "W", "Q", "R",
                      "reference_box", "reference_volume", "reference_target_stress",
                      "reference_deviatoric_sigma"):
                if prefix[k].dtype != boundary[k].dtype or prefix[k].tobytes() != boundary[k].tobytes():
                    raise ValueError(f"Changed {k} across disk restart")
        steps = [CUT] if leg == "resume" else [0, CUT]
        if leg != "prefix":
            steps.extend((CUT+1, 2*STRIDE, END))
        if leg == "control":
            steps.append(TRACE)
        for step in steps:
            data = load(leg, step)
            stage(data, step, initial, boundary["box"])
            key = f"{leg}-{step}"
            if leg != "control":
                group = "repeat" if leg == "repeat" else "restart"
                errors[group][key] = compare(data, load("control", step))
            if leg in ("control", "resume"):
                virial, errors["oracle"][key] = oracle(ref, data)
                if step == CUT:
                    errors["oracle"][key]["half_kick_eV_ps"] = half_kick(data, load(leg, CUT+1), virial)
    issues = [f"{group} {key} {metric}" for group, measures in errors.items()
              for key, values in measures.items() for metric, value in values.items()
              if value > plan["limits"][metric]]
    report = dict(legs=legs, errors=errors, limit_violations=issues)
    write(out / "report.json", report)
    if issues:
        raise SystemExit("Outside declared limits: " + ", ".join(issues))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "reference-model", "structure", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--radial-table", choices=("off", "inline"), default="off")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect-only", action="store_true")
    mode.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--worker", choices=LEGS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run(args)
        return
    plan = dict(hotpp_revision=FLASH_REVISION, model_sha256=digest(args.model),
                reference_sha256=digest(args.reference_model), structure_sha256=digest(args.structure),
                radial_table=args.radial_table, dt_ps=DT, save=CUT, short=END, trace=TRACE,
                stride=STRIDE, columns=["step", *COLUMNS], target_K=300., couple="xy",
                thermostat_ps=.05, barostat_ps=.1, target_GPa=[[74., 74., 72.], [74., 74., 76.]],
                limits=dict(LIMITS, half_kick_eV_ps=.5*DT*864*LIMITS["virial_eV_atom"] + 1e-9))
    if not args.analyze_only:
        args.output.mkdir(parents=True)
        write(args.output / "plan.json", plan)
        for leg in LEGS:
            print("Running", leg, flush=True)
            subprocess.run([sys.executable, "-m", "tests.gpu_checks.flash_npt",
                            *sys.argv[1:], "--worker", leg], check=True)
    elif json.loads((args.output / "plan.json").read_text()) != plan:
        parser.error("Collection plan and analysis parameters or inputs differ")
    if not args.collect_only:
        analyze(args, plan)


if __name__ == "__main__":
    main()
