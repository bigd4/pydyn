"""Independent checks of pressure control at a completed NPT boundary.
独立校验定向压力、扩展变量、首次活塞驱动与真实文件续跑。
"""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT

from tools.npt_statistics import BURN_STEPS, STRIDE, estimate, screen, summarize


# The reference uses the documented PyDyn constants and a host-only, diagonal cell.
CUT, END, DT = 6, 10, 0.0005
KT = 8.617333262145e-5 * 300.
MV2_TO_EV = 1.0364269e-4
GPA_PER_EV_A3 = 160.21766208
L0 = np.full(3, 3.70)


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


def work(lengths, reference, target):
    """Differentiate the external work in logarithmic stretches of the cell."""
    mean = target.mean()
    dev = np.zeros(3)
    dev[:len(target)] = target - mean
    v0 = reference.prod()
    v = lengths.prod()
    strain = (lengths / reference)**2
    energy = mean * (v - v0) + v0 * dev @ (strain - 1) / 2
    gradient = mean * v + v0 * dev * strain
    return energy, np.diag(gradient)


def chain(momentum, masses, dof, position, conjugate, inertia):
    """Host Yoshida composition for one thermostat half, including all three links."""
    w = 1 / (2 - np.cbrt(2))
    for h in np.array([w, 1 - 2*w, w]) * DT / 2:
        def kick(i):
            if i:
                force = conjugate[i-1]**2 / inertia[i-1] - KT
            else:
                force = np.sum(momentum**2 / masses) - dof * KT
            factor = np.exp(-h * conjugate[i+1] / (4 * inertia[i+1]))
            conjugate[i] = factor * (factor * conjugate[i] + h * force / 2)

        for i in (2, 1, 0):
            kick(i)
        position += h * conjugate / inertia
        momentum *= np.exp(-h * conjugate[0] / inertia[0])
        for i in (0, 1, 2):
            kick(i)


def affine(x, rate, source, duration):
    increment = np.expm1(rate * duration)
    integral = np.divide(increment, rate, out=np.full(3, duration), where=rate != 0)
    return x * (1 + increment) + source * integral


def copper(r, lengths):
    atoms = Atoms("Cu4", positions=r, cell=lengths, pbc=True)
    atoms.calc = EMT()
    return atoms


def check_thermodynamics(frame, work_energy):
    atoms = copper(frame["r"], frame["box"].diagonal())
    potential = atoms.get_potential_energy()
    check(frame["potential_energy"], potential)
    check(frame["forces"], atoms.get_forces())
    check(frame["virial"], -atoms.get_volume() * atoms.get_stress(voigt=False))
    kinetic = .5 * MV2_TO_EV * np.sum(frame["p"]**2 / frame["m"][:, None])
    piston = .5 * np.sum(frame["box_p"]**2 / frame["W"])

    def bath(dof, q, p, mass):
        return KT * (dof * q[0] + q[1:].sum()) + .5 * np.sum(p**2 / mass)

    particles = bath(3 * len(atoms), frame["eta"], frame["p_eta"], frame["Q"])
    cell = bath(2, frame["xi"], frame["p_xi"], frame["R"])
    check(frame["extended_energy"], potential + kinetic + piston + particles + cell + work_energy)


def check_first_step(data, reference, target):
    """Compute both chain halves, MTK corrections and piston drives without PyDyn operators."""
    n = len(data["m"][0])
    axes = len(target)
    masses = data["m"][0, :, None]
    W = np.full(axes, (n + 1) * KT * .1**2)
    Q = np.array([3*n, 1., 1., 0.]) * KT * .05**2
    R = np.full(4, KT * .1**2)
    Q[-1] = R[-1] = 1.
    for field, value in (("W", W), ("Q", Q), ("R", R)):
        check(data[field][0], value)
    # Two independent strains in both tests, including xy coupled with independent z.
    np.testing.assert_array_equal(data["dof"], 2)
    r, p, box_p, eta, p_eta, xi, p_xi = (
        data[key][0].copy() for key in ("r", "p", "box_p", "eta", "p_eta", "xi", "p_xi")
    )
    lengths = data["box"][0].diagonal()

    def piston_drive(atoms):
        kinetic = (p**2 / masses).sum(axis=0)[:axes] * MV2_TO_EV
        virial = -atoms.get_volume() * atoms.get_stress()[:axes]
        gradient = work(lengths, reference, target)[1].diagonal()[:axes]
        drive = kinetic + virial - gradient + kinetic.mean() / n
        if axes == 3:
            drive[:2] = drive[:2].mean()
        return drive

    chain(box_p, W, 2, xi, p_xi, R)
    chain(p, masses / MV2_TO_EV, 3*n, eta, p_eta, Q)
    atoms = copper(r, lengths)
    box_p += DT / 2 * piston_drive(atoms)
    # The piston is constant during box drift. Its first half-step is observable
    # from the measured stretches without replacing an operator or disabling fusion.
    ratios = data["box"][1].diagonal() / lengths
    check(W * np.log(ratios[:axes]) / DT, box_p)
    rates = np.zeros(3)
    rates[:axes] = box_p / W
    friction = -rates.copy()
    friction[:axes] -= rates[:axes].mean() / n
    p = affine(p, friction, atoms.get_forces() / MV2_TO_EV, DT / 2)
    r = affine(r, rates, p / masses, DT)
    lengths = lengths * np.exp(DT * rates)
    atoms = copper(r, lengths)
    p = affine(p, friction, atoms.get_forces() / MV2_TO_EV, DT / 2)
    box_p += DT / 2 * piston_drive(atoms)
    chain(p, masses / MV2_TO_EV, 3*n, eta, p_eta, Q)
    chain(box_p, W, 2, xi, p_xi, R)
    for key, value in dict(box=np.diag(lengths), r=r, p=p, box_p=box_p, eta=eta,
                           p_eta=p_eta, xi=xi, p_xi=p_xi).items():
        check(data[key][1], value)


def check_stage(data, case, prepared):
    original = {"load": [1., -.5], "units": [.3, -.5], "coupled": [1., 1., -.5]}[case]
    previous = np.asarray(original) / GPA_PER_EV_A3
    requested = np.array([5., -.5]) / GPA_PER_EV_A3 if case == "load" else previous
    deformed = data["box"][0].diagonal()
    assert np.max(np.abs(deformed - L0)) > 1e-6
    if case != "coupled":
        np.testing.assert_array_equal(data["box"][:, 2, 2], L0[2])
    else:
        check(data["box"][:, 0, 0], data["box"][:, 1, 1])
    times = np.cumsum([0.] + [DT] * END)
    for j, step in enumerate(range(CUT, END + 1)):
        clock = step if j == 0 and prepared else step - 1
        updated = case == "load" and (j > 0 or prepared)
        target = requested if updated else previous
        reference = deformed if updated else L0
        assert data["step"][j] == step and data["time"][j] == times[step]
        np.testing.assert_array_equal(data["conditions_clock"][j], [clock, times[clock]])
        np.testing.assert_array_max_ulp(data["requested"][j], requested, maxulp=2)
        np.testing.assert_array_max_ulp(data["applied"][j], target, maxulp=2)
        np.testing.assert_array_max_ulp(data["reference_target_stress"][j],
                                        np.diag(np.pad(target, (0, 3-len(target)))), maxulp=2)
        np.testing.assert_array_equal(data["reference_box"][j], np.diag(reference))
        check(data["reference_volume"][j], reference.prod())
        check(data["hydrostatic"][j], target.mean())
        deviator = np.pad(target - target.mean(), (0, 3-len(target)))
        check(data["reference_deviatoric_sigma"][j], np.diag(reference.prod() * deviator / reference**2))
        energy, gradient = work(data["box"][j].diagonal(), reference, target)
        check(data["external"][j], energy)
        check(data["gradient"][j], gradient)
        check_thermodynamics({key: values[j] for key, values in data.items()}, energy)
    check_first_step(data, deformed if case == "load" else L0, requested)


def test_directional_checkpoint_in_fresh_process(tmp_path):
    """Compare pending and bound edits to separate continuous controls and a numerical reference.
    同一形变边界的待生效与已生效载荷分别对照连续运行和独立计算，防止续跑悄悄改变压力阶段。
    """
    for leg in ("continuous", "prefix", "resume"):
        subprocess.run([sys.executable, "-m", "tests.checkpoint_workers.pressure", str(tmp_path), leg],
                       cwd=Path(__file__).resolve().parents[1], check=True, timeout=180)
    for case in ("load", "units", "coupled"):
        if case != "coupled":
            with (np.load(tmp_path / f"{case}-False-prefix.npz") as pending,
                  np.load(tmp_path / f"{case}-True-prefix.npz") as bound):
                for key in ("r", "p", "box", "box_p", "eta", "p_eta", "xi", "p_xi"):
                    np.testing.assert_array_equal(pending[key], bound[key], err_msg=key)
        for prepared in ((False,) if case == "coupled" else (False, True)):
            stem = tmp_path / f"{case}-{prepared}"
            with (np.load(f"{stem}-continuous.npz") as continuous,
                  np.load(f"{stem}-prefix.npz") as prefix,
                  np.load(f"{stem}-resume.npz") as resume):
                check_stage(dict(resume), case, prepared)
                assert set(continuous.files) == set(resume.files) == set(prefix.files)
                for key in continuous.files:
                    message = f"{case}, prepared={prepared}, {key}"
                    actual = resume[key]
                    assert actual.dtype == prefix[key].dtype == continuous[key].dtype, message
                    assert actual[:1].tobytes() == prefix[key].tobytes(), message
                    if key in {"step", "time", "conditions_clock", "requested", "applied", "dof"}:
                        np.testing.assert_array_equal(actual, continuous[key], err_msg=message)
                    else:
                        np.testing.assert_allclose(actual, continuous[key], rtol=0, atol=1e-10,
                                                   err_msg=message)


def test_correlated_records_reduce_effective_count():
    """Repeated observations within one block must not look independent.
    同一批中重复的观测不应被当作相互独立的样本。
    """
    values = np.random.default_rng(157).normal(size=400)
    independent = estimate(values)
    correlated = estimate(np.repeat(values, 10))
    assert correlated["lag_one"] > .8
    assert correlated["ess"] < 2 * len(values)
    assert correlated["mean_se"] >= .8 * independent["mean_se"]
    with pytest.raises(ValueError):
        estimate(np.ones(400))


def test_pressure_variance_uses_its_own_correlation_time():
    """Similar mean pressures may hide different, slowly varying fluctuations.
    压力均值一致时仍需单独评估慢变波动的自相关和方差差异。
    """
    # Oscillations about a fixed mean with an amplitude that persists across
    # many observations. The signed series and the squared series decorrelate
    # on different scales.
    rng = np.random.default_rng(283)
    n = 32_000
    amplitude = np.repeat(rng.uniform(.1, .4, n // 20), 20)
    oscillation = np.tile([-1., 1.], n // 2) * amplitude
    steps = np.arange(STRIDE, BURN_STEPS + n * STRIDE + 1, STRIDE)

    def analyze(offset, scale):
        signal = np.zeros(len(steps))
        signal[-n:] = offset + scale * oscillation
        rows = np.column_stack((steps, 300 + signal, .5 + signal, 4382 - signal,
                                1 + signal, 1 + signal, -.5 + signal))
        return summarize(rows, sample_steps=n * STRIDE)

    first = analyze(0, 1)
    second = analyze(0, 2)
    pressure = first["pressure_GPa"]
    squared = pressure["centered_square"]
    check(squared["mean"], np.mean(oscillation**2))
    assert squared["ess"] < pressure["ess"] / 5
    assert screen(first, second)[1]
    z, passed = screen(first, second, variance=True)
    assert not passed and z["pressure_GPa"] > 5
    # Recenter each half independently when their means differ.
    shifted = analyze(np.repeat([-.2, .2], n // 2), 1)["pressure_GPa"]
    assert shifted["split_z"] > 5
    check(shifted["centered_square"]["split_z"], squared["split_z"])
