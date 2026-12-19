"""Physical pressure and cell response through the public PIMD MTK NPT driver."""

import cupy as cp
import numpy as np
import pytest

from pydyn import ForceEvaluator, SimulationContext, State, TargetStress
from pydyn.constants import Constants
from pydyn.dynamics import BarostatConfig, BeadForceEvaluator, MTTKNPT, PIMDMTKNPT, Simulation
from pydyn.forces.base import ForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension


pytestmark = pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")

T = 300.
DT = 0.001
TAU = 0.2
BOX = np.diag([5., 6., 7.])
MASSES = np.array([1., 4.])
CENTERS = np.array([[0.3, 0.7, -0.1], [0.9, -0.5, 0.4]])
PROPERTIES = (FORCES, POTENTIAL_ENERGY, VIRIAL)


class QuarticWell(ForceModel):
    """Independent atoms with V(r) = k |r|^4 / 4, including k=0 for cold gas."""

    implemented_properties = PROPERTIES
    cache_state_fields = frozenset({"r"})
    cache_context_fields = frozenset()

    def __init__(self, k):
        super().__init__()
        self.k = k

    def cache_parameter_key(self):
        return self.k

    def compute(self, state, context, properties=None):
        atoms = state.local if isinstance(state, State) else state
        r = atoms.r
        r2 = cp.sum(r**2, axis=1)
        f = -self.k * r2[:, None] * r
        self.results = {FORCES: f, POTENTIAL_ENERGY: self.k * cp.sum(r2**2) / 4,
                        VIRIAL: r.T @ f}


def _simulation(config, targets, *, r=None, p=None, k=0., box=BOX, pbc=(True,) * 3,
                kind="exact", classical=False):
    if r is None:
        r = CENTERS[None, :, :]
    if p is None:
        p = np.zeros_like(r)
    state = State(r=cp.asarray(r.mean(axis=0)), p=cp.asarray(p.mean(axis=0)), m=cp.asarray(MASSES),
                  box=cp.array(box), atomic_number=cp.array([1, 2]), pbc=cp.array(pbc))
    forces = ForceEvaluator.from_model(QuarticWell(k))
    if classical:
        ensemble = MTTKNPT(0.1, config, forces)
    else:
        state.register_extension(RingPolymerExtension(
            bead_r=cp.array(r), bead_p=cp.array(p), T_ref=T,
        ))
        state.ring_polymer.sync_from_beads(state)
        ensemble = PIMDMTKNPT(BeadForceEvaluator(forces, PROPERTIES), config, seed=17, kind=kind)
    return Simulation(state, SimulationContext(T, TargetStress(targets, unit="eV/A^3")),
                      DT, [], ensemble)


@pytest.mark.parametrize("classical", [False, True], ids=["one-bead", "classical"])
def test_cold_isotropic_hydrostatic_first_step(classical):
    target = 0.012
    sim = _simulation(BarostatConfig.iso(TAU), dict.fromkeys("xyz", target), classical=classical)
    sim.initialize()
    assert sim.ensemble.get_pressure(sim.state, sim.conditions) == 0.
    np.testing.assert_array_equal(sim.state.local.p.get(), 0)
    sim.run(1)
    mass = (len(MASSES) + int(classical)) * Constants.kB * T * TAU**2
    volume = np.linalg.det(BOX)
    # The opening half kick is -dt V P_ext / 2; the cell feels that rate for a full dt.
    expected = BOX * np.exp(-DT**2 * volume * target / (2 * mass))
    np.testing.assert_allclose(sim.state.box.get(), expected, rtol=2e-14, atol=0.)
    assert 0 < float(sim.state.volume) < volume


@pytest.mark.parametrize("mode", ["coupled-plane", "shear"])
def test_cold_periodic_slab_response(mode):
    # A cyclic row permutation moves the vacuum row to index 1; Cartesian z stays inactive.
    box = np.diag([5., 6., 14.])[[1, 2, 0]]
    target = 0.009
    config = (BarostatConfig(("x", "y"), "xy", TAU) if mode == "coupled-plane"
              else BarostatConfig(("xy",), p_tau=TAU))
    sim = _simulation(config, dict.fromkeys(config.components, target), box=box,
                      pbc=(True, False, True), r=np.tile(CENTERS, (4, 1, 1)))
    sim.step()
    mass = 4 * len(MASSES) * Constants.kB * T * TAU**2
    strain = -DT**2 * np.linalg.det(box) * target / (2 * mass)
    if mode == "coupled-plane":
        deformation = np.diag([np.exp(strain), np.exp(strain), 1.])
        assert float(sim.state.volume) < np.linalg.det(box)
    else:
        # Engineering shear rate is twice the symmetric tensor's off-diagonal entry.
        a, b = np.cosh(strain / 2), np.sinh(strain / 2)
        deformation = np.array([[a, b, 0.], [b, a, 0.], [0., 0., 1.]])
        assert np.linalg.solve(box, sim.state.box.get())[0, 1] < 0
    np.testing.assert_allclose(sim.state.box.get(), box @ deformation, atol=1e-14, rtol=2e-14)
    np.testing.assert_array_equal(sim.state.box.get()[:, 2], box[:, 2])


@pytest.mark.parametrize("component", ["z", "xz"])
def test_nonperiodic_axis_rejected_at_public_entry(component):
    config = BarostatConfig((component,), p_tau=TAU)
    sim = _simulation(config, {component: 0.01}, pbc=(True, True, False))
    with pytest.raises(ValueError, match="periodic"):
        sim.run(1)
    assert sim.step_count == 0
    assert not sim.state.has_extension("mttk_barostat")
    np.testing.assert_array_equal(sim.state.box.get(), BOX)


def _reference_virials(r, p, k):
    """Construct CV stress from single-bead outer products without PyDyn estimators."""
    kinetic = sum(np.outer(pc, pc) / m for pc, m in zip(p.mean(axis=0), MASSES))
    kinetic *= Constants.mv2_to_e
    total = kinetic.copy()
    for bead in r:
        for ri, rc in zip(bead, r.mean(axis=0)):
            force = -k * ri.dot(ri) * ri
            total += (np.outer(ri, force) - np.outer(ri - rc, force)) / len(r)
    return kinetic, total


def _xy_drives(kinetic, total, external):
    net = total - external
    correction = np.trace(kinetic[:2, :2]) / (2 * len(MASSES))
    coupled = np.trace(net[:2, :2]) / 2 + correction
    return np.array([coupled, coupled, (net[0, 1] + net[1, 0]) / 2])


@pytest.mark.parametrize("beads", [1, 4])
def test_stress_and_piston_drive_from_observed_cell(beads):
    # The nonlinear forces distinguish bead-averaged virials from a centroid-only force call.
    rng = np.random.default_rng(28)
    r = CENTERS + rng.normal(scale=.3, size=(beads, len(MASSES), 3))
    p = np.array([[38., -13., 7.], [12., 27., -15.]]) + rng.normal(0, 12., r.shape)
    k = 0.7
    config = BarostatConfig(("x", "y", "xy"), "xy", TAU)
    normal, shear = .008, .003
    targets = {"x": normal, "y": normal, "xy": shear}
    sim = _simulation(config, targets, r=r, p=p, k=k)
    sim.initialize()
    volume = np.linalg.det(BOX)
    kinetic, total = _reference_virials(r, p, k)
    stress = sim.ensemble.get_stress(sim.state, sim.conditions, unit="eV/A^3").get()
    np.testing.assert_allclose(stress, total / volume, rtol=2e-13, atol=2e-16)
    pressure = np.trace(total) / (3 * volume) * (Constants.e_to_pV / 1.e4)
    assert sim.ensemble.get_pressure(sim.state, sim.conditions) == pytest.approx(pressure, rel=2e-13)
    if beads == 1:
        classical = _simulation(config, targets, r=r, p=p, k=k, classical=True)
        classical.initialize()
        assert classical.ensemble.get_pressure(classical.state, classical.conditions) == pytest.approx(pressure)

    sim.step()
    # Recover the opening kick from H0^-1 H1. The closing kick and thermostats cannot
    # affect H1. This measures the actual drive without calling an operator directly.
    a, basis = np.linalg.eigh(np.linalg.solve(BOX, sim.state.box.get()))
    log_strain = (basis * np.log(a)) @ basis.T
    mass = beads * len(MASSES) * Constants.kB * T * TAU**2
    conversion = 2 * mass / DT**2
    measured = conversion * np.array([log_strain[0, 0], log_strain[1, 1], 2 * log_strain[0, 1]])
    deviatoric = np.array([[0., shear, 0.], [shear, 0., 0.], [0., 0., 0.]])
    opening = _xy_drives(kinetic, total, volume * (normal * np.eye(3) + deviatoric))
    np.testing.assert_allclose(measured, opening, rtol=1e-10, atol=3e-11)

    # At the deformed cell, the static shear load follows the reference-cell work.
    # The closing chain scales all piston momenta equally and preserves their ratios.
    final_box = sim.state.box.get()
    deformation = np.linalg.solve(BOX, final_box)
    gradient = (normal * np.linalg.det(final_box) * np.eye(3)
                + volume * deformation.T @ deviatoric @ deformation)
    ring = sim.state.ring_polymer
    final_kinetic, final_total = _reference_virials(ring.bead_r.get(), ring.bead_p.get(), k)
    net = opening + _xy_drives(final_kinetic, final_total, gradient)
    piston = sim.state.mttk_barostat.box_p.get()
    assert np.dot(piston, net) > 0
    np.testing.assert_allclose(piston * net[0], net * piston[0], rtol=2e-13, atol=2e-18)


def test_cayley_internal_mode_over_a_changing_cell():
    signs = (-1.)**np.arange(4)
    peaks = []
    for amplitude in (0., 0.02):
        r = np.tile(CENTERS, (4, 1, 1))
        r[:, 0, 0] += amplitude * signs
        sim = _simulation(BarostatConfig.iso(TAU), dict.fromkeys("xyz", 0.012), r=r, kind="cayley")
        sim.step()
        assert float(sim.state.volume) < np.linalg.det(BOX)
        q = sim.state.ring_polymer.bead_r.get()[:, 0, 0]
        peaks.append(signs @ q / len(signs))
    # Subtract the trajectory with identical bath noise and zero initial mode amplitude.
    omega = 2 * len(signs) * Constants.kB * T / Constants.hbar
    full_angle = 2 * np.arctan(omega * DT / 2)
    assert peaks[1] - peaks[0] == pytest.approx(.02 * np.cos(full_angle), abs=3e-15)


@pytest.mark.parametrize("entry", ["step", "run"])
def test_live_cell_must_remain_right_handed_at_public_entry(entry):
    sim = _simulation(BarostatConfig.iso(TAU), dict.fromkeys("xyz", 0.))
    sim.run(1)
    sim.state.box = sim.state.box[[1, 0, 2]].copy()
    before = sim.state.copy()
    with pytest.raises(ValueError, match="right-handed"):
        if entry == "step":
            sim.step()
        else:
            sim.run(2)
    np.testing.assert_array_equal(sim.state.ring_polymer.bead_p.get(),
                                  before.ring_polymer.bead_p.get())
    np.testing.assert_array_equal(sim.state.mttk_barostat.box_p.get(),
                                  before.mttk_barostat.box_p.get())
    assert sim.step_count == 1


def test_static_load_replacement_uses_cell_at_the_step_boundary():
    from pydyn import LinearRamp

    sim = _simulation(BarostatConfig(("x",), p_tau=TAU), {"x": 0.008})
    sim.step()
    sim.context.update_target_stress({"x": LinearRamp(0.008, 0.020, sim.time, 4 * DT)},
                                     unit="eV/A^3")
    sim.run(1)
    piston = sim.state.mttk_barostat
    assert piston.static_external_work() is None
    boundary_box = sim.state.box.copy()
    sim.context.update_target_stress({"x": 0.020}, unit="eV/A^3")
    sim.step()
    np.testing.assert_array_equal(piston.reference_box.get(), boundary_box.get())
    assert float(piston.reference_target_stress[0, 0]) == pytest.approx(0.020)
