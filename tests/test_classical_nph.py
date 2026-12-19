"""Classical MTK NPH trajectories through the public Simulation driver."""

from operator import attrgetter
import cupy as cp
import numpy as np
import pytest
from ase import Atoms

from pydyn import ForceEvaluator, SimulationContext, State, TargetStress
from pydyn.constants import Constants
from pydyn.dynamics import BarostatConfig, MTTKNPH, MTTKNPT, MTTKNPTBarostatOp, Simulation
from pydyn.forces.base import ForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.schedules import Constant, LinearRamp, PiecewiseConstant

pytestmark = pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")


class FreeParticles(ForceModel):
    implemented_properties = (FORCES, POTENTIAL_ENERGY, VIRIAL)

    def compute(self, state, context, properties=None):
        # Also used with a flat BeadView by the PIMD piston tests.
        atoms = state.local if isinstance(state, State) else state
        self.results = {
            FORCES: cp.zeros_like(atoms.r),
            POTENTIAL_ENERGY: 0.0,
            VIRIAL: cp.zeros((3, 3)),
        }


def gas_state(box=None, pbc=True, **import_options):
    atoms = Atoms(
        "He4", positions=[[1, 1, 1], [1, 4, 4], [4, 1, 4], [4, 4, 1]],
        cell=np.eye(3) * 8 if box is None else box, pbc=pbc,
    )
    return State().from_atoms(atoms, **import_options)


def simulation(config, *, state=None, temperature=300.0, targets=None, unit="GPa", dt=0.0005,
               initializers=(), npt=False, hooks=()):
    if targets is None:
        targets = dict.fromkeys(config.components, 1.0)
    context = SimulationContext(temperature, TargetStress(targets, unit=unit))
    evaluator = ForceEvaluator.from_model(FreeParticles())
    ensemble = MTTKNPT(0.1, config, evaluator) if npt else MTTKNPH(config, evaluator)
    return Simulation(gas_state() if state is None else state, context, dt, initializers,
                      ensemble, hooks=hooks)


class UnexpectedInitializer:
    def initialize(self, state, conditions):
        pytest.fail("An initializer ran before the invalid MTK state was rejected")


def assert_rejected_without_writes(sim, reason, *, direct_step=False):
    state = sim.state
    extensions = dict(state.iter_extensions())
    extension_snapshots = {name: ext.state_dict(state, sim.conditions)
                           for name, ext in extensions.items()}
    snapshot = {name: attrgetter(name)(state).copy() for name in ("local.r", "local.p", "local.m", "box")}
    clock = sim.step_count, sim.time
    with pytest.raises((ValueError, RuntimeError), match=reason):
        if direct_step:
            sim.step()
        else:
            sim.run(1)
    assert (sim.step_count, sim.time) == clock
    assert dict(state.iter_extensions()).keys() == extensions.keys()
    for name, original in snapshot.items():
        cp.testing.assert_array_equal(attrgetter(name)(state), original)
    for name, ext in extensions.items():
        assert state.get_extension(name) is ext
        np.testing.assert_equal(ext.state_dict(state, sim.conditions), extension_snapshots[name])


@pytest.mark.parametrize("reduce_cell", [False, True], ids=["original-basis", "reduced-basis"])
def test_cell_basis_handedness_and_cold_particle_control(reduce_cell):
    left_box = (np.eye(3) * 8)[[1, 0, 2]]
    iso = BarostatConfig.iso(0.1)
    left = gas_state(left_box, reduce_cell=reduce_cell)
    assert float(cp.linalg.det(left.box)) == pytest.approx(-512)
    sim = simulation(iso, state=left,
                     initializers=[UnexpectedInitializer()])
    assert_rejected_without_writes(sim, "right-handed")

    right_state = gas_state(left_box, reduce_cell=True, right_handed=True) if reduce_cell else gas_state()
    right = simulation(iso, state=right_state)
    assert float(cp.linalg.det(right.state.box)) == pytest.approx(512)
    right.run(1)
    assert right.step_count == 1
    assert 0 < float(right.state.volume) < 512
    assert float(right.state.kinetic_energy) == 0
    assert not right.state.has_extension("nh_thermostat")
    assert bool(cp.any(right.state.mttk_barostat.p_xi != 0))


@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["generic", "auto", "device"])
@pytest.mark.parametrize("direct_step", [False, True], ids=["run", "step"])
def test_handedness_rechecked_on_running_cell(backend, direct_step):
    sim = simulation(BarostatConfig.iso(0.1))
    if backend:
        sim.prepare(backend=backend)
    sim.run(1)
    sim.state.box[:] = sim.state.box[[1, 0, 2], :]
    assert_rejected_without_writes(sim, "right-handed", direct_step=direct_step)


def test_copied_nph_piston_does_not_bypass_initial_handedness_check():
    config = BarostatConfig.iso(0.1)
    origin = simulation(config)
    origin.run(1)
    copied = simulation(config, state=origin.state.copy(), initializers=[UnexpectedInitializer()])
    assert copied.state.has_extension("mttk_barostat")
    copied.state.box[:] = copied.state.box[[1, 0, 2], :]
    assert_rejected_without_writes(copied, "right-handed")


def test_shared_handedness_check_once_per_nph_driver_entry(monkeypatch):
    from pydyn.dynamics.ensembles import barostat

    validate = barostat.validate_mtk_cell
    calls = 0

    def counted(box):
        nonlocal calls
        calls += 1
        return validate(box)

    monkeypatch.setattr(barostat, "validate_mtk_cell", counted)
    sim = simulation(BarostatConfig.iso(0.1))
    sim.run(3)
    assert calls == 1
    sim.run(2)
    assert calls == 2
    sim.step()
    assert calls == 3
    assert np.isfinite(sim.ensemble.get_conserved_energy(sim.state, sim.conditions))
    assert calls == 3


@pytest.mark.parametrize("temperature", [0.0, -300.0, np.nan])
def test_invalid_mass_temperature_precedes_initialization(temperature):
    sim = simulation(BarostatConfig.iso(0.1), temperature=temperature,
                     initializers=[UnexpectedInitializer()])
    assert_rejected_without_writes(sim, "reference.*temperature")


@pytest.mark.parametrize("copy_frame", [False, True], ids=["same-driver", "copied-piston"])
def test_pbc_change_rejects_active_nonperiodic_axis(copy_frame):
    config = BarostatConfig.iso(0.1)
    sim = simulation(config)
    sim.run(1)
    if copy_frame:
        sim = simulation(config, state=sim.state.copy(), initializers=[UnexpectedInitializer()])
    sim.state.pbc[2] = False
    assert_rejected_without_writes(sim, "periodic")


def test_invalid_nph_periodicity_precedes_before_step_writes():
    class MomentumWriter:
        def before_step(self, sim):
            sim.state.local.p[0, 0] += 1.0

    sim = simulation(BarostatConfig.iso(0.1), hooks=[MomentumWriter()])
    sim.run(1)
    sim.state.pbc[2] = False
    assert_rejected_without_writes(sim, "periodic")


@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["generic", "auto", "device"])
@pytest.mark.parametrize("cell", [
    np.diag([8., 8., 20.]),
    np.array([[6.4, 4.8, 0.], [-4.8, 6.4, 0.], [1.5, -0.5, 20.]]),
], ids=["orthorhombic", "oblique-vacuum-vector"])
def test_lab_xy_slab_contraction_is_invariant_to_cell_row_order(backend, cell):
    pbc = np.array([True, True, False])
    final_boxes = []
    for order in ([0, 1, 2], [1, 2, 0]):
        sim = simulation(BarostatConfig(("x", "y"), "xy", 0.1),
                         state=gas_state(cell[order], pbc[order]))
        if backend:
            sim.prepare(backend=backend)
        sim.run(2)
        box = sim.state.box.get()[np.argsort(order)]
        # Use the plane spacing even when the vacuum vector has an in-plane component.
        area = np.linalg.norm(np.cross(box[0], box[1]))
        height = abs(np.linalg.det(box)) / area
        assert height == pytest.approx(20., rel=1e-12)
        scale = np.linalg.norm(box[:2], axis=1) / np.linalg.norm(cell[:2], axis=1)
        assert 0 < scale[0] < 1
        assert scale[1] == pytest.approx(scale[0], rel=1e-12)
        final_boxes.append(box)
    np.testing.assert_allclose(*final_boxes, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("components", [("x", "z"), ("xz",)], ids=["normal", "shear"])
def test_lab_vacuum_axis_rejected_before_writes_on_reordered_slab(components):
    box = np.diag([8., 8., 20.])[[1, 2, 0]]
    sim = simulation(BarostatConfig(components, p_tau=0.1),
                     state=gas_state(box, [True, False, True]),
                     initializers=[UnexpectedInitializer()])
    assert_rejected_without_writes(sim, "periodic")


@pytest.mark.parametrize("cell, pbc", [
    (np.diag([8., 8., 20.])[[1, 2, 0]], [False, False, True]),
    ([[8., 0., 0.], [0., 6., 4.], [0., -12., 16.]], [True, True, False]),
], ids=["periodic-line", "tilted-plane"])
def test_lab_axis_must_lie_in_the_periodic_subspace(cell, pbc):
    state = gas_state(cell, pbc)
    parallel = simulation(BarostatConfig(("x",), p_tau=0.1), state=state.copy())
    parallel.run(1)
    assert float(parallel.state.volume) < float(state.volume)

    transverse = simulation(BarostatConfig(("y",), p_tau=0.1), state=state,
                            initializers=[UnexpectedInitializer()])
    assert_rejected_without_writes(transverse, "periodic")


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["generic", "auto", "device"])
def test_inactive_z_schedule_preserves_slab_trajectory_and_energy(npt, backend):
    config = BarostatConfig(("x", "y"), p_tau=0.25)
    slab = gas_state(pbc=[True, True, False])
    in_plane = {"x": 1.0, "y": -1.0}
    ramp = LinearRamp(0.0, 2.0, 0.0, 0.001)
    runs = []
    for targets in (in_plane, dict(in_plane, z=3.0), dict(in_plane, z=ramp)):
        sim = simulation(config, state=slab.copy(), targets=targets, dt=0.00025, npt=npt)
        if backend:
            sim.prepare(backend=backend)
        else:
            sim.initialize()
        runs.append(sim)

    reference = runs[0]
    for step in range(9):
        if step:
            for sim in runs:
                sim.step()
        energy = reference.ensemble.get_conserved_energy(reference.state, reference.conditions)
        assert np.isfinite(energy)
        for sim in runs[1:]:
            for field in ("local.r", "local.p", "box"):
                cp.testing.assert_allclose(attrgetter(field)(sim.state), attrgetter(field)(reference.state),
                                           rtol=1e-13, atol=1e-13)
            cp.testing.assert_allclose(sim.state.mttk_barostat.box_p, reference.state.mttk_barostat.box_p,
                                       rtol=1e-13, atol=1e-13)
            assert sim.ensemble.get_conserved_energy(sim.state, sim.conditions) == pytest.approx(
                energy, rel=1e-13, abs=1e-13
            )
    lengths = reference.state.box.diagonal().get()
    assert lengths[0] < 8.0 < lengths[1]
    assert lengths[2] == pytest.approx(8.0)
    # Other consumers of the global target still see the scheduled z pressure.
    assert not runs[2].conditions.target_stress_is_static
    assert runs[2].conditions.get_target_stress("z", unit="GPa") == pytest.approx(2.0)


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["generic", "auto", "device"])
def test_controlled_x_schedule_drives_slab_without_static_energy(npt, backend):
    config = BarostatConfig(("x", "y"), p_tau=0.25)
    slab = gas_state(pbc=[True, True, False])
    # Both protocols start with the same target and the same piston momenta.
    reference = simulation(config, state=slab.copy(), targets={"x": 0.0, "y": 0.0}, npt=npt)
    driven = simulation(config, state=slab, targets={"x": LinearRamp(0.0, 2.0, 0.0, 0.001),
                                                    "y": 0.0}, npt=npt)
    for sim in (reference, driven):
        if backend:
            sim.prepare(backend=backend)
        sim.run(6)
    assert driven.conditions.get_target_stress("x", unit="GPa") == pytest.approx(2.0)
    assert driven.state.mttk_barostat.static_external_work() is None
    assert driven.ensemble.get_conserved_energy(driven.state, driven.conditions) is None
    assert driven.state.box[0, 0] < reference.state.box[0, 0]
    assert float(driven.state.box[2, 2]) == pytest.approx(8.0)


class RecordedPressure(Constant):
    # Constant's inherited equality compares only the declared starting value.
    def __init__(self, first_increase=None):
        super().__init__(1.0)
        self.first_increase = first_increase
        self.calls = []

    def value_at(self, *, step, time):
        self.calls.append(step)
        pressure = self.value + step
        if self.first_increase is not None and step >= self.first_increase:
            pressure += 1.0
        return pressure


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["generic", "auto", "device"])
@pytest.mark.parametrize("direct_step", [False, True], ids=["continuous-run", "direct-step"])
def test_coupled_pressure_stops_at_first_resolved_mismatch(npt, backend, direct_step):
    x, y = RecordedPressure(), RecordedPressure(first_increase=2)
    assert x == y
    sim = simulation(BarostatConfig(("x", "y"), "xy", 0.1), targets={"x": x, "y": y}, npt=npt)
    sim.state.local.p[0, 0] = 0.1
    completed = []

    def save_completed_step(sim):
        completed.append((sim.step_count, sim.time, sim.state.copy(), sim.conditions))

    sim.attach(save_completed_step, interval=2)
    if backend:
        sim.prepare(backend=backend)
    else:
        sim.initialize()
    x.calls.clear()
    y.calls.clear()
    if direct_step:
        sim.step()
        sim.step()
    with pytest.raises(ValueError, match="(?i)coupled"):
        if direct_step:
            sim.step()
        else:
            sim.run(4)

    assert x.calls == y.calls == [0, 1, 2]
    (step, time, saved, conditions), = completed
    assert (sim.step_count, sim.time) == (step, time) == (2, 2 * sim.dt)
    assert sim.conditions is conditions
    assert 0 < float(saved.volume) < 512
    for field in ("local.r", "local.p", "local.m", "box"):
        cp.testing.assert_array_equal(attrgetter(field)(sim.state), attrgetter(field)(saved))
    for name, ext in saved.iter_extensions():
        current = sim.state.get_extension(name, required=True)
        np.testing.assert_equal(current.state_dict(sim.state, sim.conditions),
                                ext.state_dict(saved, sim.conditions))


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
def test_initial_coupled_pressure_mismatch_precedes_initializer(npt):
    x, y = RecordedPressure(), RecordedPressure(first_increase=0)
    sim = simulation(BarostatConfig(("x", "y"), "xy", 0.1), targets={"x": x, "y": y},
                     initializers=[UnexpectedInitializer()], npt=npt)
    assert_rejected_without_writes(sim, "(?i)coupled")
    assert x.calls == y.calls == [0]


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
def test_coupled_pressure_mismatch_precedes_before_step_hook(npt):
    class MomentumWriter:
        def before_step(self, sim):
            sim.state.local.p[0, 0] += 1.0

    x, y = RecordedPressure(), RecordedPressure(first_increase=1)
    sim = simulation(BarostatConfig(("x", "y"), "xy", 0.1), targets={"x": x, "y": y},
                     hooks=[MomentumWriter()], npt=npt)
    sim.run(1)
    assert_rejected_without_writes(sim, "(?i)coupled")


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
def test_independent_schedules_with_equal_coupled_pressures(npt):
    class PressureRamp:
        def value_at(self, *, step, time):
            return 1.0 + step

    x, y = PressureRamp(), PressureRamp()
    assert x != y
    sim = simulation(BarostatConfig(("x", "y"), "xy", 0.1), targets={"x": x, "y": y}, npt=npt)
    sim.run(3)
    assert sim.step_count == 3
    assert sim.conditions.get_target_stress("x", "GPa") == pytest.approx(3.0)
    assert sim.conditions.target_stress["x"] == sim.conditions.target_stress["y"]
    assert 0 < float(sim.state.volume) < 512


@pytest.mark.parametrize("copy_frame", [False, True], ids=["live", "copied-piston"])
def test_inactive_z_schedule_preserves_existing_slab_piston(copy_frame):
    config = BarostatConfig(("x", "y"), p_tau=0.25)
    targets = {"x": 1.0, "y": -1.0}
    origin = simulation(config, state=gas_state(pbc=[True, True, False]), targets=targets)
    origin.run(3)
    reference = simulation(config, state=origin.state.copy(), targets=targets)
    revised = dict(targets, z=LinearRamp(0.0, 2.0, 0.0, 0.001))
    if copy_frame:
        sim = simulation(config, state=origin.state.copy(), targets=revised)
    else:
        sim = origin
        sim.context.target_stress = TargetStress(revised, unit="GPa")
    piston = sim.state.mttk_barostat
    reference.run(4)
    sim.run(4)
    assert sim.state.mttk_barostat is piston
    cp.testing.assert_array_equal(sim.state.box, reference.state.box)
    cp.testing.assert_array_equal(piston.reference_box, reference.state.mttk_barostat.reference_box)
    energy = reference.ensemble.get_conserved_energy(reference.state, reference.conditions)
    assert sim.ensemble.get_conserved_energy(sim.state, sim.conditions) == pytest.approx(energy, abs=1e-13)


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("source_static", [True, False], ids=["static-to-ramp", "ramp-to-static"])
def test_inactive_ramp_does_not_mask_a_changed_active_piston_binding(source_static, npt):
    config = BarostatConfig(("x", "y"), p_tau=0.25)
    ramp = LinearRamp(1.0, 2.0, 0.0, 0.001)
    static_targets = {"x": 1.0, "y": -1.0, "z": ramp}
    ramped_targets = {**static_targets, "x": ramp}
    before, after = (static_targets, ramped_targets) if source_static else (ramped_targets, static_targets)
    source = simulation(config, state=gas_state(pbc=[True, True, False]), targets=before, npt=npt)
    source.run(1)
    target = simulation(config, state=source.state.copy(), targets=after, npt=npt, initializers=[UnexpectedInitializer()])
    assert_rejected_without_writes(target, "bound external work|target stress|target schedule")


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
def test_energy_query_does_not_begin_a_new_pressure_stage(npt):
    sim = simulation(BarostatConfig.iso(.15), npt=npt)
    sim.run(2)
    piston = sim.state.mttk_barostat
    old = piston.state_dict(sim.state, sim.conditions)
    sim.context.target_stress = TargetStress.constant(dict.fromkeys("xyz", 2.), unit="GPa")
    requested = sim.context.resolve(step=sim.step_count, time=sim.time)
    with pytest.raises(ValueError, match="bound reference target|static target stress"):
        sim.ensemble.get_conserved_energy(sim.state, requested)
    np.testing.assert_equal(piston.state_dict(sim.state, sim.conditions), old)


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("pressure", [8.0, 1.0 + 1e-8])
def test_copied_piston_static_pressure_mismatch_precedes_initializer(npt, pressure):
    class InitializationHook:
        def validate(self, sim):
            sim.state.local.p += 1.0

    config = BarostatConfig.iso(0.15)
    source = simulation(config, npt=npt)
    source.run(2)
    sim = simulation(config, state=source.state.copy(), npt=npt,
                     targets=dict.fromkeys("xyz", pressure), initializers=[UnexpectedInitializer()],
                     hooks=[InitializationHook()])
    assert_rejected_without_writes(sim, "bound reference target|static target stress")


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("copy_frame", [False, True], ids=["live", "copied-piston"])
def test_equivalent_pressure_units_continue_original_work(npt, copy_frame):
    config = BarostatConfig(("x", "y"), p_tau=0.25)
    gpa = {"x": 0.3, "y": -0.3}
    bar = {"x": 3000., "y": -3000.}
    origin = simulation(config, state=gas_state(pbc=[True, True, False]), targets=gpa, npt=npt)
    origin.run(2)
    reference = simulation(config, state=origin.state.copy(), targets=gpa, npt=npt)
    if copy_frame:
        sim = simulation(config, state=origin.state.copy(), targets=bar, unit="bar", npt=npt)
    else:
        sim = origin
        sim.context.target_stress = TargetStress(bar, unit="bar")
    piston = sim.state.mttk_barostat
    assert not bool(cp.array_equal(sim.state.box, piston.reference_box))
    reference.run(2)
    sim.run(2)
    assert sim.state.mttk_barostat is piston
    np.testing.assert_equal(piston.state_dict(sim.state, sim.conditions),
                            reference.state.mttk_barostat.state_dict(reference.state, reference.conditions))
    for field in ("local.r", "local.p", "box"):
        cp.testing.assert_array_equal(attrgetter(field)(sim.state), attrgetter(field)(reference.state))
    assert sim.ensemble.get_conserved_energy(sim.state, sim.conditions) == (
        reference.ensemble.get_conserved_energy(reference.state, reference.conditions)
    )


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
def test_distinct_pressure_in_bar_requires_a_new_stage(npt):
    config = BarostatConfig(("x", "y"), p_tau=0.25)
    sim = simulation(config, state=gas_state(pbc=[True, True, False]),
                     targets={"x": 0.3, "y": -0.3}, npt=npt)
    sim.run(2)
    # Only y changes, by 1e-8 GPa. This is well above conversion roundoff.
    changed = {"x": 3000., "y": -3000.0001}
    copied = simulation(config, state=sim.state.copy(), targets=changed, unit="bar", npt=npt,
                        initializers=[UnexpectedInitializer()])
    assert_rejected_without_writes(copied, "bound reference target|static target stress")
    boundary_box = sim.state.box.copy()
    sim.context.target_stress = TargetStress(changed, unit="bar")
    sim.step()
    piston = sim.state.mttk_barostat
    cp.testing.assert_array_equal(piston.reference_box, boundary_box)
    assert float(piston.reference_target_stress[1, 1]) == sim.conditions.target_stress["y"]


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
def test_pressure_tolerance_tracks_the_bound_target(npt):
    config = BarostatConfig(("x",), p_tau=0.25)
    target = 0.002
    sim = simulation(config, targets={"x": target}, unit="eV/A^3", npt=npt)
    sim.run(2)
    piston = sim.state.mttk_barostat
    reference_box = piston.reference_box.copy()
    earlier = np.nextafter(np.nextafter(target, -np.inf), -np.inf)
    later = np.nextafter(np.nextafter(target, np.inf), np.inf)
    # These endpoints are four representable steps apart but both belong to this stage.
    for value in (earlier, later):
        sim.context.target_stress = TargetStress({"x": value}, unit="eV/A^3")
        sim.step()
        cp.testing.assert_array_equal(piston.reference_box, reference_box)
        assert float(piston.reference_target_stress[0, 0]) == target
    # One more step from 'later' is three from the actual bound target.
    boundary_box = sim.state.box.copy()
    changed = np.nextafter(later, np.inf)
    sim.context.target_stress = TargetStress({"x": changed}, unit="eV/A^3")
    sim.step()
    cp.testing.assert_array_equal(piston.reference_box, boundary_box)
    assert float(piston.reference_target_stress[0, 0]) == changed


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("y", [-.5, LinearRamp(-.5, 1.5, 0., .01)], ids=["constant-y", "ramped-y"])
def test_partial_pressure_update_continues_other_axis(npt, y):
    config = BarostatConfig(("x", "y"), p_tau=.15)
    sim = simulation(config, npt=npt, targets={"x": 1., "y": y})
    reference = simulation(config, npt=npt, targets={"x": 1., "y": y})
    sim.run(2)
    reference.run(2)

    sim.context.update_target_stress({"x": LinearRamp(10000., 30000., 0., .01)}, unit="bar")
    reference.context.target_stress = TargetStress({"x": LinearRamp(1., 3., 0., .01), "y": y},
                                                  unit="GPa")
    sim.run(3)
    reference.run(3)
    for axis in config.components:
        assert sim.conditions.get_target_stress(axis, "GPa") == pytest.approx(
            reference.conditions.get_target_stress(axis, "GPa"))
    for field in ("local.r", "local.p", "box"):
        cp.testing.assert_allclose(attrgetter(field)(sim.state), attrgetter(field)(reference.state),
                                   rtol=1e-13, atol=1e-13)
    cp.testing.assert_allclose(sim.state.mttk_barostat.box_p, reference.state.mttk_barostat.box_p,
                               rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("coupled", [False, True], ids=["missing-active-y", "coupled-partial-update"])
def test_invalid_pressure_update_rejected_before_any_write(npt, coupled):
    class BoundaryHook:
        def before_step(self, sim):
            if sim.step_count == 2:
                pytest.fail("Invalid pressure reached a step hook")

    config = BarostatConfig(("x", "y"), couple="xy" if coupled else "none", p_tau=.15)
    original = LinearRamp(1., 2., 0., .01)
    sim = simulation(config, npt=npt, targets={"x": original, "y": original}, hooks=[BoundaryHook()])
    sim.run(2)
    accepted = sim.conditions
    x_update = {"x": LinearRamp(1., 3., 0., .01)}
    if coupled:
        sim.context.update_target_stress(x_update, unit="GPa")
    else:
        sim.context.target_stress = TargetStress(x_update, unit="GPa")
    assert_rejected_without_writes(sim, "(?i)coupled" if coupled else "(?i)missing.*y")
    assert sim.conditions is accepted


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["generic", "auto", "device"])
@pytest.mark.parametrize("pressure", [-1.0, 0.0, 1.0])
def test_same_driver_slab_pressure_stage(pressure, backend, npt):
    config = BarostatConfig(("x", "y"), "xy", 0.25)
    slab = gas_state(pbc=[True, True, False])
    # Equal x/y pressure has no deviatoric part. A predeclared pressure step
    # drives the same trajectory as an explicit stage boundary.
    dt = .0005
    schedule = PiecewiseConstant(((0., 0.), (dt, pressure)))
    control = simulation(config, state=slab.copy(), targets=dict(x=schedule, y=schedule), dt=dt, npt=npt)
    control.run(2)
    expected_first_box = control.state.box.copy()
    control.run(9)
    for unused in ({}, {"z": 3.0}, {"z": LinearRamp(0., 1., 0., .01)}):
        sim = simulation(config, state=slab.copy(), targets=dict(x=0., y=0., **unused), npt=npt)
        if backend:
            sim.prepare(backend=backend)
        sim.run(1)
        sim.context.target_stress = TargetStress(dict(x=pressure, y=pressure, **unused), unit="GPa")
        sim.step()
        first_box = sim.state.box.copy()
        sim.run(9)
        # Positive pressure must contract on the very first step of the new stage.
        for box in (first_box, sim.state.box):
            assert float(cp.sign(8. - box[0, 0])) == np.sign(pressure)
            assert float(box[1, 1]) == pytest.approx(float(box[0, 0]), abs=1e-13)
            assert float(box[2, 2]) == pytest.approx(8., abs=1e-13)
        assert sim.step_count == 11
        cp.testing.assert_allclose(first_box, expected_first_box, rtol=1e-13, atol=1e-13)
        for field in ("local.r", "local.p", "box"):
            cp.testing.assert_allclose(attrgetter(field)(sim.state), attrgetter(field)(control.state),
                                       rtol=1e-13, atol=1e-13)
        cp.testing.assert_allclose(sim.state.mttk_barostat.box_p, control.state.mttk_barostat.box_p,
                                   rtol=1e-13, atol=1e-13)


def test_spin_npt_slab_uses_live_pressure_stage():
    from pydyn.dynamics import SpinMTTKNPT
    from pydyn.forces.properties import SPIN_TORQUES
    from pydyn.state import SpinExtension

    class FreeSpins(FreeParticles):
        implemented_properties = (*FreeParticles.implemented_properties, SPIN_TORQUES)

        def compute(self, state, context, properties=None):
            super().compute(state, context, properties)
            self.results[SPIN_TORQUES] = cp.zeros_like(state.local.r)

    slab = gas_state(pbc=[True, True, False])
    slab.register_extension(SpinExtension(cp.ones_like(slab.local.r)))
    config = BarostatConfig(("x", "y"), "xy", .25)
    ramp = LinearRamp(0., 1., 0., .01)
    ctx = SimulationContext(300., TargetStress(dict(x=0., y=0., z=ramp), unit="GPa"))
    sim = Simulation(slab, ctx, .0005, [], SpinMTTKNPT(.1, config, ForceEvaluator.from_model(FreeSpins())))
    sim.run(1)
    ctx.target_stress = TargetStress(dict(x=1., y=1., z=ramp), unit="GPa")
    sim.run(10)
    lengths = slab.box.diagonal().get()
    assert 0. < lengths[0] < 8.
    assert lengths[1] == pytest.approx(lengths[0])
    assert lengths[2] == pytest.approx(8.)


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
def test_deviatoric_pressure_stage_preserves_evolved_state(npt):
    from pydyn.dynamics.ensembles.barostat_work import build_static_external_work

    class CheckStageStart:
        def before_step(self, sim):
            if sim.step_count != 2:
                return
            for field in ("local.r", "local.p", "local.m", "box"):
                cp.testing.assert_array_equal(attrgetter(field)(sim.state), attrgetter(field)(saved))
            for name, fields in dynamics.items():
                extension = sim.state.get_extension(name)
                assert extension is extensions[name]
                for field in fields:
                    cp.testing.assert_array_equal(getattr(extension, field),
                                                  getattr(saved.get_extension(name), field))
            work = sim.state.mttk_barostat.static_external_work()
            expected = build_static_external_work(saved.box, sim.conditions.target_stress, config.components)
            for field in ("reference_box", "reference_volume", "target_stress",
                          "hydrostatic_pressure", "deviatoric_sigma"):
                cp.testing.assert_allclose(getattr(work, field), getattr(expected, field),
                                           rtol=1e-13, atol=1e-15)
            checked.append(sim.step_count)

    checked = []
    config = BarostatConfig(("x", "y", "xy"), p_tau=.25)
    dynamics = {"mttk_barostat": ("box_p", "xi", "p_xi", "W", "R")}
    if npt:
        dynamics["nh_thermostat"] = ("eta", "p_eta", "Q")
    sim = simulation(config, targets={"x": 1., "y": -.5, "xy": .2}, hooks=[CheckStageStart()], npt=npt)
    sim.state.local.p[:, 0] = cp.asarray([40., -40., 20., -20.])
    sim.run(2)
    extensions = dict(sim.state.iter_extensions())
    saved = sim.state.copy()
    assert bool(cp.any(saved.mttk_barostat.box_p)) and bool(cp.any(saved.mttk_barostat.xi))
    if npt:
        assert bool(cp.any(saved.nh_thermostat.p_eta))
    sim.context.target_stress = TargetStress({"x": -.5, "y": 1.5, "xy": -.3}, unit="GPa")
    sim.run(3)
    assert checked == [2]
    cp.testing.assert_array_equal(sim.state.mttk_barostat.reference_box, saved.box)


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("backend", [None, "auto", "device", "checked"],
                         ids=["generic", "auto", "device", "checked"])
def test_same_driver_static_to_scheduled_to_static_pressure(npt, backend):
    config = BarostatConfig(("x", "y"), "xy", .25)
    sim = simulation(config, targets=dict(x=.5, y=.5), npt=npt)
    if backend:
        sim.prepare(backend=backend)
    sim.run(2)
    piston = sim.state.mttk_barostat
    ramp = LinearRamp(.5, 1., 0., .01)
    sim.context.target_stress = TargetStress(dict(x=ramp, y=ramp), unit="GPa")
    sim.run(2)
    assert sim.state.mttk_barostat is piston
    assert piston.static_external_work() is None
    assert sim.ensemble.get_conserved_energy(sim.state, sim.conditions) is None
    last_box = sim.state.box.copy()
    sim.context.target_stress = TargetStress.constant(dict(x=1., y=1.), unit="GPa")
    sim.run(2)
    cp.testing.assert_array_equal(piston.reference_box, last_box)
    assert np.isfinite(sim.ensemble.get_conserved_energy(sim.state, sim.conditions))
    if backend == "checked":
        assert sim._execution_plan.backend == "checked"


@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["generic", "auto", "device"])
@pytest.mark.parametrize("direct_step", [False, True], ids=["continuous-run", "step"])
def test_observer_changes_pressure_before_next_momentum_op(backend, direct_step):
    from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field

    sim = simulation(BarostatConfig.iso(0.1))
    kick = PointwiseOp(PointwiseProgram((Store("p", field("p") + 1),)))
    sim.ensemble.op_list.insert(0, (kick, 0.5))
    stage_boxes = []

    def change_external_pressure(sim):
        if sim.step_count == 1:
            stage_boxes.append(sim.state.box.copy())
            sim.context.target_stress = TargetStress.constant(dict.fromkeys("xyz", 2.0), unit="GPa")

    sim.attach(change_external_pressure)
    if backend:
        sim.prepare(backend=backend)
    if direct_step:
        sim.step()
        sim.step()
    else:
        sim.run(2)
    assert sim.step_count == 2
    cp.testing.assert_array_equal(sim.state.mttk_barostat.reference_box, stage_boxes[0])
    assert float(sim.state.mttk_barostat.reference_target_stress[0, 0]) == sim.conditions.target_stress["x"]


@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["generic", "auto", "device"])
def test_nph_missing_piston_checked_before_momentum_hook(backend):
    class MomentumWriter:
        def before_step(self, sim):
            calls.append(sim.step_count)
            sim.state.local.p += 1.0

    calls = []
    sim = simulation(BarostatConfig.iso(0.1), hooks=[MomentumWriter()])
    if backend:
        sim.prepare(backend=backend)
    sim.run(1)
    assert sim.state.has_extension("mttk_barostat")
    sim.state.remove_extension("mttk_barostat")
    # Prepared plans also detect the changed extension layout at public entry.
    assert_rejected_without_writes(sim, "piston|mttk_barostat|structure/layout changed", direct_step=True)
    assert calls == [0]


def test_new_piston_uses_new_static_pressure_on_copied_frame():
    config = BarostatConfig.iso(0.1)
    origin = simulation(config)
    origin.run(1)
    frame = origin.state.copy()
    volume = float(frame.volume)
    assert volume < 512.0
    frame.remove_extension("mttk_barostat")
    expanded = simulation(config, state=frame, targets=dict.fromkeys("xyz", -1.0))
    expanded.run(1)
    assert float(frame.volume) > volume


@pytest.mark.parametrize("target_npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("direct_step", [False, True], ids=["run", "step"])
def test_copied_piston_with_same_dof_but_different_coupling_rejected_before_writes(target_npt, direct_step):
    source = simulation(BarostatConfig(tuple("xyz"), "xy", 0.2))
    source.run(1)
    config = BarostatConfig(tuple("xyz"), "yz", 0.2)
    copied = simulation(config, state=source.state.copy(), npt=target_npt,
                        initializers=[UnexpectedInitializer()])
    assert_rejected_without_writes(copied, "coupling", direct_step=direct_step)


@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["generic", "auto", "device"])
@pytest.mark.parametrize("direct_step", [False, True], ids=["run", "step"])
@pytest.mark.parametrize("target_npt", [False, True], ids=["nph", "npt"])
def test_replaced_piston_with_same_dof_but_different_axes_is_rejected(backend, direct_step, target_npt):
    source = simulation(BarostatConfig(tuple("xyz"), "xy", 0.2))
    source.state.local.p[:] = cp.outer(cp.asarray([1., -1., 1., -1.]), cp.asarray([10., 20., 30.]))
    source.run(1)
    momentum = source.state.mttk_barostat.box_p
    assert momentum[0] == momentum[1] and momentum[1] != momentum[2]
    target = simulation(BarostatConfig(tuple("xyz"), "yz", 0.2), npt=target_npt)
    if backend:
        target.prepare(backend=backend)
    target.run(1)
    target.state.register_extension(source.state.mttk_barostat.copy())
    assert_rejected_without_writes(target, "coupling|binding|changed|invalidated", direct_step=direct_step)


@pytest.mark.parametrize("origin_npt,target_npt", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("couple, dof", [("xyz", 1), ("xy", 2)])
def test_compatible_classical_piston_reused_on_copied_state(origin_npt, target_npt, couple, dof):
    config = BarostatConfig(tuple("xyz"), couple, 0.1)
    origin = simulation(config, npt=origin_npt)
    origin.run(2)
    frame = origin.state.copy()
    if origin_npt and not target_npt:
        frame.remove_extension("nh_thermostat")
    piston = frame.mttk_barostat
    assert piston.pressure_dof == dof
    assert bool(cp.any(piston.box_p)) and bool(cp.any(piston.p_xi))
    original = origin.state.mttk_barostat.state_dict(origin.state, origin.conditions)
    target = simulation(config, state=frame, npt=target_npt)
    target.initialize()
    assert frame.mttk_barostat is piston
    np.testing.assert_equal(piston.state_dict(frame, target.conditions), original)
    target.run(1)
    assert frame.has_extension("nh_thermostat") == target_npt


@pytest.mark.parametrize("source_length", [2, 3, 4])
def test_copied_npt_piston_chain_length_on_nph_entry(source_length):
    config = BarostatConfig.iso(0.1)
    source = simulation(config, npt=True)
    # Set the source piston chain through both NPT half-step operators.
    source.ensemble.op_list = [
        (MTTKNPTBarostatOp(config, pchain=source_length), weight)
        if isinstance(op, MTTKNPTBarostatOp) else (op, weight)
        for op, weight in source.ensemble.op_list
    ]
    source.run(3)
    frame = source.state.copy()
    piston = frame.mttk_barostat
    assert piston.p_xi.shape == (source_length + 1,)
    assert bool(cp.all(piston.p_xi[:-1] != 0))

    if source_length != 3:
        target = simulation(config, state=frame, initializers=[UnexpectedInitializer()])
        both_lengths = rf"(?i)(?=.*chain)(?=.*\b{source_length}\b)(?=.*\b3\b)"
        assert_rejected_without_writes(target, both_lengths)
        return

    saved = source.state.mttk_barostat.state_dict(source.state, source.conditions)
    target = simulation(config, state=frame)
    target.initialize()
    assert frame.mttk_barostat is piston
    np.testing.assert_equal(piston.state_dict(frame, target.conditions), saved)
    previous_momenta = piston.p_xi.copy()
    target.step()
    assert target.step_count == 1
    assert bool(cp.all(piston.p_xi[:-1] != previous_momenta[:-1]))
    assert piston.p_xi[-1] == 0


@pytest.mark.parametrize("field", ["R", "xi", "p_xi"])
@pytest.mark.parametrize("malformation", ["shape", "dummy"])
def test_copied_npt_piston_chain_layout_rejected_before_writes(field, malformation):
    config = BarostatConfig.iso(0.1)
    source = simulation(config, npt=True)
    source.run(1)
    frame = source.state.copy()
    piston = frame.mttk_barostat
    array = getattr(piston, field)
    if malformation == "shape":
        setattr(piston, field, array.reshape(2, 2))
    else:
        array[-1] += 1.0
    target = simulation(config, state=frame, initializers=[UnexpectedInitializer()])
    assert_rejected_without_writes(target, "(?i)chain|dummy")


@pytest.mark.parametrize("target_npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("isotropic", [False, True])
def test_untagged_npt_piston_requires_unambiguous_coupling(isotropic, target_npt):
    config = BarostatConfig.iso(0.1) if isotropic else BarostatConfig.aniso(0.1)
    origin = simulation(config, npt=True)
    origin.run(1)
    frame = origin.state.copy()
    frame.remove_extension("nh_thermostat")
    # The older NPT component format recorded the axes, taus and pressure DOF.
    frame.mttk_barostat.couple = None
    target = simulation(config, state=frame, npt=target_npt)
    if isotropic:
        target.run(1)
        assert target.step_count == 1
    else:
        # Equal taus and three DOF also describe old pair-coupled NPT pistons.
        assert_rejected_without_writes(target, "coupling")


def test_old_partial_piston_with_three_mode_chain_rejected_before_writes():
    config = BarostatConfig(tuple("xyz"), "xy", 0.1)
    origin = simulation(config, npt=True)
    origin.run(1)
    frame = origin.state.copy()
    # Older NPT writers used the three active normals for the chain target.
    frame.mttk_barostat.pressure_dof = 3
    target = simulation(config, state=frame, npt=True, initializers=[UnexpectedInitializer()])
    assert_rejected_without_writes(target, "3 degrees of freedom.*requires 2")


@pytest.mark.parametrize("components", [("x",), ("x", "y")])
@pytest.mark.parametrize("backend", [None, "auto", "device"])
def test_partial_mtk_keeps_transverse_momentum_and_enthalpy(components, backend):
    config = BarostatConfig(components, p_tau=0.5)
    sim = simulation(config, targets=dict.fromkeys(components, 0.0))
    sim.initialize()
    state = sim.state
    state.local.p[:, 2] = cp.asarray([100., -100., 100., -100.])
    transverse_p = state.local.p[:, 2].copy()
    piston = state.mttk_barostat
    piston.box_p[:] = 0.5 * piston.W
    enthalpy = sim.ensemble.get_conserved_energy
    initial = enthalpy(state, sim.conditions)
    if backend:
        sim.prepare(backend=backend)
    sim.run(10)
    cp.testing.assert_array_equal(state.local.p[:, 2], transverse_p)
    assert enthalpy(state, sim.conditions) == pytest.approx(initial, abs=1e-10, rel=0)


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["generic", "auto", "device"])
@pytest.mark.parametrize("components,transverse", [
    (("x", "y"), 2), (("z",), 0), (("y", "z", "yz"), 0),
], ids=["xy-slab", "z-only", "yz-slab-with-shear"])
def test_transverse_momentum_follows_only_the_particle_thermostat(npt, backend, components, transverse):
    config = BarostatConfig(components, p_tau=0.15)
    # yz shear mixes y and z momenta; x is still transverse to that entire flow.
    slab = gas_state(pbc=[axis != transverse for axis in range(3)])
    initial_p = cp.asarray([60., -60., 40., -40.])
    slab.local.p[:, transverse] = initial_p
    initial_r = slab.local.r[:, transverse].copy()
    sim = simulation(config, state=slab, npt=npt)
    if backend:
        sim.prepare(backend=backend)
    sim.run(4)

    assert float(slab.volume) < 8.**3
    assert float(slab.box[transverse, transverse]) == pytest.approx(8., abs=1e-13, rel=0)
    assert bool(cp.all((slab.local.r[:, transverse] - initial_r) * initial_p > 0))
    if npt:
        # For free transverse motion, d(log |p|) = -d(eta[0]) from the particle NHC.
        scale = cp.exp(-slab.nh_thermostat.eta[0])
        assert abs(float(scale) - 1.) > 1e-8
        cp.testing.assert_allclose(slab.local.p[:, transverse], scale * initial_p, rtol=1e-13, atol=0)
    else:
        cp.testing.assert_allclose(slab.local.p[:, transverse], initial_p, rtol=1e-14, atol=0)


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
def test_thermal_slab_extended_energy_converges_as_timestep_halves(npt):
    config = BarostatConfig(("x", "y"), "xy", p_tau=0.15)
    targets = {"x": 1.0, "y": 1.0, "z": LinearRamp(0.0, 1.0, 0.0, 0.01)}
    slab = gas_state(pbc=[True, True, False])
    slab.local.p[:, 2] = cp.asarray([60., -60., 40., -40.])
    errors = []
    for steps in (12, 24, 48):
        sim = simulation(config, state=slab.copy(), npt=npt, targets=targets, dt=0.005 / steps)
        sim.initialize()
        energy = sim.ensemble.get_conserved_energy
        initial = energy(sim.state, sim.conditions)
        max_error = 0.0
        for _ in range(steps):
            sim.step()
            max_error = max(max_error, abs(energy(sim.state, sim.conditions) - initial))
        errors.append(max_error)
    for coarse, fine in zip(errors, errors[1:]):
        assert 0 < fine < 0.35 * coarse, errors


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
@pytest.mark.parametrize("components,couple,dof", [
    (("x", "y"), "xy", 1), (("x", "y", "z"), "xy", 2), (("x", "y", "z"), "xz", 2),
    (("x", "y", "yz"), "none", 3), (("x", "y", "z", "yz"), "yz", 3),
    (("x", "y", "z"), "xyz", 1),
])
def test_piston_chain_counts_and_drives_independent_axes(components, couple, dof, npt):
    config = BarostatConfig(components, couple, 0.2)
    sim = simulation(config, targets=dict.fromkeys(components, 0.0), npt=npt)
    state = sim.state
    # Unequal kinetic stresses exercise coupling even with identical pressure targets.
    state.local.p[:] = cp.outer(cp.asarray([1., -1., 1., -1.]), cp.asarray([10., 20., 30.]))
    sim.run(2)
    piston = state.mttk_barostat
    assert piston.pressure_dof == dof
    if couple != "none":
        for axis in couple:
            assert piston.box_p[components.index(axis)] == piston.box_p[components.index(couple[0])]
    else:
        assert piston.box_p[components.index("x")] != piston.box_p[components.index("y")]


@pytest.mark.parametrize("npt", [False, True], ids=["nph", "npt"])
def test_xy_plus_z_piston_chain_uses_two_mode_kinetic_target(npt):
    config = BarostatConfig(tuple("xyz"), "xy", 0.1)
    sim = simulation(config, targets=dict.fromkeys("xyz", 0.0), dt=1e-7, npt=npt)
    sim.step()
    # At rest the initial force on the first chain momentum is -g k_B T.
    rate = float(sim.state.mttk_barostat.p_xi[0]) / sim.dt
    assert rate == pytest.approx(-2 * Constants.kB * 300., rel=1e-10)


@pytest.mark.parametrize("config", [
    BarostatConfig.iso(0.15), BarostatConfig.aniso(0.15), BarostatConfig.tri(0.15),
    BarostatConfig(("x",), p_tau=0.15), BarostatConfig(("xy",), p_tau=0.15),
    BarostatConfig(("x", "y", "xy"), "xy", 0.15),
], ids=["iso", "aniso", "tri", "one-axis", "pure-shear", "coupled-slab"])
def test_static_stress_response_and_enthalpy_timestep_convergence(config):
    targets = {c: 1.0 if len(c) == 1 else 0.25 for c in config.components}
    if config.couple == "none" and "z" in targets:
        targets.update(y=0.5, z=1.25)
    errors = []
    for steps in (8, 16):
        sim = simulation(config, targets=targets, dt=0.004 / steps)
        sim.initialize()
        state = sim.state
        enthalpy = sim.ensemble.get_conserved_energy
        initial = enthalpy(state, sim.conditions)
        assert sim.ensemble.get_pressure(state, sim.conditions) == 0.0
        deviations = []
        for _ in range(steps):
            sim.step()
            deviations.append(abs(enthalpy(state, sim.conditions) - initial))
        errors.append(max(deviations))
        box = state.box.get()
        for component in config.components:
            i = "xyz".index(component[0])
            j = "xyz".index(component[-1])
            assert box[i, j] < (8.0 if i == j else 0.0)
        if not config.active_normal_components:
            assert float(state.volume) == pytest.approx(512.0, abs=1e-10, rel=0)
    # Same physical time and initial state: second-order splitting gives ~4x
    # smaller maximum enthalpy error on halving dt.
    assert 0 < errors[1] < 0.35 * errors[0]


@pytest.mark.parametrize("schedule_temperature", [True, False])
def test_scheduled_targets_do_not_report_conserved_enthalpy(schedule_temperature):
    ramp = LinearRamp(300.0, 0.0, 0.0, 0.0005) if schedule_temperature else 300.0
    pressure = 0.0 if schedule_temperature else LinearRamp(0.0, 1.0, 0.0, 0.0005)
    sim = simulation(BarostatConfig(("x",), p_tau=0.1), temperature=ramp, targets={"x": pressure})
    sim.run(2)
    assert bool(cp.isfinite(sim.state.local.r).all())
    assert bool(cp.all(sim.state.mttk_barostat.W > 0.0))
    if schedule_temperature:
        assert sim.conditions.target_temp == 0.0
    assert sim.ensemble.get_conserved_energy(sim.state, sim.conditions) is None


@pytest.mark.parametrize("vary_temperature", [True, False])
def test_overridden_constant_schedule_uses_live_targets(vary_temperature):
    class ChangesWithStep(Constant):
        def value_at(self, *, step, time):
            return self.value + step

    temperature = ChangesWithStep(300.0) if vary_temperature else Constant(300.0)
    pressure = Constant(0.0) if vary_temperature else ChangesWithStep(0.0)
    sim = simulation(BarostatConfig(("x",), p_tau=0.1), temperature=temperature,
                     targets={"x": pressure})
    sim.initialize()
    assert sim.ensemble.get_conserved_energy(sim.state, sim.conditions) is None
    sim.run(2)
    assert sim.conditions.target_temp == (301.0 if vary_temperature else 300.0)
    assert sim.conditions.get_target_stress("x", unit="GPa") == pytest.approx(
        0.0 if vary_temperature else 1.0
    )
    assert sim.ensemble.get_conserved_energy(sim.state, sim.conditions) is None
