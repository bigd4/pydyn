"""Physical and centroid diagnostics through the shared Thermal API."""

from operator import attrgetter
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pydyn.constants import Constants
from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext, pressure_from_eVA3
from pydyn.dynamics import (
    BeadForceEvaluator,
    PIMDBase,
    PIMDNVT,
    RingPolymerInitializer,
    Simulation,
)
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.dynamics.ensembles.npt import MTTKNPT
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.observers import TableLogger
from pydyn.schedules import LinearRamp
from pydyn.state import RingPolymerExtension, State
from pydyn.thermal import Thermal
from tests.test_pimd_ops import HarmonicProvider, SPRING_K
from ase import Atoms

pytestmark = pytest.mark.usefixtures("numpy_state")
DT_PS = 5e-4


def _atoms():
    return Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.9]],
                 cell=np.eye(3) * 10.0, pbc=True)


def _pimd_driver(properties, target_temp=300.0, observers=None, *, beads=4):
    state = State().from_atoms(_atoms())
    state.register_extension(RingPolymerExtension(P=beads, T_ref=300.0, nm_factor=np.ones(beads)))
    evaluator = BeadForceEvaluator(HarmonicProvider(), properties)
    return Simulation(
        state,
        SimulationContext(target_temp),
        DT_PS,
        [RingPolymerInitializer(rng=np.random.default_rng(7))],
        PIMDNVT(evaluator, tau=0.1, seed=7),
        observers=observers,
    )


def _momentum_kinetic_energy(state):
    return np.sum(state.local.p * state.local.p / state.local.m[:, None]) * (0.5 * Constants.mv2_to_e)


def _harmonic_kinetic_energy(sim, target_temp):
    beads = sim.state.ring_polymer.bead_r
    deviation = beads - beads.mean(axis=0)
    thermal_term = 1.5 * sim.state.n_global * Constants.kB * target_temp
    return thermal_term + 0.5 * SPRING_K * np.sum(deviation**2) / len(beads)


def test_four_bead_harmonic_witness():
    sim = _pimd_driver((FORCES, POTENTIAL_ENERGY, VIRIAL))
    ensemble = sim.ensemble
    sim.step()
    thermal = Thermal(sim)
    estimators = ensemble.get_estimators(sim.state, sim.conditions)

    assert thermal.kinetic_energy == pytest.approx(estimators["K_cv"], rel=1e-14)
    assert thermal.kinetic_energy == pytest.approx(0.1582850647, abs=1e-10)
    centroid_energy = _momentum_kinetic_energy(sim.state)
    assert thermal.centroid_kinetic_energy == pytest.approx(centroid_energy, rel=1e-14)
    assert thermal.centroid_kinetic_energy == pytest.approx(0.0726636295, abs=1e-10)
    assert thermal.centroid_temperature == pytest.approx(
        2 * centroid_energy / (3 * sim.state.n_global * Constants.kB)
    )
    assert thermal.temperature == thermal.centroid_temperature
    assert thermal.target_temperature == 300.0


def test_single_bead_com_pressure_keeps_classical_momentum_virial():
    temperature = 450.0
    sim = _pimd_driver((FORCES, POTENTIAL_ENERGY, VIRIAL), temperature, beads=1)
    sim.context.constraints = [RemoveCOMMomentum()]
    sim.initialize()

    state = sim.state
    np.testing.assert_allclose(state.local.p.sum(axis=0), 0.0, atol=2e-14)
    virial = state.local.r.T @ (-SPRING_K * state.local.r)
    scale = pressure_from_eVA3(1.0, "GPa") / state.volume
    stress = (virial + state.kinetic_virial) * scale
    estimators = sim.ensemble.get_estimators(state, sim.conditions)
    np.testing.assert_allclose(estimators["stress_cv"], stress, atol=1e-14)
    assert estimators["p_cv"] == pytest.approx(np.trace(stress) / 3, abs=1e-14)
    assert estimators["p_prim"] == pytest.approx(
        ((state.n_global - 1) * Constants.kB * temperature + np.trace(virial) / 3) * scale,
        abs=1e-14,
    )


def test_four_bead_com_pressure_removes_one_global_translation():
    temperature = 450.0
    properties = (FORCES, POTENTIAL_ENERGY, VIRIAL)
    control = _pimd_driver(properties, temperature)
    projected = _pimd_driver(properties, temperature)
    projected.context.constraints = [RemoveCOMMomentum()]
    control.initialize()
    projected.initialize()

    reference = control.ensemble.get_estimators(control.state, control.conditions)
    result = projected.ensemble.get_estimators(projected.state, projected.conditions)
    scale = pressure_from_eVA3(1.0, "GPa") / control.state.volume
    assert reference["V_spring"] > 0
    assert result["p_prim"] == pytest.approx(
        reference["p_prim"] - Constants.kB * temperature * scale, abs=1e-14,
    )
    total_p = control.state.local.p.sum(axis=0)
    com_virial = (total_p @ total_p) * Constants.mv2_to_e / control.state.local.m.sum()
    assert result["p_cv"] == pytest.approx(reference["p_cv"] - com_virial * scale / 3, abs=1e-14)


@pytest.mark.parametrize("properties", [(FORCES,), (FORCES, POTENTIAL_ENERGY)])
def test_kinetic_energy_without_a_virial_or_periodic_cell(properties):
    sim = _pimd_driver(properties)
    sim.state.box[:] = 0.0
    sim.state.pbc[:] = False
    sim.step()
    thermal = Thermal(sim)

    assert thermal.kinetic_energy == pytest.approx(_harmonic_kinetic_energy(sim, 300.0))
    with pytest.raises(ValueError, match="need the virial"):
        thermal.get_pressure()
    with pytest.raises(ValueError, match="need the virial"):
        thermal.get_stress()


def test_zero_volume_has_no_pressure_or_stress_even_with_virial():
    sim = _pimd_driver((FORCES, POTENTIAL_ENERGY, VIRIAL))
    sim.state.box[:] = 0.0
    sim.state.pbc[:] = False
    sim.step()
    thermal = Thermal(sim)

    assert thermal.kinetic_energy == pytest.approx(_harmonic_kinetic_energy(sim, 300.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        for read in (
            thermal.get_pressure,
            lambda: thermal.get_pressure("GPa"),
            lambda: thermal.get_stress("bar"),
        ):
            try:
                value = read()
            except ValueError as error:
                assert any(word in str(error).lower() for word in ("volume", "cell", "box"))
            else:
                assert value is None


def test_classical_momentum_and_constraint_temperature_are_preserved():
    state = State().from_atoms(_atoms())
    state.local.p = np.array([[3.0, 4.0, 5.0], [-3.0, -4.0, -5.0]])
    context = SimulationContext(constraints=[RemoveCOMMomentum()])
    thermal = Thermal(SimpleNamespace(state=state, context=context))

    expected_energy = _momentum_kinetic_energy(state)
    assert thermal.kinetic_energy == thermal.centroid_kinetic_energy
    assert thermal.kinetic_energy == pytest.approx(expected_energy, rel=1e-14)
    assert thermal.temperature == thermal.centroid_temperature
    assert thermal.temperature == pytest.approx(2 * expected_energy / (3 * Constants.kB))
    assert thermal.target_temperature is None
    assert thermal.get_pressure() is None
    assert thermal.get_pressure("bar") is None
    assert thermal.get_stress() is None


class _ClassicalBarPressure(MTTKNPT):
    def get_pressure(self, state, context):
        return 10_000 * super().get_pressure(state, context)


@pytest.mark.parametrize("kind", ["classical", "classical_bar", "pimd"])
def test_pressure_and_stress_units(kind):
    if kind == "pimd":
        sim = _pimd_driver((FORCES, POTENTIAL_ENERGY, VIRIAL))
        sim.step()
    else:
        state = State().from_atoms(_atoms())
        state.local.p = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        virial = np.array([[1.0, -0.25, 0.0], [-0.25, -2.0, 0.0], [0.0, 0.0, 4.0]])
        evaluator = SimpleNamespace(
            compute=lambda state, context, properties: {VIRIAL: virial}
        )
        ensemble_type = MTTKNPT if kind == "classical" else _ClassicalBarPressure
        ensemble = ensemble_type(0.1, BarostatConfig.iso(1.0), evaluator)
        sim = Simulation(state, SimulationContext(300.0), DT_PS, [], ensemble)

    thermal = Thermal(sim)
    conditions = sim.context.resolve(step=sim.step_count, time=sim.time)
    pressure = sim.ensemble.get_pressure(sim.state, conditions)
    stress_gpa = sim.ensemble.get_stress(sim.state, conditions, unit="GPa")
    assert thermal.get_pressure() == pressure
    np.testing.assert_allclose(thermal.get_stress(), stress_gpa, rtol=1e-14)

    pressure_gpa = pressure / 10_000 if kind == "classical_bar" else pressure
    scales = {"GPa": 1.0, "bar": 10_000, "eV/A^3": 10_000 * Constants.pV_to_e}
    for unit, scale in scales.items():
        assert thermal.get_pressure(unit) == pytest.approx(pressure_gpa * scale, rel=1e-14)
        np.testing.assert_allclose(thermal.get_stress(unit), stress_gpa * scale, rtol=1e-14)


def test_force_virial_nvt_matches_full_estimates_and_logs(tmp_path):
    filename = tmp_path / "pressure.tsv"
    logger = TableLogger(
        filename,
        {
            "K_cv (eV)": lambda sim: Thermal(sim).kinetic_energy,
            "p_cv (GPa)": lambda sim: Thermal(sim).get_pressure(),
            "stress_xy (bar)": lambda sim: Thermal(sim).get_stress("bar")[0, 1],
        },
        include_time=False,
    )
    reference = _pimd_driver((FORCES, POTENTIAL_ENERGY, VIRIAL))
    measured = _pimd_driver((FORCES, VIRIAL), observers=[logger])
    reference_thermal = Thermal(reference)
    thermal = Thermal(measured)
    expected_rows = []
    try:
        for step in range(1, 4):
            reference.step()
            evaluations = reference.ensemble.force_evaluator.evaluations
            measured.step()
            full = reference.ensemble.get_estimators(reference.state, reference.conditions)
            assert thermal.kinetic_energy == full["K_cv"]
            assert thermal.centroid_kinetic_energy == reference_thermal.centroid_kinetic_energy
            assert thermal.get_pressure() == full["p_cv"]
            np.testing.assert_array_equal(thermal.get_stress(), full["stress_cv"])
            for unit in ("GPa", "bar", "eV/A^3", "gpa", "eV/Ang^3"):
                assert thermal.get_pressure(unit) == reference_thermal.get_pressure(unit)
                np.testing.assert_array_equal(
                    thermal.get_stress(unit), reference_thermal.get_stress(unit)
                )
            assert measured.ensemble.force_evaluator.evaluations == evaluations
            assert reference.ensemble.force_evaluator.evaluations == evaluations
            expected_rows.append((
                step, full["K_cv"], full["p_cv"], reference_thermal.get_stress("bar")[0, 1]
            ))
    finally:
        measured.finalize()

    assert filename.read_text().splitlines()[0] == "Step\tK_cv (eV)\tp_cv (GPa)\tstress_xy (bar)"
    np.testing.assert_allclose(np.loadtxt(filename, skiprows=1), expected_rows, rtol=5e-7)
    with pytest.raises(ValueError, match="the full PIMD estimators need the potential energy"):
        measured.ensemble.get_estimators(measured.state, measured.conditions)
    with pytest.raises(ValueError, match="Unsupported pressure unit"):
        thermal.get_stress("Pa")


@pytest.mark.parametrize("at_class", [True, False], ids=["class", "instance"])
def test_pressure_and_stress_preserve_estimator_override(monkeypatch, at_class):
    sim = _pimd_driver((FORCES, VIRIAL))
    stress_gpa = np.diag([1.0, 2.0, 3.0])
    owner = PIMDBase if at_class else sim.ensemble
    monkeypatch.setattr(owner, "get_estimators", lambda *args: {
        "p_cv": 5.0,
        "stress_cv": stress_gpa,
    })

    thermal = Thermal(sim)
    assert thermal.get_pressure() == 5.0
    np.testing.assert_array_equal(thermal.get_stress(), stress_gpa)


def test_scheduled_temperature_uses_the_completed_step_clock():
    ramp = LinearRamp(300.0, 500.0, 0.0, DT_PS)
    sim = _pimd_driver((FORCES, POTENTIAL_ENERGY), target_temp=ramp)
    sim.step()
    start_conditions = sim.conditions

    assert start_conditions.target_temp == 300.0
    thermal = Thermal(sim)
    assert thermal.target_temperature == 500.0
    assert thermal.kinetic_energy == pytest.approx(_harmonic_kinetic_energy(sim, 500.0))
    assert thermal.centroid_temperature == start_conditions.get_temperature(sim.state)
    assert sim.conditions is start_conditions


def test_table_logger_reads_both_energies_without_changing_seeded_trajectory(tmp_path):
    filename = tmp_path / "thermal.tsv"
    logger = TableLogger(
        filename,
        {
            "K_cv (eV)": lambda sim: Thermal(sim).kinetic_energy,
            "K_centroid (eV)": lambda sim: Thermal(sim).centroid_kinetic_energy,
        },
        include_time=False,
    )
    properties = (FORCES, POTENTIAL_ENERGY, VIRIAL)
    reference = _pimd_driver(properties)
    observed = _pimd_driver(properties, observers=[logger])
    reference_ensemble = reference.ensemble
    observed_ensemble = observed.ensemble
    expected = []
    try:
        for step in range(1, 6):
            reference.step()
            observed.step()
            for field in ("local.r", "local.p", "box"):
                np.testing.assert_array_equal(
                    attrgetter(field)(observed.state), attrgetter(field)(reference.state)
                )
            for field in ("bead_r", "bead_p"):
                np.testing.assert_array_equal(
                    getattr(observed.state.ring_polymer, field),
                    getattr(reference.state.ring_polymer, field),
                )
            assert observed.step_count == reference.step_count == step
            assert observed.time == reference.time
            assert observed_ensemble.thermostat.draws == reference_ensemble.thermostat.draws
            assert observed_ensemble.thermostat.draws == 2 * step
            assert (
                observed_ensemble.force_evaluator.evaluations
                == reference_ensemble.force_evaluator.evaluations
            )
            expected.append((
                step,
                _harmonic_kinetic_energy(reference, 300.0),
                _momentum_kinetic_energy(reference.state),
            ))
    finally:
        observed.finalize()

    assert filename.read_text().splitlines()[0] == "Step\tK_cv (eV)\tK_centroid (eV)"
    np.testing.assert_allclose(np.loadtxt(filename, skiprows=1), expected, rtol=5e-7)


def test_thermal_import_does_not_load_dynamics_or_torch():
    code = """
import sys
from pydyn.thermal import Thermal
assert 'pydyn.dynamics' not in sys.modules
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)
