"""Ensemble integration tests.
系综积分测试。

Tests verify ensemble structure, operator composition, and integration steps
for various thermodynamic ensembles.
"""

import importlib
import math

import pytest
import cupy as cp

from pydyn.dynamics.ensembles.verlet import VelocityVerlet
from pydyn.dynamics.ensembles.optimized_verlet import OptimizedVelocityVerlet
from pydyn.dynamics.ensembles.base import PositionOp, MomentumOp, Ensemble, Operator
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.dynamics.ensembles.nhc import (
    FOURTH_ORDER_COEFFS,
    MTTKNPTBarostatOp,
    NoseHooverChainThermostatOp,
    TSPINNoseHooverChainThermostatOp,
)
from pydyn.dynamics.ensembles.nvt import NVTNoseHoover
from pydyn.dynamics.ensembles.npt import (
    BoxMomentumOp,
    BoxOp,
    MTTKNPT,
)
from pydyn.dynamics.ensembles.spin import SIBSpinOp, SpinLLG
from pydyn.dynamics.ensembles.spin_npt import SpinMTTKNPT
from pydyn.state import (
    CanonicalSpinExtension,
    SpinExtension,
    State,
    TSPINNHThermostatExtension,
)
from pydyn.dynamics.ensembles.tspin import (
    TSPINDriftOp,
    TSPINKickOp,
    TSPINNVE,
    TSPINNVT,
)
from pydyn.constants import Constants
from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext, TargetStress
from pydyn.context import pressure_from_eVA3
from pydyn.schedules import LinearRamp
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.hotpp_force import MiaoForceModel
from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
from pydyn.forces.properties import (
    FORCES,
    MAGNETIC_ENERGY,
    MAGNETIC_FORCES,
    POTENTIAL_ENERGY,
    SPIN_TORQUES,
    VIRIAL,
)
from pydyn.dynamics.initializer import TSPINMaxwellBoltzmannDistribution
from pydyn.dynamics.driver import Simulation


class MockForceModel(ForceModel):
    """Mock force model for testing.
    用于测试的模拟力模型。
    """
    implemented_properties = [FORCES, VIRIAL, POTENTIAL_ENERGY]

    def compute(self, state, context, properties=None):
        """Return small dummy forces.
        返回小的虚拟力。
        """
        array_module = cp
        # Small constant force for testing
        # 小的恒定力用于测试
        self.results[FORCES] = array_module.ones_like(state.local.r) * 0.001
        self.results[POTENTIAL_ENERGY] = array_module.asarray(0.0)
        self.results[VIRIAL] = array_module.zeros((3, 3), dtype=float)
        self.state = state.copy()


class GeometryOnlyHarmonicModel(ForceModel):
    cache_state_fields = frozenset(("r", "box", "atomic_number", "pbc"))
    cache_context_fields = frozenset()
    """Cache-aware geometry-only force used to compare Verlet routes."""

    implemented_properties = [FORCES]
    geometry_only = True

    def __init__(self):
        super().__init__()
        self.evaluations = 0
        self.fresh_evaluations = 0
        self.batch_starts = 0
        self.batch_ends = 0

    def compute(self, state, context, properties=None):
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return
        self.evaluations += 1
        self.results[FORCES] = -0.01 * state.local.r.copy()

    def compute_fresh(self, state, context, properties=None):
        self.fresh_evaluations += 1
        self.evaluations += 1
        self.state = None
        self.results = {FORCES: -0.01 * state.local.r.copy()}

    def begin_batch(self):
        self.batch_starts += 1

    def end_batch(self):
        self.batch_ends += 1


class FixedVirialModel(ForceModel):
    implemented_properties = [VIRIAL]

    def __init__(self, virial):
        super().__init__()
        self.virial = cp.asarray(virial, dtype=float)

    def compute(self, state, context, properties=None):
        self.results[VIRIAL] = self.virial.copy()
        self.state = state.copy()


class CoupledSpinLatticeModel(ForceModel):
    """Deterministic force/torque provider for coupled integrator tests."""

    implemented_properties = [FORCES, POTENTIAL_ENERGY, SPIN_TORQUES]

    def compute(self, state, context, properties=None):
        self.results[FORCES] = cp.ones_like(state.local.r) * 0.001
        self.results[POTENTIAL_ENERGY] = cp.asarray(0.0)
        self.results[SPIN_TORQUES] = cp.tile(
            cp.asarray([0.0, 1.0, 0.0]),
            (state.local.n_owned, 1),
        )
        self.state = state.copy()


class PropertyForceModel(ForceModel):
    """Force model returning a fixed magnetic-force property."""

    implemented_properties = [MAGNETIC_FORCES]

    def __init__(self, magnetic_forces):
        super().__init__()
        self.magnetic_forces = cp.asarray(magnetic_forces)

    def compute(self, state, context, properties=None):
        self.results[MAGNETIC_FORCES] = self.magnetic_forces.copy()
        self.state = state.copy()


class CountingMiaoForceModel(MiaoForceModel):
    """Miao cache integration with only the external inference replaced."""

    def __init__(self):
        ForceModel.__init__(self)
        self.spin = True
        self.cutoff = 3.0
        self.model = object()
        self.neighbor_list = None
        self.implemented_properties = [MAGNETIC_FORCES, MAGNETIC_ENERGY]
        self.inference_count = 0

    def build_input(self, state, context, properties):
        return state.get_extension("spin", required=True).spins.copy()

    def run_model(self, inputs, model_properties):
        self.inference_count += 1
        outputs = {"energy_p": cp.asarray([0.5 * cp.sum(inputs**2)])}
        if "magnetic_forces" in model_properties:
            outputs["magnetic_forces_p"] = -inputs
        return outputs

    @staticmethod
    def torch_to_result_array(value):
        return cp.asarray(value)


def force_evaluator(model):
    return ForceEvaluator.from_model(model)


def test_optimized_verlet_matches_standard_geometry_only_route(
    mock_state_with_momentum,
    mock_context,
):
    reference_state = mock_state_with_momentum.copy()
    optimized_state = mock_state_with_momentum.copy()
    reference_model = GeometryOnlyHarmonicModel()
    optimized_model = GeometryOnlyHarmonicModel()
    reference = VelocityVerlet(force_evaluator(reference_model))
    optimized = OptimizedVelocityVerlet(force_evaluator(optimized_model))
    assert optimized.reads == reference.reads
    assert optimized.modifies == reference.modifies

    for _ in range(8):
        reference.step(reference_state, mock_context, dt=0.001)
        optimized.step(optimized_state, mock_context, dt=0.001)

    assert cp.allclose(optimized_state.local.r, reference_state.local.r, rtol=0.0, atol=1e-14)
    assert cp.allclose(optimized_state.local.p, reference_state.local.p, rtol=0.0, atol=1e-14)
    assert optimized_model.evaluations == reference_model.evaluations == 9
    assert optimized_model.fresh_evaluations == 8


def test_optimized_verlet_rejects_non_geometry_force_model():
    with pytest.raises(ValueError, match="geometry_only"):
        OptimizedVelocityVerlet(force_evaluator(MockForceModel()))


def test_optimized_verlet_can_invalidate_after_external_geometry_edit(mock_state_with_momentum, mock_context):
    state = mock_state_with_momentum.copy()
    model = GeometryOnlyHarmonicModel()
    optimized = OptimizedVelocityVerlet(force_evaluator(model))
    optimized.step(state, mock_context, 0.001)
    state.local.r += 0.2
    reference_state = state.copy()
    reference = VelocityVerlet(force_evaluator(GeometryOnlyHarmonicModel()))
    optimized.invalidate_forces()
    optimized.step(state, mock_context, 0.001)
    reference.step(reference_state, mock_context, 0.001)
    assert cp.allclose(state.local.r, reference_state.local.r, rtol=0, atol=1e-14)
    assert cp.allclose(state.local.p, reference_state.local.p, rtol=0, atol=1e-14)


def test_optimized_verlet_does_not_reuse_force_for_another_state(mock_state_with_momentum, mock_context):
    optimized = OptimizedVelocityVerlet(force_evaluator(GeometryOnlyHarmonicModel()))
    optimized.step(mock_state_with_momentum, mock_context, 0.001)
    another = mock_state_with_momentum.copy()
    another.local.r += 0.3
    reference_state = another.copy()
    reference = VelocityVerlet(force_evaluator(GeometryOnlyHarmonicModel()))
    optimized.step(another, mock_context, 0.001)
    reference.step(reference_state, mock_context, 0.001)
    assert cp.allclose(another.local.r, reference_state.local.r, rtol=0, atol=1e-14)
    assert cp.allclose(another.local.p, reference_state.local.p, rtol=0, atol=1e-14)


def test_fused_kick_drift_matches_separate_fp64_kernels():
    from pydyn.dynamics.ensembles._cupy_kernels import (
        kick_drift_fp64, momentum_update_fp64, position_update_fp64,
    )
    rng = cp.random.RandomState(20260908)
    p = rng.normal(size=(257, 3)).astype(cp.float64)
    r = rng.normal(size=(257, 3)).astype(cp.float64)
    force = rng.normal(size=(257, 3)).astype(cp.float64)
    masses = rng.uniform(1, 100, size=(257, 1)).astype(cp.float64)
    expected_p, expected_r = p.copy(), r.copy()
    for _ in range(20):
        momentum_update_fp64(force, 0.00123, expected_p)
        position_update_fp64(expected_p, masses, 0.0007, expected_r)
        kick_drift_fp64(force, masses, 0.00123, 0.0007, p, r)
    assert cp.array_equal(p, expected_p)
    assert cp.array_equal(r, expected_r)


def test_optimized_verlet_batches_provider_checks_across_simulation_run(
    mock_state_with_momentum,
    mock_context,
):
    model = GeometryOnlyHarmonicModel()
    simulation = Simulation(
        mock_state_with_momentum,
        mock_context,
        0.001,
        [],
        OptimizedVelocityVerlet(force_evaluator(model)),
    )

    simulation.run(5)

    assert model.batch_starts == 1
    assert model.batch_ends == 1
    assert model.fresh_evaluations == 5


def test_optimized_verlet_preserves_step_error_when_batch_cleanup_fails(
    mock_state_with_momentum,
    mock_context,
):
    class FailingGeometryModel(GeometryOnlyHarmonicModel):
        def compute_fresh(self, state, context, properties=None):
            raise RuntimeError("propagation failure")

        def end_batch(self):
            super().end_batch()
            raise RuntimeError("cleanup failure")

    model = FailingGeometryModel()
    simulation = Simulation(
        mock_state_with_momentum,
        mock_context,
        0.001,
        [],
        OptimizedVelocityVerlet(force_evaluator(model)),
    )

    with pytest.raises(RuntimeError, match="propagation failure"):
        simulation.run(1)

    assert model.batch_starts == 1
    assert model.batch_ends == 1


def test_optimized_verlet_propagates_batch_check_failure(mock_state, mock_context):
    class NonfiniteModel(GeometryOnlyHarmonicModel):
        def end_batch(self):
            super().end_batch()
            raise ValueError("nonfinite batch")

    model = NonfiniteModel()
    simulation = Simulation(mock_state, mock_context, .001, [],
                            OptimizedVelocityVerlet(force_evaluator(model)))
    with pytest.raises(ValueError, match="nonfinite batch"):
        simulation.run(1)
    assert model.batch_ends == 1


def resolved_conditions(temp=300.0, stress=None, constraints=()):
    context = SimulationContext(
        target_temp=temp,
        target_stress=(
            TargetStress.constant(stress, unit="eV/A^3")
            if stress is not None
            else None
        ),
        constraints=list(constraints),
    )
    return context.resolve(step=0, time=0.0)


def extend_barostat(state, conditions, config):
    MTTKNPTBarostatOp(config).extend_state(state, conditions)
    return state.get_extension("mttk_barostat", required=True)


def _strain_generator(component):
    tensor = cp.zeros((3, 3), dtype=float)
    i, j = {
        "x": (0, 0),
        "y": (1, 1),
        "z": (2, 2),
        "xy": (0, 1),
        "xz": (0, 2),
        "yz": (1, 2),
    }[component]
    if i == j:
        tensor[i, i] = 1.0
    else:
        tensor[i, j] = 0.5
        tensor[j, i] = 0.5
    return tensor


def _strained_box(box, component, amount):
    generator = _strain_generator(component) * amount
    eigvals, eigvecs = cp.linalg.eigh(generator)
    exponential = (eigvecs * cp.exp(eigvals)[None, :]) @ eigvecs.T
    return box @ exponential


def test_tspin_drift_updates_only_spins(mock_state, mock_context):
    spins = cp.asarray([[1.0, 0.0, 0.0]] * mock_state.local.n_owned)
    momenta = cp.asarray([[0.2, -0.4, 0.6]] * mock_state.local.n_owned)
    inertia = cp.asarray([2.0] * mock_state.local.n_owned)
    ext = CanonicalSpinExtension(spins, momenta, inertia)
    mock_state.register_extension(ext)
    initial_momenta = ext.momenta.copy()

    TSPINDriftOp().apply(mock_state, mock_context, 0.5)

    expected = spins + 0.5 * momenta / inertia[:, None]
    assert bool(cp.allclose(ext.spins, expected))
    assert bool(cp.array_equal(ext.momenta, initial_momenta))


def test_tspin_drift_accepts_integer_valued_python_lists(mock_state, mock_context):
    """Catch integer canonical storage that cannot accept a drift update."""
    ext = CanonicalSpinExtension(
        [[1, 1, 0]] * mock_state.local.n_owned,
        [[1, 0, 0]] * mock_state.local.n_owned,
        2,
    )
    mock_state.register_extension(ext)

    TSPINDriftOp().apply(mock_state, mock_context, 0.5)

    assert bool(
        cp.allclose(
            ext.spins,
            cp.asarray([[1.25, 1.0, 0.0]] * mock_state.local.n_owned),
        )
    )


def test_tspin_drift_updates_only_active_spin_rows(mock_state, mock_context):
    """Catch inactive coordinates drifting away from exact zero."""
    spin = CanonicalSpinExtension(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        [[0.4, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.6, 0.0, 0.0]],
        [2.0, 3.0, 4.0],
        active_mask=cp.asarray([True, False, True]),
    )
    mock_state.register_extension(spin)

    TSPINDriftOp().apply(mock_state, mock_context, 0.5)

    assert bool(
        cp.allclose(
            spin.spins,
            cp.asarray([[1.1, 0.0, 0.0], [0.0, 0.0, 0.0], [1.925, 0.0, 0.0]]),
        )
    )
    assert bool(cp.array_equal(spin.spins[1], cp.zeros(3)))


def test_tspin_kick_updates_only_momenta_and_metadata(mock_state, mock_context):
    spins = cp.asarray([[1.0, 0.0, 0.0]] * mock_state.local.n_owned)
    momenta = cp.asarray([[0.2, -0.4, 0.6]] * mock_state.local.n_owned)
    inertia = cp.asarray([2.0] * mock_state.local.n_owned)
    ext = CanonicalSpinExtension(spins, momenta, inertia)
    mock_state.register_extension(ext)
    initial_spins = ext.spins.copy()
    initial_momenta = ext.momenta.copy()
    magnetic_forces = cp.asarray(
        [[0.3, -0.2, 0.1], [-0.5, 0.4, -0.3], [0.7, -0.6, 0.5]]
    )
    dt = 0.75
    evaluator = ForceEvaluator.from_model(PropertyForceModel(magnetic_forces))
    op = TSPINKickOp(evaluator)

    op.apply(mock_state, mock_context, dt)

    expected_momenta = initial_momenta + dt * magnetic_forces
    assert bool(cp.array_equal(ext.momenta, expected_momenta))
    assert bool(cp.array_equal(ext.spins, initial_spins))
    assert op.required_properties == (MAGNETIC_FORCES,)
    assert op.required_extensions == ("spin",)
    assert op.modifies == ("spin.momenta",)


def test_tspin_kick_accepts_integer_valued_python_lists(mock_state, mock_context):
    """Catch integer canonical storage that cannot accept a kick update."""
    ext = CanonicalSpinExtension(
        [[1, 1, 0]] * mock_state.local.n_owned,
        [[1, 0, 0]] * mock_state.local.n_owned,
        2,
    )
    mock_state.register_extension(ext)
    evaluator = ForceEvaluator.from_model(
        PropertyForceModel([[0.5, 0.0, 0.0]] * mock_state.local.n_owned)
    )

    TSPINKickOp(evaluator).apply(mock_state, mock_context, 0.5)

    assert bool(
        cp.allclose(
            ext.momenta,
            cp.asarray([[1.25, 0.0, 0.0]] * mock_state.local.n_owned),
        )
    )


def test_tspin_kick_updates_only_active_spin_rows(mock_state, mock_context):
    """Catch force-model output activating a masked canonical site."""
    spin = CanonicalSpinExtension(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        cp.zeros((3, 3)),
        [2.0, 3.0, 4.0],
        active_mask=cp.asarray([True, False, True]),
    )
    mock_state.register_extension(spin)
    evaluator = ForceEvaluator.from_model(
        PropertyForceModel([[0.2, 0.0, 0.0], [9.0, 8.0, 7.0], [-0.4, 0.0, 0.0]])
    )

    TSPINKickOp(evaluator).apply(mock_state, mock_context, 0.5)

    assert bool(
        cp.array_equal(
            spin.momenta,
            cp.asarray([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.2, 0.0, 0.0]]),
        )
    )
    assert bool(cp.array_equal(spin.momenta[1], cp.zeros(3)))


def test_tspin_nve_has_symmetric_velocity_verlet_composition():
    """A TSPIN NVE step contains only canonical spin kick/drift subflows."""
    evaluator = ForceEvaluator.from_model(
        PropertyForceModel(cp.zeros((3, 3), dtype=float))
    )

    ensemble = TSPINNVE(evaluator)

    assert [type(op) for op, _ in ensemble.op_list] == [
        TSPINKickOp,
        TSPINDriftOp,
        TSPINKickOp,
    ]
    assert [fraction for _, fraction in ensemble.op_list] == [0.5, 1.0, 0.5]
    assert ensemble.required_properties == (MAGNETIC_FORCES,)
    assert ensemble.required_extensions == ("spin",)
    assert ensemble.modifies == ("spin.momenta", "spin.spins")


def test_tspin_nvt_has_symmetric_five_stage_composition():
    """Catch wrong stage order, coefficients, or duplicate thermostat state."""
    evaluator = ForceEvaluator.from_model(
        PropertyForceModel(cp.zeros((3, 3), dtype=float))
    )

    ensemble = TSPINNVT(0.2, evaluator, tchain=4, tloop=2)

    assert [type(op) for op, _ in ensemble.op_list] == [
        TSPINNoseHooverChainThermostatOp,
        TSPINKickOp,
        TSPINDriftOp,
        TSPINKickOp,
        TSPINNoseHooverChainThermostatOp,
    ]
    assert [fraction for _, fraction in ensemble.op_list] == [
        0.5,
        0.5,
        1.0,
        0.5,
        0.5,
    ]
    assert ensemble.op_list[0][0] is ensemble.op_list[-1][0]
    assert ensemble.required_properties == (MAGNETIC_FORCES,)
    assert ensemble.required_extensions == ("spin", "tspin_nh_thermostat")
    assert ensemble.modifies == (
        "spin.momenta",
        "tspin_nh_thermostat",
        "spin.spins",
    )


def test_tspin_nvt_simulation_initialization_registers_compatible_chain(mock_state):
    """Catch failure to register/reuse spin thermostat state before validation."""
    mock_state.register_extension(
        CanonicalSpinExtension(
            cp.ones((3, 3)),
            cp.zeros((3, 3)),
            cp.ones(3),
        )
    )
    evaluator = ForceEvaluator.from_model(
        LandauHeisenbergForceModel(a=1.0, b=0.0, J=0.0)
    )
    simulation = Simulation(
        state=mock_state,
        context=SimulationContext(target_temp=300.0, constraints=[]),
        dt=0.001,
        initializer=[],
        ensemble=TSPINNVT(0.1, evaluator),
    )

    simulation.initialize()

    thermostat = mock_state.get_extension("tspin_nh_thermostat", required=True)
    assert isinstance(thermostat, TSPINNHThermostatExtension)
    assert thermostat.spin_dof == 9


@pytest.mark.parametrize(
    "target_temp",
    [None, 0.0, -1.0, cp.nan, cp.inf, "300", True],
)
def test_tspin_nvt_rejects_invalid_static_target_temperature(target_temp):
    """Catch invalid temperature specifications reaching initialization."""
    evaluator = ForceEvaluator.from_model(
        PropertyForceModel(cp.zeros((1, 3), dtype=float))
    )

    with pytest.raises((TypeError, ValueError), match="target_temp"):
        TSPINNVT(0.1, evaluator).validate_context(
            SimulationContext(target_temp=target_temp)
        )


def test_tspin_nvt_validate_state_requires_active_canonical_spin(mock_state):
    """Catch legacy or zero-active spin state passing ensemble validation."""
    evaluator = ForceEvaluator.from_model(
        PropertyForceModel(cp.zeros((3, 3), dtype=float))
    )
    mock_state.register_extension(
        CanonicalSpinExtension(
            cp.zeros((3, 3)),
            inertias=1.0,
            active_mask=cp.asarray([False, False, False]),
        )
    )

    with pytest.raises(ValueError, match="active spin"):
        TSPINNVT(0.1, evaluator).validate_state(mock_state)


def test_tspin_nvt_conserved_energy_is_spin_extended_hamiltonian(mock_state):
    """Catch atomic kinetic energy or missing chain energy in NVT reporting."""
    spin = CanonicalSpinExtension(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        [[0.3, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.4, 0.0, 0.0]],
        [1.5, 2.0, 2.5],
        active_mask=cp.asarray([True, False, True]),
    )
    mock_state.register_extension(spin)
    mock_state.local.p[:] = 99.0
    conditions = resolved_conditions(temp=325.0)
    ensemble = TSPINNVT(
        0.2,
        ForceEvaluator.from_model(
            LandauHeisenbergForceModel(a=2.0, b=0.0, J=0.0)
        ),
    )
    thermostat_op = ensemble.op_list[0][0]
    thermostat_op.extend_state(mock_state, conditions)
    thermostat = mock_state.tspin_nh_thermostat
    thermostat.eta[:] = cp.asarray([0.1, -0.2, 0.3, 0.0])
    thermostat.p_eta[:] = cp.asarray([0.01, -0.02, 0.03, 0.0])
    expected_physical = float(spin.kinetic_energy) + 1.25
    expected_thermostat = thermostat.get_thermostat_energy(
        mock_state,
        conditions,
    )

    energy = ensemble.get_conserved_energy(mock_state, conditions)

    assert float(energy) == pytest.approx(
        expected_physical + expected_thermostat
    )


def make_tspin_nvt_simulation(dt):
    """Build a deterministic active/inactive NVT trajectory."""
    state = State(
        r=cp.asarray([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        p=cp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
        m=cp.ones(3),
        box=cp.eye(3) * 20.0,
        atomic_number=cp.ones(3, dtype=int),
        pbc=cp.asarray([False, False, False]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            [[0.2, -0.1, 0.05], [0.0, 0.0, 0.0], [-0.15, 0.08, 0.03]],
            [[0.04, -0.02, 0.01], [0.0, 0.0, 0.0], [-0.03, 0.01, 0.02]],
            [1.0, 2.0, 1.5],
            active_mask=cp.asarray([True, False, True]),
        )
    )
    return Simulation(
        state=state,
        context=SimulationContext(target_temp=300.0, constraints=[]),
        dt=dt,
        initializer=[],
        ensemble=TSPINNVT(
            0.08,
            ForceEvaluator.from_model(
                LandauHeisenbergForceModel(a=0.7, b=0.4, J=0.0)
            ),
        ),
    )


def test_tspin_nvt_is_time_reversible_with_physical_and_chain_reversal():
    """Catch a nonsymmetric thermostat--kick--drift composition."""
    simulation = make_tspin_nvt_simulation(0.0005)
    simulation.initialize()
    spin = simulation.state.spin
    thermostat = simulation.state.tspin_nh_thermostat
    initial = tuple(
        value.copy()
        for value in (
            spin.spins,
            spin.momenta,
            thermostat.eta,
            thermostat.p_eta,
            simulation.state.local.r,
            simulation.state.local.p,
        )
    )

    for _ in range(80):
        simulation.step()
    spin.momenta[spin.active_mask] *= -1
    thermostat.p_eta[:thermostat.tchain] *= -1
    for _ in range(80):
        simulation.step()
    spin.momenta[spin.active_mask] *= -1
    thermostat.p_eta[:thermostat.tchain] *= -1

    final = (
        spin.spins,
        spin.momenta,
        thermostat.eta,
        thermostat.p_eta,
        simulation.state.local.r,
        simulation.state.local.p,
    )
    for before, after in zip(initial, final):
        assert bool(cp.allclose(after, before, rtol=0.0, atol=5e-12))
    assert bool(cp.array_equal(spin.spins[1], cp.zeros(3)))
    assert bool(cp.array_equal(spin.momenta[1], cp.zeros(3)))


def maximum_tspin_nvt_energy_error(dt, total_time=0.2):
    """Return maximum extended-energy error for one deterministic run."""
    simulation = make_tspin_nvt_simulation(dt)
    simulation.initialize()
    initial = float(
        simulation.ensemble.get_conserved_energy(
            simulation.state,
            simulation.conditions,
        )
    )
    maximum = 0.0
    for _ in range(round(total_time / dt)):
        simulation.step()
        energy = float(
            simulation.ensemble.get_conserved_energy(
                simulation.state,
                simulation.conditions,
            )
        )
        maximum = max(maximum, abs(energy - initial))
    return maximum


def test_tspin_nvt_extended_energy_error_decreases_with_timestep():
    """Catch loss of symmetric second-order physical splitting."""
    coarse_error = maximum_tspin_nvt_energy_error(0.004)
    fine_error = maximum_tspin_nvt_energy_error(0.002)

    assert coarse_error > 0.0
    assert math.isfinite(coarse_error)
    assert math.isfinite(fine_error)
    assert coarse_error < 1e-5
    assert fine_error < coarse_error / 3.0


def make_interacting_tspin_nvt_simulation(dt, exchange=0.25):
    """Build a bounded onsite Landau/quartic chain with exchange."""
    state = State(
        r=cp.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
             [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        ),
        p=cp.zeros((4, 3)),
        m=cp.ones(4),
        box=cp.eye(3) * 20.0,
        atomic_number=cp.ones(4, dtype=int),
        pbc=cp.asarray([False, False, False]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            [[0.8, 0.1, -0.2], [-0.3, 0.7, 0.1],
             [0.2, -0.4, 0.9], [0.6, 0.2, 0.3]],
            [[0.03, -0.01, 0.02], [-0.02, 0.01, 0.04],
             [0.01, 0.03, -0.02], [-0.04, 0.02, 0.01]],
            inertias=0.02,
        )
    )
    return Simulation(
        state=state,
        context=SimulationContext(target_temp=100.0, constraints=[]),
        dt=dt,
        initializer=[],
        ensemble=TSPINNVT(
            0.05,
            ForceEvaluator.from_model(
                LandauHeisenbergForceModel(
                    a=0.7,
                    b=0.4,
                    J=exchange,
                    cutoff=1.1,
                )
            ),
        ),
    )


def maximum_interacting_tspin_nvt_energy_error(dt, total_time=0.2):
    """Return extended-energy error for the exchange-coupled model."""
    simulation = make_interacting_tspin_nvt_simulation(dt)
    simulation.initialize()
    initial = float(
        simulation.ensemble.get_conserved_energy(
            simulation.state,
            simulation.conditions,
        )
    )
    maximum = 0.0
    for _ in range(round(total_time / dt)):
        simulation.step()
        current = float(
            simulation.ensemble.get_conserved_energy(
                simulation.state,
                simulation.conditions,
            )
        )
        maximum = max(maximum, abs(current - initial))
    return maximum


def test_tspin_nvt_interacting_landau_energy_converges_with_timestep():
    """Exercise the NVT split with nonzero Heisenberg exchange forces."""
    interacting = make_interacting_tspin_nvt_simulation(0.002)
    onsite_only = make_interacting_tspin_nvt_simulation(0.002, exchange=0.0)
    interacting.initialize()
    onsite_only.initialize()
    exchange_contribution = float(
        interacting.ensemble.get_conserved_energy(
            interacting.state,
            interacting.conditions,
        )
        - onsite_only.ensemble.get_conserved_energy(
            onsite_only.state,
            onsite_only.conditions,
        )
    )
    coarse_error = maximum_interacting_tspin_nvt_energy_error(0.004)
    fine_error = maximum_interacting_tspin_nvt_energy_error(0.002)

    assert abs(exchange_contribution) > 1e-3
    assert coarse_error > 0.0
    assert math.isfinite(coarse_error)
    assert math.isfinite(fine_error)
    assert coarse_error < 5e-4
    assert fine_error < coarse_error / 3.0


def test_tspin_nvt_samples_quartic_canonical_observables():
    """Catch noncanonical spin kinetic/configurational sampling or mask leaks."""
    n_active = 128
    temperature = 300.0
    kT = Constants.kB * temperature
    cp.random.seed(20260902)
    gamma_samples = cp.random.gamma(0.75, 1.0, n_active)
    radii = (4.0 * kT * gamma_samples) ** 0.25
    directions = cp.random.standard_normal((n_active, 3))
    directions /= cp.linalg.norm(directions, axis=1)[:, None]
    spins = cp.vstack(
        [directions * radii[:, None], cp.zeros((1, 3))]
    )
    state = State(
        r=cp.zeros((n_active + 1, 3)),
        p=cp.zeros((n_active + 1, 3)),
        m=cp.ones(n_active + 1),
        box=cp.eye(3) * 100.0,
        atomic_number=cp.ones(n_active + 1, dtype=int),
        pbc=cp.asarray([False, False, False]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            spins,
            inertias=cp.full(n_active + 1, 0.02),
            active_mask=cp.asarray([True] * n_active + [False]),
        )
    )
    initial_positions = state.local.r.copy()
    simulation = Simulation(
        state=state,
        context=SimulationContext(target_temp=temperature, constraints=[]),
        dt=0.001,
        initializer=[TSPINMaxwellBoltzmannDistribution()],
        ensemble=TSPINNVT(
            0.05,
            ForceEvaluator.from_model(
                LandauHeisenbergForceModel(a=0.0, b=1.0, J=0.0)
            ),
        ),
    )
    simulation.initialize()
    for _ in range(200):
        simulation.step()
    kinetic_samples = []
    radius_squared_samples = []
    for step in range(600):
        simulation.step()
        if step % 3 == 0:
            kinetic_samples.append(float(state.spin.kinetic_energy))
            radius_squared_samples.append(
                float(cp.mean(cp.sum(state.spin.spins[:n_active] ** 2, axis=1)))
            )

    kinetic_samples = cp.asarray(kinetic_samples)
    radius_squared_samples = cp.asarray(radius_squared_samples)
    expected_kinetic_mean = 1.5 * n_active * kT
    expected_kinetic_variance = 1.5 * n_active * kT**2
    expected_radius_squared = (
        math.sqrt(4.0 * kT)
        * math.gamma(1.25)
        / math.gamma(0.75)
    )
    assert float(cp.mean(kinetic_samples)) == pytest.approx(
        expected_kinetic_mean,
        rel=0.12,
    )
    assert float(cp.var(kinetic_samples)) == pytest.approx(
        expected_kinetic_variance,
        rel=0.65,
    )
    assert float(cp.mean(radius_squared_samples)) == pytest.approx(
        expected_radius_squared,
        rel=0.15,
    )
    assert bool(cp.array_equal(state.spin.spins[-1], cp.zeros(3)))
    assert bool(cp.array_equal(state.spin.momenta[-1], cp.zeros(3)))
    assert bool(cp.array_equal(state.local.r, initial_positions))


def test_tspin_nve_rejects_direction_only_spin_state(mock_state):
    """TSPIN NVE must not accept the legacy direction-only spin state."""
    mock_state.register_extension(SpinExtension(cp.ones((mock_state.local.n_owned, 3))))
    evaluator = ForceEvaluator.from_model(
        PropertyForceModel(cp.zeros((mock_state.local.n_owned, 3), dtype=float))
    )

    with pytest.raises(TypeError, match="CanonicalSpinExtension"):
        TSPINNVE(evaluator).validate_state(mock_state)


def test_tspin_nve_rejects_canonical_spin_atom_count_mismatch(mock_state):
    """TSPIN NVE rejects canonical phase space for a different lattice size."""
    mock_state.register_extension(
        CanonicalSpinExtension(
            cp.ones((mock_state.local.n_owned - 1, 3)),
            cp.zeros((mock_state.local.n_owned - 1, 3)),
            cp.ones(mock_state.local.n_owned - 1),
        )
    )
    evaluator = ForceEvaluator.from_model(
        PropertyForceModel(cp.zeros((mock_state.local.n_owned, 3), dtype=float))
    )

    with pytest.raises(ValueError, match="expected 3 atoms, got 2"):
        TSPINNVE(evaluator).validate_state(mock_state)


def test_tspin_nve_rejects_empty_canonical_phase_space(mock_state):
    """Catch empty ASE placeholders being accepted for dynamics."""
    mock_state.register_extension(CanonicalSpinExtension())
    evaluator = ForceEvaluator.from_model(
        PropertyForceModel(cp.zeros((mock_state.local.n_owned, 3), dtype=float))
    )

    with pytest.raises(ValueError, match="phase space is not populated"):
        TSPINNVE(evaluator).validate_state(mock_state)


def test_tspin_nve_revalidates_replaced_momenta(mock_state):
    """Catch public momentum replacement with a dynamics-invalid shape."""
    spin = CanonicalSpinExtension(
        cp.ones((mock_state.local.n_owned, 3)),
        cp.zeros((mock_state.local.n_owned, 3)),
        cp.ones(mock_state.local.n_owned),
    )
    spin.momenta = cp.zeros((mock_state.local.n_owned, 2))
    mock_state.register_extension(spin)
    evaluator = ForceEvaluator.from_model(
        PropertyForceModel(cp.zeros((mock_state.local.n_owned, 3), dtype=float))
    )

    with pytest.raises(ValueError, match=r"momenta must have shape \(N, 3\)"):
        TSPINNVE(evaluator).validate_state(mock_state)


def test_tspin_nve_revalidates_replaced_inertias(mock_state):
    """Catch public inertia replacement with a dynamics-invalid shape."""
    spin = CanonicalSpinExtension(
        cp.ones((mock_state.local.n_owned, 3)),
        cp.zeros((mock_state.local.n_owned, 3)),
        cp.ones(mock_state.local.n_owned),
    )
    spin.inertias = cp.ones((mock_state.local.n_owned, 1))
    mock_state.register_extension(spin)
    evaluator = ForceEvaluator.from_model(
        PropertyForceModel(cp.zeros((mock_state.local.n_owned, 3), dtype=float))
    )

    with pytest.raises(ValueError, match=r"inertias must have shape \(N,\)"):
        TSPINNVE(evaluator).validate_state(mock_state)


def test_tspin_nve_conserved_energy_combines_spin_kinetic_and_magnetic_energy(
    mock_state, mock_context
):
    """The fixed-lattice Hamiltonian includes canonical spin kinetic energy."""
    spin = CanonicalSpinExtension(
        cp.asarray(
            [[1.0, -2.0, 0.5], [-0.5, 1.5, 2.0], [2.0, 0.0, -1.0]]
        ),
        cp.asarray(
            [[0.3, -0.4, 0.5], [-0.6, 0.7, -0.8], [0.9, -1.0, 1.1]]
        ),
        cp.asarray([1.5, 2.0, 2.5]),
    )
    mock_state.register_extension(spin)
    ensemble = TSPINNVE(
        ForceEvaluator.from_model(LandauHeisenbergForceModel(a=2.0, b=0.0, J=0.0))
    )

    conserved_energy = ensemble.get_conserved_energy(mock_state, mock_context)

    expected = cp.sum(spin.momenta**2 / (2.0 * spin.inertias[:, None]))
    expected += cp.sum(0.5 * 2.0 * cp.sum(spin.spins**2, axis=1))
    assert float(conserved_energy) == pytest.approx(float(expected))


def test_tspin_reuses_endpoint_miao_inference_for_energy_and_next_step():
    """Three logged Verlet steps need only the initial and endpoint inferences."""
    state = State(
        r=cp.zeros((1, 3)),
        p=cp.zeros((1, 3)),
        m=cp.ones(1),
        box=cp.eye(3) * 10.0,
        atomic_number=cp.asarray([1]),
        pbc=cp.asarray([False, False, False]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            cp.asarray([[1.0, 0.0, 0.0]]),
            cp.asarray([[0.2, 0.0, 0.0]]),
            1.0,
        )
    )
    model = CountingMiaoForceModel()
    simulation = Simulation(
        state=state,
        context=SimulationContext(target_temp=0.0, constraints=[]),
        dt=0.1,
        initializer=[],
        ensemble=TSPINNVE(ForceEvaluator.from_model(model)),
    )

    for _ in range(3):
        simulation.step()
        simulation.ensemble.get_conserved_energy(
            simulation.state,
            simulation.conditions,
        )

    assert model.inference_count == 4


def test_tspin_nve_magnitude_evolves_without_normalization():
    """Catch a projection or rewrite of the canonical Cartesian spin."""
    kappa = 1.0
    inertia = 2.0
    dt = 0.1
    state = State(
        r=cp.zeros((1, 3)),
        p=cp.zeros((1, 3)),
        m=cp.ones(1),
        box=cp.eye(3) * 10.0,
        atomic_number=cp.asarray([1]),
        pbc=cp.asarray([False, False, False]),
    )
    spin = CanonicalSpinExtension(
        cp.asarray([[1.0, 0.0, 0.0]]),
        cp.asarray([[0.4, 0.0, 0.0]]),
        inertia,
    )
    state.register_extension(spin)
    simulation = Simulation(
        state=state,
        context=SimulationContext(target_temp=0.0, constraints=[]),
        dt=dt,
        initializer=[],
        ensemble=TSPINNVE(
            ForceEvaluator.from_model(
                LandauHeisenbergForceModel(a=kappa, b=0.0, J=0.0)
            )
        ),
    )

    simulation.step()

    expected_spin = 1.0 + dt * (0.4 - 0.5 * dt * kappa) / inertia
    assert float(spin.magnitude[0]) != pytest.approx(1.0, abs=1e-12)
    assert bool(
        cp.allclose(
            spin.spins,
            cp.asarray([[expected_spin, 0.0, 0.0]]),
            rtol=0.0,
            atol=1e-14,
        )
    )


def harmonic_solution(spin0, momentum0, inertia, kappa, time):
    omega = (kappa / inertia) ** 0.5
    spin = (
        spin0 * math.cos(omega * time)
        + momentum0 / (inertia * omega) * math.sin(omega * time)
    )
    momentum = (
        momentum0 * math.cos(omega * time)
        - inertia * omega * spin0 * math.sin(omega * time)
    )
    return spin, momentum


def make_harmonic_tspin_simulation(spin0, momentum0, inertia, kappa, dt):
    """Build a one-site Cartesian harmonic-spin simulation."""
    state = State(
        r=cp.zeros((1, 3)),
        p=cp.zeros((1, 3)),
        m=cp.ones(1),
        box=cp.eye(3) * 10.0,
        atomic_number=cp.asarray([1]),
        pbc=cp.asarray([False, False, False]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            cp.asarray([[spin0, 0.0, 0.0]]),
            cp.asarray([[momentum0, 0.0, 0.0]]),
            inertia,
        )
    )
    simulation = Simulation(
        state=state,
        context=SimulationContext(target_temp=0.0, constraints=[]),
        dt=dt,
        initializer=[],
        ensemble=TSPINNVE(
            ForceEvaluator.from_model(
                LandauHeisenbergForceModel(a=kappa, b=0.0, J=0.0)
            )
        ),
    )
    return simulation


def run_harmonic_tspin(spin0, momentum0, inertia, kappa, total_time, dt):
    """Run one Cartesian harmonic spin exactly to the requested time."""
    simulation = make_harmonic_tspin_simulation(
        spin0,
        momentum0,
        inertia,
        kappa,
        dt,
    )
    nsteps = round(total_time / dt)
    assert nsteps * dt == pytest.approx(total_time, rel=0.0, abs=1e-15)

    simulation.initialize()
    energies = [
        float(
            simulation.ensemble.get_conserved_energy(
                simulation.state,
                simulation.conditions,
            )
        )
    ]
    for _ in range(nsteps):
        simulation.step()
        energies.append(
            float(
                simulation.ensemble.get_conserved_energy(
                    simulation.state,
                    simulation.conditions,
                )
            )
        )
    return simulation, energies


def test_tspin_nve_second_order_harmonic_convergence():
    """Catch a nonsymmetric or first-order canonical spin update."""
    kappa = 1.7
    inertia = 2.3
    spin0 = 0.8
    momentum0 = -0.35
    total_time = 0.8
    exact_spin, exact_momentum = harmonic_solution(
        spin0,
        momentum0,
        inertia,
        kappa,
        total_time,
    )

    coarse_simulation, _ = run_harmonic_tspin(
        spin0,
        momentum0,
        inertia,
        kappa,
        total_time,
        dt=0.02,
    )
    fine_simulation, _ = run_harmonic_tspin(
        spin0,
        momentum0,
        inertia,
        kappa,
        total_time,
        dt=0.01,
    )
    coarse_spin = coarse_simulation.state.spin
    fine_spin = fine_simulation.state.spin
    coarse_error = abs(float(coarse_spin.spins[0, 0]) - exact_spin)
    coarse_error += abs(float(coarse_spin.momenta[0, 0]) - exact_momentum)
    fine_error = abs(float(fine_spin.spins[0, 0]) - exact_spin)
    fine_error += abs(float(fine_spin.momenta[0, 0]) - exact_momentum)

    assert fine_error < coarse_error / 3.5


def test_tspin_nve_is_time_reversible_after_momentum_reversal():
    """Catch an asymmetric kick/drift composition or hidden projection."""
    dt = 0.005
    nsteps = 100
    simulation = make_harmonic_tspin_simulation(
        spin0=0.8,
        momentum0=-0.35,
        inertia=2.3,
        kappa=1.7,
        dt=dt,
    )
    spin = simulation.state.spin
    initial_spins = spin.spins.copy()
    initial_momenta = spin.momenta.copy()

    simulation.run(nsteps)
    spin.momenta *= -1.0
    simulation.run(nsteps)

    assert bool(cp.allclose(spin.spins, initial_spins, rtol=0.0, atol=2e-11))
    assert bool(
        cp.allclose(spin.momenta, -initial_momenta, rtol=0.0, atol=2e-11)
    )


def test_tspin_nve_energy_error_is_bounded_under_refinement():
    """Catch secular energy drift or a non-second-order spin integrator."""
    parameters = dict(
        spin0=0.8,
        momentum0=-0.35,
        inertia=2.3,
        kappa=1.7,
        total_time=2.0,
    )
    _, coarse_energies = run_harmonic_tspin(**parameters, dt=0.02)
    _, fine_energies = run_harmonic_tspin(**parameters, dt=0.01)
    coarse_errors = [abs(energy - coarse_energies[0]) for energy in coarse_energies]
    fine_errors = [abs(energy - fine_energies[0]) for energy in fine_energies]
    coarse_max_error = max(coarse_errors)
    fine_max_error = max(fine_errors)

    assert all(math.isfinite(energy) for energy in coarse_energies)
    assert all(math.isfinite(energy) for energy in fine_energies)
    assert any(
        later < earlier for earlier, later in zip(coarse_errors, coarse_errors[1:])
    )
    assert any(
        later < earlier for earlier, later in zip(fine_errors, fine_errors[1:])
    )
    assert fine_max_error < coarse_max_error / 3.5


@pytest.mark.parametrize("bound,toward", [(1., 0.), (-1., 0.), (0., -1.)])
def test_pressure_roundoff_counts_two_representable_steps(bound, toward):
    from pydyn.dynamics.ensembles.barostat_work import _same_pressure

    second = math.nextafter(math.nextafter(bound, toward), toward)
    third = math.nextafter(second, toward)
    assert _same_pressure(bound, second) and _same_pressure(second, bound)
    assert not _same_pressure(bound, third) and not _same_pressure(third, bound)


def test_pressure_binding_compares_only_finite_values():
    from pydyn.dynamics.ensembles.barostat_work import _same_pressure

    assert _same_pressure(-0., 0.)
    for value in (math.inf, -math.inf, math.nan):
        assert not _same_pressure(value, value)
        assert not _same_pressure(value, 0.)


def test_static_external_work_decomposes_xy_nonhydrostatic_target(mock_state):
    from pydyn.dynamics.ensembles.barostat_work import build_static_external_work

    work = build_static_external_work(
        mock_state.box,
        {"x": 1.0, "y": -0.5},
        ("x", "y"),
    )

    assert work.hydrostatic_pressure == pytest.approx(0.25)
    assert cp.allclose(
        work.target_stress,
        cp.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, -0.5, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ),
    )


@pytest.mark.parametrize("component", ["x", "y", "xy"])
def test_external_work_gradient_matches_finite_difference(mock_state, component):
    from pydyn.dynamics.ensembles.barostat_work import (
        build_static_external_work,
        external_work_energy,
        external_work_gradient_tensor,
    )

    work = build_static_external_work(
        mock_state.box,
        {"x": 1.0, "y": -0.5, "xy": 0.2},
        ("x", "y", "xy"),
    )
    eps = 1e-6
    plus = external_work_energy(
        work,
        _strained_box(mock_state.box, component, eps),
    )
    minus = external_work_energy(
        work,
        _strained_box(mock_state.box, component, -eps),
    )
    finite_difference = (plus - minus) / (2 * eps)
    gradient = external_work_gradient_tensor(work, mock_state.box)
    expected = BarostatConfig(("x", "y", "xy"), "none", 1.0).component_values(
        gradient
    )[component]

    assert float(finite_difference) == pytest.approx(float(expected), rel=1e-6)


def test_existing_static_barostat_rejects_changed_target(mock_state):
    config = BarostatConfig(("x", "y"), "none", p_tau=1.0)
    extend_barostat(
        mock_state,
        resolved_conditions(stress={"x": 1.0, "y": -1.0}),
        config,
    )

    with pytest.raises(ValueError, match="static target stress"):
        MTTKNPTBarostatOp(config).extend_state(
            mock_state,
            resolved_conditions(stress={"x": 2.0, "y": -1.0}),
        )


class TestBarostatConfig:
    @pytest.mark.parametrize(
        "components,couple,pressure_dof",
        [
            (("x", "y", "z"), "xyz", 1),
            (("x", "y", "z"), "none", 3),
            (("x", "y", "z"), "xy", 2),
            (("x", "y"), "xy", 1),
            (("x",), "none", 1),
            (("x", "y", "z", "xy", "xz", "yz"), "none", 6),
        ],
    )
    def test_pressure_dof_counts_independent_piston_modes(
        self,
        components,
        couple,
        pressure_dof,
    ):
        config = BarostatConfig(
            components=components,
            couple=couple,
            p_tau=1.0,
        )

        assert config.pressure_dof == pressure_dof

    def test_coupling_requires_active_members(self):
        with pytest.raises(ValueError, match="requires active components"):
            BarostatConfig(components=("x",), couple="xy", p_tau=1.0)

    def test_component_specific_damping_requires_equal_coupled_values(self):
        with pytest.raises(ValueError, match="same p_tau"):
            BarostatConfig(
                components=("x", "y"),
                couple="xy",
                p_tau={"x": 1.0, "y": 2.0},
            )

    def test_shortcuts_expand_to_lammps_component_sets(self):
        assert BarostatConfig.iso(1.0) == BarostatConfig(
            ("x", "y", "z"),
            "xyz",
            1.0,
        )
        assert BarostatConfig.aniso(1.0).components == ("x", "y", "z")
        assert BarostatConfig.tri(1.0).components == (
            "x",
            "y",
            "z",
            "xy",
            "xz",
            "yz",
        )

    def test_validation_rejects_missing_target_and_nonperiodic_direction(
        self,
        mock_state,
    ):
        config = BarostatConfig(("x", "z"), "none", p_tau=1.0)
        mock_state.pbc[2] = False

        with pytest.raises(ValueError, match="target.*z"):
            config.validate(
                mock_state,
                resolved_conditions(stress={"x": 0.0}),
            )

        with pytest.raises(ValueError, match="periodic.*z"):
            config.validate(
                mock_state,
                resolved_conditions(stress={"x": 0.0, "z": 0.0}),
            )

    def test_validation_rejects_different_coupled_schedules(self, mock_state):
        context = SimulationContext(
            target_temp=300.0,
            target_stress=TargetStress(
                {
                    "x": LinearRamp(0.0, 1.0, 0.0, 1.0),
                    "y": LinearRamp(0.0, 2.0, 0.0, 1.0),
                },
                unit="GPa",
            ),
        )
        config = BarostatConfig(("x", "y"), "xy", 1.0)

        with pytest.raises(ValueError, match="identical target schedules"):
            config.validate_specification(context)


class TestThermostatAndBarostatDof:
    def test_atomic_nhc_one_step_numerical_behavior_is_stable(self):
        """Catch arithmetic-order changes while sharing the NHC recurrence."""
        state = State(
            r=cp.zeros((2, 3)),
            p=cp.asarray(
                [[0.25, -0.5, 0.75], [-0.2, 0.4, -0.6]],
                dtype=float,
            ),
            m=cp.asarray([1.5, 2.5]),
            box=cp.eye(3),
            atomic_number=cp.asarray([1, 1]),
            pbc=cp.asarray([False, False, False]),
        )
        conditions = resolved_conditions(temp=325.0)
        op = NoseHooverChainThermostatOp(0.2, tchain=3, tloop=1)
        op.extend_state(state, conditions)
        thermostat = state.get_extension("nh_thermostat", required=True)
        thermostat.eta[:] = cp.asarray([0.1, -0.2, 0.3, 0.0])
        thermostat.p_eta[:] = cp.asarray([0.01, -0.02, 0.03, 0.0])

        op.apply(state, conditions, 0.005)

        assert bool(
            cp.allclose(
                state.local.p,
                cp.asarray(
                    [
                        [0.24814575730300079, -0.49629151460600157, 0.7444372719090024],
                        [-0.19851660584240063, 0.39703321168480127, -0.5955498175272019],
                    ]
                ),
                rtol=0.0,
                atol=1e-15,
            )
        )
        assert bool(
            cp.allclose(
                thermostat.eta,
                cp.asarray([0.10744461328303395, -0.28359770197873346, 0.4372366644635841, 0.0]),
                rtol=0.0,
                atol=1e-15,
            )
        )
        assert bool(
            cp.allclose(
                thermostat.p_eta,
                cp.asarray([0.00999686871868523, -0.017496473350033747, 0.03142787167208521, 0.0]),
                rtol=0.0,
                atol=1e-15,
            )
        )

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"t_tau": 0.0}, "t_tau"),
            ({"t_tau": cp.nan}, "t_tau"),
            ({"t_tau": cp.inf}, "t_tau"),
            ({"t_tau": "0.1"}, "t_tau"),
            ({"t_tau": True}, "t_tau"),
            ({"tchain": 0}, "tchain"),
            ({"tchain": 1.5}, "tchain"),
            ({"tchain": True}, "tchain"),
            ({"tloop": 0}, "tloop"),
            ({"tloop": 1.5}, "tloop"),
            ({"tloop": True}, "tloop"),
        ],
    )
    def test_atomic_nhc_rejects_invalid_constructor_parameters(
        self,
        overrides,
        message,
    ):
        """Catch invalid NHC configuration reaching chain integration."""
        parameters = {"t_tau": 0.1, "tchain": 3, "tloop": 1}
        parameters.update(overrides)

        with pytest.raises((TypeError, ValueError), match=message):
            NoseHooverChainThermostatOp(**parameters)

    def test_tspin_nhc_builds_spin_dof_chain_masses(self, mock_state):
        """Catch atomic DOF or atomic unit conversion in spin chain masses."""
        spin = CanonicalSpinExtension(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            cp.zeros((3, 3)),
            [1.0, 2.0, 3.0],
            active_mask=cp.asarray([True, False, True]),
        )
        mock_state.register_extension(spin)
        conditions = resolved_conditions(temp=325.0)

        TSPINNoseHooverChainThermostatOp(0.2, tchain=3).extend_state(
            mock_state,
            conditions,
        )

        thermostat = mock_state.get_extension(
            "tspin_nh_thermostat",
            required=True,
        )
        kT_tau2 = Constants.kB * 325.0 * 0.2**2
        assert isinstance(thermostat, TSPINNHThermostatExtension)
        assert float(thermostat.Q[0]) == pytest.approx(6 * kT_tau2)
        assert bool(cp.allclose(thermostat.Q[1:3], kT_tau2))
        assert float(thermostat.Q[-1]) == 1.0
        assert bool(cp.array_equal(thermostat.eta, cp.zeros(4)))
        assert bool(cp.array_equal(thermostat.p_eta, cp.zeros(4)))
        assert thermostat.spin_dof == 6

    def test_tspin_nhc_one_step_matches_direct_chain_recurrence(self, mock_state):
        """Catch wrong spin kinetic driver, scale target, or recurrence order."""
        spin = CanonicalSpinExtension(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [[0.25, -0.5, 0.75], [0.0, 0.0, 0.0], [-0.2, 0.4, -0.6]],
            [1.5, 2.0, 2.5],
            active_mask=cp.asarray([True, False, True]),
        )
        mock_state.register_extension(spin)
        conditions = resolved_conditions(temp=325.0)
        op = TSPINNoseHooverChainThermostatOp(0.2, tchain=3, tloop=1)
        op.extend_state(mock_state, conditions)
        thermostat = mock_state.tspin_nh_thermostat
        thermostat.eta[:] = cp.asarray([0.1, -0.2, 0.3, 0.0])
        thermostat.p_eta[:] = cp.asarray([0.01, -0.02, 0.03, 0.0])
        expected_momenta = spin.momenta.copy()
        expected_eta = thermostat.eta.copy()
        expected_p_eta = thermostat.p_eta.copy()
        Q = thermostat.Q.copy()
        active = cp.asarray([True, False, True])
        two_ke = cp.sum(
            expected_momenta[active] ** 2
            / spin.inertias[active, None]
        )
        kT = Constants.kB * 325.0
        dt = 0.005
        reference_coefficients = (
            1 / (2 - 2 ** (1 / 3)),
            -(2 ** (1 / 3)) / (2 - 2 ** (1 / 3)),
            1 / (2 - 2 ** (1 / 3)),
        )
        assert reference_coefficients == FOURTH_ORDER_COEFFS
        for coefficient in reference_coefficients:
            dt_sub = coefficient * dt
            dt2 = dt_sub / 2
            dt4 = dt_sub / 4
            for j in reversed(range(3)):
                damping = cp.exp(-dt4 * expected_p_eta[j + 1] / Q[j + 1])
                expected_p_eta[j] *= damping
                driver = (
                    two_ke - 6 * kT
                    if j == 0
                    else expected_p_eta[j - 1] ** 2 / Q[j - 1] - kT
                )
                expected_p_eta[j] += dt2 * driver
                expected_p_eta[j] *= damping
            expected_eta += dt_sub * expected_p_eta / Q
            factor = cp.exp(-dt_sub * expected_p_eta[0] / Q[0])
            two_ke *= factor**2
            expected_momenta[active] *= factor
            for j in range(3):
                damping = cp.exp(-dt4 * expected_p_eta[j + 1] / Q[j + 1])
                expected_p_eta[j] *= damping
                driver = (
                    two_ke - 6 * kT
                    if j == 0
                    else expected_p_eta[j - 1] ** 2 / Q[j - 1] - kT
                )
                expected_p_eta[j] += dt2 * driver
                expected_p_eta[j] *= damping
        initial_r = mock_state.local.r.copy()
        initial_p = mock_state.local.p.copy()

        op.apply(mock_state, conditions, dt)

        assert bool(cp.allclose(spin.momenta, expected_momenta, rtol=0.0, atol=1e-15))
        assert bool(cp.allclose(thermostat.eta, expected_eta, rtol=0.0, atol=1e-15))
        assert bool(cp.allclose(thermostat.p_eta, expected_p_eta, rtol=0.0, atol=1e-15))
        assert bool(cp.array_equal(spin.momenta[1], cp.zeros(3)))
        assert bool(cp.array_equal(mock_state.local.r, initial_r))
        assert bool(cp.array_equal(mock_state.local.p, initial_p))
        assert op.required_extensions == ("spin", "tspin_nh_thermostat")
        assert op.modifies == ("spin.momenta", "tspin_nh_thermostat")

    def test_tspin_nhc_reuses_only_compatible_thermostat_state(self, mock_state):
        """Catch reinitializing or accepting a chain with stale spin DOF."""
        mock_state.register_extension(
            CanonicalSpinExtension(cp.ones((3, 3)), inertias=1.0)
        )
        conditions = resolved_conditions()
        op = TSPINNoseHooverChainThermostatOp(0.1, tchain=3)
        op.extend_state(mock_state, conditions)
        original = mock_state.tspin_nh_thermostat

        op.extend_state(mock_state, conditions)

        assert mock_state.tspin_nh_thermostat is original
        original.spin_dof = 6
        with pytest.raises(ValueError, match="does not match"):
            op.extend_state(mock_state, conditions)

    @pytest.mark.parametrize(
        "target_temp",
        [None, 0.0, -1.0, cp.nan, cp.inf, "300", True],
    )
    def test_tspin_nhc_rejects_invalid_target_temperature(
        self,
        mock_state,
        target_temp,
    ):
        """Catch invalid temperatures creating singular spin chain masses."""
        mock_state.register_extension(
            CanonicalSpinExtension(cp.ones((3, 3)), inertias=1.0)
        )

        with pytest.raises((TypeError, ValueError), match="target_temp"):
            TSPINNoseHooverChainThermostatOp(0.1).extend_state(
                mock_state,
                resolved_conditions(temp=target_temp),
            )

    @pytest.mark.parametrize("domain", ["atomic", "spin"])
    @pytest.mark.parametrize(
        "corrupt",
        [
            lambda thermostat: setattr(thermostat, "Q", None),
            lambda thermostat: setattr(thermostat, "eta", thermostat.eta[:-1]),
            lambda thermostat: thermostat.p_eta.__setitem__(0, cp.nan),
            lambda thermostat: thermostat.Q.__setitem__(0, thermostat.Q[0] * 2),
            lambda thermostat: thermostat.p_eta.__setitem__(-1, 0.1),
            lambda thermostat: setattr(
                thermostat,
                "eta",
                thermostat.eta.astype(complex),
            ),
            lambda thermostat: setattr(
                thermostat,
                "eta",
                thermostat.eta.astype(int),
            ),
            lambda thermostat: setattr(
                thermostat,
                "p_eta",
                thermostat.p_eta.astype(bool),
            ),
        ],
    )
    def test_nhc_rejects_malformed_compatible_chain_arrays(
        self,
        mock_state,
        domain,
        corrupt,
    ):
        """Catch metadata-compatible restart state with invalid chain arrays."""
        conditions = resolved_conditions()
        if domain == "spin":
            mock_state.register_extension(
                CanonicalSpinExtension(cp.ones((3, 3)), inertias=1.0)
            )
            op = TSPINNoseHooverChainThermostatOp(0.1)
            descriptor = "tspin_nh_thermostat"
        else:
            op = NoseHooverChainThermostatOp(0.1)
            descriptor = "nh_thermostat"
        op.extend_state(mock_state, conditions)
        thermostat = mock_state.get_extension(descriptor, required=True)
        corrupt(thermostat)

        with pytest.raises((TypeError, ValueError), match="chain|mass|dummy"):
            op.extend_state(mock_state, conditions)

    def test_nhc_apply_rejects_structurally_invalid_chain_arrays(
        self,
        mock_state,
    ):
        """Catch unsafe chain storage without scanning device contents."""
        conditions = resolved_conditions()
        mock_state.register_extension(
            CanonicalSpinExtension(cp.ones((3, 3)), inertias=1.0)
        )
        op = TSPINNoseHooverChainThermostatOp(0.1)
        op.extend_state(mock_state, conditions)
        mock_state.tspin_nh_thermostat.p_eta = (
            mock_state.tspin_nh_thermostat.p_eta[:-1]
        )

        with pytest.raises(ValueError, match="shape"):
            op.apply(mock_state, conditions, 0.001)

    @pytest.mark.parametrize("domain", ["atomic", "spin"])
    def test_nhc_apply_skips_full_restart_array_validation(
        self,
        mock_state,
        monkeypatch,
        domain,
    ):
        """Catch device-content scans returning to the integration hot path."""
        conditions = resolved_conditions()
        if domain == "spin":
            mock_state.register_extension(
                CanonicalSpinExtension(cp.ones((3, 3)), inertias=1.0)
            )
            op = TSPINNoseHooverChainThermostatOp(0.1)
        else:
            op = NoseHooverChainThermostatOp(0.1)
        op.extend_state(mock_state, conditions)

        def reject_full_validation(*args, **kwargs):
            raise AssertionError("apply repeated full restart validation")

        monkeypatch.setattr(
            op,
            "_validate_chain_state",
            reject_full_validation,
        )

        op.apply(mock_state, conditions, 0.001)

    def test_tspin_nhc_apply_skips_full_phase_space_validation(
        self,
        mock_state,
        monkeypatch,
    ):
        """Catch full canonical-array scans returning to each half-step."""
        spin = CanonicalSpinExtension(cp.ones((3, 3)), inertias=1.0)
        mock_state.register_extension(spin)
        conditions = resolved_conditions()
        op = TSPINNoseHooverChainThermostatOp(0.1)
        op.extend_state(mock_state, conditions)

        def reject_full_validation(*args, **kwargs):
            raise AssertionError("apply repeated full domain validation")

        monkeypatch.setattr(
            spin,
            "validate_atom_count",
            reject_full_validation,
        )

        op.apply(mock_state, conditions, 0.001)

    def test_tspin_nhc_apply_resolves_degrees_of_freedom_once(
        self,
        mock_state,
        monkeypatch,
    ):
        """Catch repeated spin-DOF lookup inside the chain recurrence."""
        mock_state.register_extension(
            CanonicalSpinExtension(cp.ones((3, 3)), inertias=1.0)
        )
        conditions = resolved_conditions()
        op = TSPINNoseHooverChainThermostatOp(0.1)
        op.extend_state(mock_state, conditions)
        original = op._degrees_of_freedom
        calls = 0

        def count_dof_reads(state, context):
            nonlocal calls
            calls += 1
            return original(state, context)

        monkeypatch.setattr(op, "_degrees_of_freedom", count_dof_reads)

        op.apply(mock_state, conditions, 0.001)

        assert calls == 1

    @pytest.mark.parametrize(
        "spin",
        [
            SpinExtension(cp.ones((3, 3))),
            CanonicalSpinExtension(
                cp.zeros((3, 3)),
                inertias=1.0,
                active_mask=cp.asarray([False, False, False]),
            ),
        ],
    )
    def test_tspin_nhc_requires_active_canonical_phase_space(
        self,
        mock_state,
        spin,
    ):
        """Catch legacy or zero-DOF spin state reaching thermostat math."""
        mock_state.register_extension(spin)

        with pytest.raises((TypeError, ValueError), match="active|Canonical"):
            TSPINNoseHooverChainThermostatOp(0.1).extend_state(
                mock_state,
                resolved_conditions(),
            )

    def test_barostat_extension_uses_active_component_masses(self, mock_state):
        config = BarostatConfig(
            components=("x", "y"),
            couple="xy",
            p_tau={"x": 2.0, "y": 2.0},
        )
        conditions = resolved_conditions(stress={"x": 0.0, "y": 0.0})

        MTTKNPTBarostatOp(config).extend_state(mock_state, conditions)

        extension = mock_state.get_extension("mttk_barostat", required=True)
        kT = Constants.kB * 300.0
        assert extension.components == ("x", "y")
        assert extension.pressure_dof == 1
        assert cp.allclose(
            extension.W,
            cp.full(2, (mock_state.n_global + 1) * kT * 4.0),
        )
        assert float(extension.R[0]) == pytest.approx(kT * 4.0)

    def test_barostat_chain_mass_uses_fastest_active_damping(self, mock_state):
        config = BarostatConfig(
            components=("x", "z"),
            couple="none",
            p_tau={"x": 2.0, "z": 0.5},
        )
        conditions = resolved_conditions(stress={"x": 0.0, "z": 0.0})

        MTTKNPTBarostatOp(config).extend_state(mock_state, conditions)

        extension = mock_state.get_extension("mttk_barostat", required=True)
        assert float(extension.R[0]) == pytest.approx(
            Constants.kB * 300.0 * 0.5**2
        )

    def test_atomic_thermostat_dof_accounts_for_constraints(self, mock_state):
        conditions = resolved_conditions(
            constraints=(RemoveCOMMomentum(),),
        )

        NoseHooverChainThermostatOp(0.1).extend_state(mock_state, conditions)

        extension = mock_state.get_extension("nh_thermostat", required=True)
        assert float(extension.Q[0]) == pytest.approx(
            (3 * mock_state.n_global - 3)
            * Constants.kB
            * 300.0
            * 0.1**2
        )

    def test_existing_thermostat_extension_can_be_reused_for_same_configuration(
        self,
        mock_state,
    ):
        conditions = resolved_conditions()
        op = NoseHooverChainThermostatOp(0.1, tchain=3)

        op.extend_state(mock_state, conditions)
        extension = mock_state.get_extension("nh_thermostat", required=True)
        op.extend_state(mock_state, conditions)

        assert mock_state.get_extension("nh_thermostat", required=True) is extension

    @pytest.mark.parametrize(
        "second_op,second_conditions",
        [
            (NoseHooverChainThermostatOp(0.2, tchain=3), resolved_conditions()),
            (NoseHooverChainThermostatOp(0.1, tchain=4), resolved_conditions()),
            (NoseHooverChainThermostatOp(0.1, tchain=3), resolved_conditions(temp=500.0)),
            (
                NoseHooverChainThermostatOp(0.1, tchain=3),
                resolved_conditions(constraints=(RemoveCOMMomentum(),)),
            ),
        ],
    )
    def test_existing_thermostat_extension_must_match_configuration(
        self,
        mock_state,
        second_op,
        second_conditions,
    ):
        NoseHooverChainThermostatOp(0.1, tchain=3).extend_state(
            mock_state,
            resolved_conditions(),
        )

        with pytest.raises(ValueError, match="thermostat extension"):
            second_op.extend_state(mock_state, second_conditions)

    @pytest.mark.parametrize(
        "second",
        [
            BarostatConfig(("x", "y"), "none", p_tau=1.0),
            BarostatConfig(("x",), "none", p_tau=2.0),
        ],
    )
    def test_existing_barostat_extension_must_match_configuration(
        self,
        mock_state,
        second,
    ):
        first = BarostatConfig(("x",), "none", p_tau=1.0)
        MTTKNPTBarostatOp(first).extend_state(
            mock_state,
            resolved_conditions(stress={"x": 0.0}),
        )

        with pytest.raises(ValueError, match="does not match"):
            MTTKNPTBarostatOp(second).extend_state(
                mock_state,
                resolved_conditions(
                    stress={name: 0.0 for name in second.components}
                ),
            )


class TestDirectionalNptOperators:
    def test_x_only_box_update_keeps_y_and_z_columns_fixed(self, mock_state):
        config = BarostatConfig(("x",), "none", p_tau=1.0)
        conditions = resolved_conditions(stress={"x": 0.0})
        extension = extend_barostat(mock_state, conditions, config)
        extension.box_p[0] = 0.25 * extension.W[0]
        before = mock_state.box.copy()

        BoxOp(config).apply(mock_state, conditions, dt=0.1)

        assert not cp.array_equal(mock_state.box[:, 0], before[:, 0])
        assert cp.array_equal(mock_state.box[:, 1:], before[:, 1:])

    def test_xy_coupling_uses_average_drive_and_ignores_z(self, mock_state):
        config = BarostatConfig(("x", "y"), "xy", p_tau=1.0)
        conditions = resolved_conditions(stress={"x": 0.0, "y": 0.0})
        extension = extend_barostat(mock_state, conditions, config)
        evaluator = force_evaluator(
            FixedVirialModel(cp.diag(cp.asarray([6.0, 2.0, 99.0])))
        )

        BoxMomentumOp(evaluator, config).apply(
            mock_state,
            conditions,
            dt=0.01,
        )

        assert float(extension.box_p[0]) == pytest.approx(0.04)
        assert float(extension.box_p[1]) == pytest.approx(0.04)

    def test_partial_normal_control_uses_active_mtk_count(self, mock_state):
        config = BarostatConfig(("x", "y"), "none", p_tau=1.0)
        conditions = resolved_conditions(stress={"x": 0.0, "y": 0.0})
        extension = extend_barostat(mock_state, conditions, config)
        mock_state.local.p[:] = 0.0
        mock_state.local.p[0] = cp.asarray([1.0, 2.0, 3.0])
        kinetic = mock_state.kinetic_virial.copy()
        correction = (
            kinetic[0, 0] + kinetic[1, 1]
        ) / (2 * mock_state.n_global)
        evaluator = force_evaluator(FixedVirialModel(cp.zeros((3, 3))))

        BoxMomentumOp(evaluator, config).apply(
            mock_state,
            conditions,
            dt=0.01,
        )

        assert float(extension.box_p[0]) == pytest.approx(
            float(0.01 * (kinetic[0, 0] + correction))
        )
        assert float(extension.box_p[1]) == pytest.approx(
            float(0.01 * (kinetic[1, 1] + correction))
        )

    def test_box_momentum_uses_static_external_work_gradient(self, mock_state):
        config = BarostatConfig(("x", "y"), "none", p_tau=1.0)
        conditions = resolved_conditions(stress={"x": 1.0, "y": -0.5})
        extension = extend_barostat(mock_state, conditions, config)
        mock_state.local.p[:] = 0.0
        mock_state.box[0, 0] = 11.0
        evaluator = force_evaluator(FixedVirialModel(cp.zeros((3, 3))))

        BoxMomentumOp(evaluator, config).apply(
            mock_state,
            conditions,
            dt=0.01,
        )

        assert float(extension.box_p[0]) == pytest.approx(-11.825)
        assert float(extension.box_p[1]) == pytest.approx(4.75)

    def test_xy_shear_changes_shape_without_changing_volume(self, mock_state):
        config = BarostatConfig(("xy",), "none", p_tau=1.0)
        conditions = resolved_conditions(stress={"xy": 0.0})
        extension = extend_barostat(mock_state, conditions, config)
        extension.box_p[0] = 0.1 * extension.W[0]
        volume_before = float(mock_state.volume)

        BoxOp(config).apply(mock_state, conditions, dt=1e-3)

        assert float(mock_state.box[0, 1]) != 0.0
        assert float(mock_state.volume) == pytest.approx(
            volume_before,
            rel=1e-10,
        )


class TestOperatorMetadata:
    """Test operator metadata aggregation and validation.
    测试操作符元数据聚合和验证。
    """

    @pytest.mark.parametrize("order", ["unknown", "unknown-known", "known-unknown"])
    def test_unknown_member_keeps_aggregate_writes_unknown(self, order):
        class Shift(Operator):
            reads = ("atom.position",)
            modifies = None

            def apply(self, state, context, dt):
                state.local.r[:, 0] += 0.01

        operators = {"known": PositionOp(), "unknown": Shift()}
        ensemble = Ensemble()
        ensemble.op_list = [(operators[key], 1.) for key in order.split("-")]
        assert ensemble.modifies is None
        expected = ("atom.position",) if order == "unknown" else PositionOp.reads
        assert ensemble.reads == expected

    def test_explicit_empty_writes_and_unknown_reads_are_independent(self):
        class Snapshot(Operator):
            modifies = ()

            def apply(self, state, context, dt):
                self.frame = state.copy()

        ensemble = Ensemble()
        ensemble.op_list = [(Snapshot(), 1.)]
        assert ensemble.modifies == ()
        assert ensemble.reads is None

    def test_aggregate_deduplicates_field_spellings_in_operator_order(self):
        class Shift(Operator):
            reads = ("local.r",)
            modifies = ("local.r",)

            def apply(self, state, context, dt):
                state.local.r[:, 0] += 0.01

        ensemble = Ensemble()
        kick = MomentumOp(force_evaluator(MockForceModel()))
        ensemble.op_list = [(Shift(), .5), (kick, 1.), (PositionOp(), .5), (kick, 1.)]
        assert ensemble.modifies == ("atom.position", "atom.momentum")
        assert ensemble.reads == ("atom.position", "atom.momentum", "atom.mass")

    def test_velocity_verlet_metadata(self):
        """Velocity Verlet declares force needs and modified coordinates.
        Velocity Verlet 声明力需求和修改的坐标。
        """
        ensemble = VelocityVerlet(force_evaluator(MockForceModel()))

        assert ensemble.required_properties == (FORCES,)
        assert ensemble.required_extensions == ()
        assert ensemble.modifies == ("atom.momentum", "atom.position")
        assert ensemble.reads == ("atom.momentum", "atom.position", "atom.mass")
        # The kick requests forces through its evaluator. Its direct State
        # input is the current momentum, independent of the model's inputs.
        assert ensemble.op_list[0][0].reads == ("atom.momentum",)

    def test_npt_metadata_aggregates_unique_requirements(self):
        """MTTK-NPT metadata deduplicates properties and extensions.
        MTTK-NPT 元数据去重 property 和 extension 需求。
        """
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig.iso(1.0),
            force_evaluator=force_evaluator(MockForceModel()),
        )

        assert ensemble.required_properties == (VIRIAL, FORCES)
        assert ensemble.required_extensions == ("mttk_barostat", "nh_thermostat")
        assert ensemble.modifies == (
            "mttk_barostat",
            "atom.momentum",
            "nh_thermostat",
            "mttk_barostat.box_p",
            "atom.position",
            "system.cell",
        )
        assert ensemble.reads == (
            "mttk_barostat", "atom.momentum", "atom.mass", "system.atom_count",
            "nh_thermostat", "system.cell", "atom.position",
        )

    def test_spin_metadata_requires_spin_extension(self):
        """Spin LLG declares spin torque and spin extension requirements.
        Spin LLG 声明自旋力矩和 spin extension 需求。
        """
        ensemble = SpinLLG(force_evaluator(MockForceModel()))

        assert ensemble.required_properties == (SPIN_TORQUES,)
        assert ensemble.required_extensions == ("spin",)
        assert ensemble.modifies == ("spin.vector",)
        assert ensemble.reads == ("spin.vector", "spin.inv_magnitude")

    def test_pimd_centroid_and_cell_effects(self):
        from pydyn.dynamics import BeadForceEvaluator, PIMDNVE, PIMDMTKNPT
        from pydyn.forces import EMTForceModel

        def beads():
            return BeadForceEvaluator(force_evaluator(EMTForceModel()), (FORCES, POTENTIAL_ENERGY, VIRIAL))

        fixed = PIMDNVE(beads())
        assert fixed.reads == ("ring_polymer", "atom.position", "atom.momentum", "atom.mass")
        assert fixed.modifies == ("atom.momentum", "ring_polymer", "atom.position")
        pressure = PIMDMTKNPT(beads(), BarostatConfig.iso(1.0))
        assert pressure.reads == (
            "mttk_barostat", "ring_polymer", "atom.mass", "system.cell", "system.atom_count",
        )
        assert pressure.modifies == (
            "mttk_barostat", "mttk_barostat.box_p", "atom.momentum", "ring_polymer",
            "atom.position", "system.cell",
        )

    def test_validate_state_reports_missing_extensions(self, mock_state):
        """State validation reports missing operator extensions.
        state 验证会报告缺失的操作符 extension。
        """
        ensemble = SpinLLG(force_evaluator(MockForceModel()))

        with pytest.raises(ValueError, match="Missing required state extensions"):
            ensemble.validate_state(mock_state)


class TestVelocityVerletStructure:
    """Test Velocity Verlet ensemble structure.
    测试 Velocity Verlet 系综结构。
    """

    def test_op_list_structure(self):
        """Test that op_list has correct structure.
        测试 op_list 具有正确的结构。

        Should be: [(MomentumOp, 0.5), (PositionOp, 1.0), (MomentumOp, 0.5)]
        / 应该是：[(MomentumOp, 0.5), (PositionOp, 1.0), (MomentumOp, 0.5)]
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        assert hasattr(ensemble, 'op_list')
        assert len(ensemble.op_list) == 3

        # Check structure: (operator, timestep_fraction) tuples
        # 检查结构：(operator, timestep_fraction) 元组
        for item in ensemble.op_list:
            assert isinstance(item, tuple)
            assert len(item) == 2

    def test_op_list_operators(self):
        """Test that op_list contains correct operator types.
        测试 op_list 包含正确的操作符类型。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        op0, ts0 = ensemble.op_list[0]
        op1, ts1 = ensemble.op_list[1]
        op2, ts2 = ensemble.op_list[2]

        assert isinstance(op0, MomentumOp)
        assert isinstance(op1, PositionOp)
        assert isinstance(op2, MomentumOp)

    def test_op_list_timesteps(self):
        """Test that op_list has correct timestep fractions.
        测试 op_list 具有正确的时间步分数。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        timesteps = [ts for _, ts in ensemble.op_list]
        expected = [0.5, 1.0, 0.5]

        assert timesteps == expected

    def test_force_evaluator_stored(self):
        """Test that force evaluator is accessible in operators.
        测试力评估器在操作符中是可访问的。
        """
        force_model = MockForceModel()
        evaluator = force_evaluator(force_model)
        ensemble = VelocityVerlet(evaluator)

        momentum_ops = [op for op, _ in ensemble.op_list if isinstance(op, MomentumOp)]
        assert len(momentum_ops) == 2

        for op in momentum_ops:
            assert op.force_evaluator is evaluator


class TestEnsembleStep:
    """Test ensemble stepping.
    测试系综步进。
    """

    def test_step_runs_without_error(self, mock_state, mock_context):
        """Test that step() runs without raising exceptions.
        测试 step() 运行不会抛出异常。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        # Should not raise
        # 不应该抛出
        ensemble.step(mock_state, mock_context, dt=0.001)

    def test_step_with_no_constraints(self, mock_state, mock_context):
        """Test step with empty constraint list.
        测试没有约束列表的步。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        array_module = cp
        r_before = mock_state.local.r.copy()

        ensemble.step(mock_state, mock_context, dt=0.001)

        # Position should have changed (at least first position update)
        # 位置应该改变（至少第一次位置更新）
        assert not array_module.allclose(mock_state.local.r, r_before, atol=1e-10)

    def test_step_modifies_state(self, mock_state_with_momentum, mock_context):
        """Test that step modifies state.
        测试步修改状态。
        """
        state = mock_state_with_momentum
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        array_module = cp
        p_before = state.local.p.copy()

        ensemble.step(state, mock_context, dt=0.001)

        # Momentum should have changed due to forces
        # 动量应该因为力而改变
        assert not array_module.allclose(state.local.p, p_before, atol=1e-10)

    def test_step_respects_constraints(self, mock_state, mock_context):
        """Test that constraints are applied after step.
        测试约束在步之后应用。
        """
        from pydyn.constraints import RemoveCOMMomentum

        state = mock_state
        context = SimulationContext(
            target_temp=300.0,
            constraints=[RemoveCOMMomentum()]
        )

        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        # Apply initial momentum
        # 应用初始动量
        array_module = cp
        state.local.p[:] = array_module.array([
            [0.1, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ], dtype=float)

        ensemble.step(state, context, dt=0.001)

        # After step with RemoveCOMMomentum constraint, total momentum should be zero
        # 应用 RemoveCOMMomentum 约束的步后，总动量应该为零
        total_p = array_module.sum(state.local.p, axis=0)
        assert array_module.allclose(total_p, array_module.zeros(3), atol=1e-10)


class TestNVTNoseHoover:
    """Test Nose-Hoover NVT integration.
    测试 Nose-Hoover NVT 积分。
    """

    def test_step_runs_after_thermostat_extension(self, mock_state_with_momentum, mock_context):
        """Test that NVT-NHC can step after registering thermostat variables.
        测试注册恒温器变量后 NVT-NHC 可以步进。
        """
        state = mock_state_with_momentum
        force_model = MockForceModel()
        ensemble = NVTNoseHoover(t_tau=0.1, force_evaluator=force_evaluator(force_model))

        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(state, mock_context)

        assert state.has_extension("nh_thermostat")
        ensemble.step(state, mock_context, dt=0.001)

    def test_conserved_energy_uses_registered_thermostat(self, mock_state_with_momentum, mock_context):
        """Test that NVT-NHC conserved energy reads registered thermostat state.
        测试 NVT-NHC 守恒能量读取已注册的恒温器状态。
        """
        state = mock_state_with_momentum
        force_model = MockForceModel()
        ensemble = NVTNoseHoover(t_tau=0.1, force_evaluator=force_evaluator(force_model))

        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(state, mock_context)

        assert bool(cp.isfinite(ensemble.get_conserved_energy(state, mock_context)))

    def test_conserved_energy_uses_particle_dof_after_constraints(
        self,
        mock_state,
    ):
        context = resolved_conditions(
            constraints=(RemoveCOMMomentum(),),
        )
        ensemble = NVTNoseHoover(
            t_tau=0.1,
            force_evaluator=force_evaluator(MockForceModel()),
        )
        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(mock_state, context)
        thermostat = mock_state.get_extension("nh_thermostat", required=True)
        thermostat.eta[:] = 0.0
        thermostat.eta[0] = 1.0
        thermostat.p_eta[:] = 0.0

        energy = ensemble.get_conserved_energy(mock_state, context)

        expected = (3 * mock_state.n_global - 3) * Constants.kB * 300.0
        assert energy == pytest.approx(expected)


class TestSpinNVTNoseHoover:
    def test_uses_symmetric_spin_lattice_splitting(self):
        module = importlib.import_module("pydyn.dynamics.ensembles.spin_nvt")
        ensemble = module.SpinNVTNoseHoover(
            t_tau=0.1,
            force_evaluator=force_evaluator(CoupledSpinLatticeModel()),
        )

        assert [
            (type(operator), fraction)
            for operator, fraction in ensemble.op_list
        ] == [
            (NoseHooverChainThermostatOp, 0.5),
            (MomentumOp, 0.5),
            (SIBSpinOp, 0.5),
            (PositionOp, 1.0),
            (SIBSpinOp, 0.5),
            (MomentumOp, 0.5),
            (NoseHooverChainThermostatOp, 0.5),
        ]

    def test_declares_coupled_force_and_state_requirements(self):
        module = importlib.import_module("pydyn.dynamics.ensembles.spin_nvt")
        ensemble = module.SpinNVTNoseHoover(
            t_tau=0.1,
            force_evaluator=force_evaluator(CoupledSpinLatticeModel()),
        )

        assert ensemble.required_properties == (FORCES, SPIN_TORQUES)
        assert ensemble.required_extensions == ("nh_thermostat", "spin")
        assert set(ensemble.modifies) == {
            "atom.position", "atom.momentum", "spin.vector", "nh_thermostat",
        }

    def test_step_advances_atomic_and_spin_degrees_of_freedom(
        self,
        mock_state_with_momentum,
        mock_context,
    ):
        module = importlib.import_module("pydyn.dynamics.ensembles.spin_nvt")
        state = mock_state_with_momentum
        state.register_extension(
            SpinExtension(cp.tile(cp.asarray([1.0, 0.0, 0.0]), (state.local.n_owned, 1)))
        )
        ensemble = module.SpinNVTNoseHoover(
            t_tau=0.1,
            alpha_t=0.0,
            force_evaluator=force_evaluator(CoupledSpinLatticeModel()),
        )
        sim = Simulation(
            state=state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
        )
        r_before = state.local.r.copy()
        p_before = state.local.p.copy()
        spin_before = state.spin.vector.copy()

        sim.step()

        assert state.has_extension("nh_thermostat")
        assert not cp.allclose(state.local.r, r_before)
        assert not cp.allclose(state.local.p, p_before)
        assert not cp.allclose(state.spin.vector, spin_before)
        assert cp.allclose(cp.linalg.norm(state.spin.vector, axis=1), 1.0)


class TestMTTKNPT:
    """Test MTTK NPT integration.
    测试 MTTK NPT 积分。
    """

    def test_step_runs_after_thermostat_and_barostat_extension(
        self, mock_state_with_momentum
    ):
        """Test that MTTK-NPT can step after registering extension variables.
        测试注册扩展变量后 MTTK-NPT 可以步进。
        """
        state = mock_state_with_momentum
        context = resolved_conditions(
            stress={"x": 0.0, "y": 0.0, "z": 0.0}
        )
        force_model = MockForceModel()
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig.iso(1.0),
            force_evaluator=force_evaluator(force_model),
        )

        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(state, context)

        assert state.has_extension("nh_thermostat")
        assert state.has_extension("mttk_barostat")
        ensemble.step(state, context, dt=0.001)

    def test_conserved_energy_uses_registered_extensions(
        self, mock_state_with_momentum
    ):
        """Test that MTTK-NPT conserved energy reads registered extensions.
        测试 MTTK-NPT 守恒能量读取已注册的扩展。
        """
        state = mock_state_with_momentum
        context = resolved_conditions(
            stress={"x": 0.0, "y": 0.0, "z": 0.0}
        )
        force_model = MockForceModel()
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig.iso(1.0),
            force_evaluator=force_evaluator(force_model),
        )

        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(state, context)

        assert bool(cp.isfinite(ensemble.get_conserved_energy(state, context)))

    def test_conserved_energy_available_for_static_xy_nonhydrostatic(
        self,
        mock_state_with_momentum,
    ):
        context = resolved_conditions(stress={"x": 1.0, "y": -0.5})
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig(("x", "y"), "none", 1.0),
            force_evaluator=force_evaluator(MockForceModel()),
        )
        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(mock_state_with_momentum, context)

        energy = ensemble.get_conserved_energy(mock_state_with_momentum, context)

        assert energy is not None
        assert bool(cp.isfinite(energy))

    def test_conserved_energy_is_unavailable_for_scheduled_pressure(
        self,
        mock_state_with_momentum,
    ):
        ramp = LinearRamp(0.0, 1.0, 0.0, 1.0)
        context = SimulationContext(
            target_temp=300.0,
            target_stress=TargetStress(
                {"x": ramp, "y": ramp, "z": ramp},
                unit="GPa",
            ),
        ).resolve(step=0, time=0.0)
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig.iso(1.0),
            force_evaluator=force_evaluator(MockForceModel()),
        )
        for op, _ in ensemble.op_list:
            if hasattr(op, "extend_state"):
                op.extend_state(mock_state_with_momentum, context)

        assert (
            ensemble.get_conserved_energy(mock_state_with_momentum, context)
            is None
        )

    def test_get_stress_reports_full_tensor_in_requested_unit(self, mock_state):
        mock_state.local.p[:] = 0.0
        virial = cp.diag(cp.asarray([1.0, 2.0, 3.0]))
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig.iso(1.0),
            force_evaluator=force_evaluator(FixedVirialModel(virial)),
        )
        context = resolved_conditions(
            stress={"x": 0.0, "y": 0.0, "z": 0.0}
        )

        stress = ensemble.get_stress(mock_state, context, unit="GPa")

        factor = pressure_from_eVA3(1.0, "GPa")
        expected = virial / mock_state.volume * factor
        assert cp.allclose(stress, expected)
        assert ensemble.get_pressure(mock_state, context) == pytest.approx(
            float(cp.trace(expected) / 3)
        )


class TestSpinMTTKNPT:
    def test_get_stress_uses_same_tensor_convention_as_atomic_npt(
        self,
        mock_state,
    ):
        mock_state.local.p[:] = 0.0
        virial = cp.diag(cp.asarray([3.0, 2.0, 1.0]))
        ensemble = SpinMTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig(("x", "y"), "xy", 1.0),
            force_evaluator=force_evaluator(FixedVirialModel(virial)),
        )
        context = resolved_conditions(stress={"x": 0.0, "y": 0.0})

        stress = ensemble.get_stress(mock_state, context, unit="GPa")

        expected = (
            virial
            / mock_state.volume
            * pressure_from_eVA3(1.0, "GPa")
        )
        assert cp.allclose(stress, expected)


class TestPositionOperator:
    """Test PositionOp operator.
    测试 PositionOp 操作符。
    """

    def test_position_update(self, mock_state_with_momentum):
        """Test that position is updated correctly.
        测试位置正确更新。

        r' = r + dt * (p / m)
        / r' = r + dt * (p / m)
        """
        state = mock_state_with_momentum
        array_module = cp

        r_before = state.local.r.copy()
        p = state.local.p
        m = state.local.m

        op = PositionOp()
        op.apply(state, None, dt=0.001)

        # Check first position update: r' = r + dt * p / m
        # 检查第一个位置更新：r' = r + dt * p / m
        expected_r = r_before + 0.001 * p / m[:, None]
        assert array_module.allclose(state.local.r, expected_r, atol=1e-10)

    def test_position_zero_momentum(self, mock_state):
        """Test that zero momentum gives no position change.
        测试零动量不改变位置。
        """
        state = mock_state
        array_module = cp

        r_before = state.local.r.copy()

        op = PositionOp()
        op.apply(state, None, dt=0.001)

        # Position should be unchanged
        # 位置应该不变
        assert array_module.allclose(state.local.r, r_before)


class TestMomentumOperator:
    """Test MomentumOp operator.
    测试 MomentumOp 操作符。
    """

    def test_momentum_update(self, mock_state):
        """Test that momentum is updated from forces.
        测试动量从力更新。

        p' = p + dt * F * e_to_mv2
        / p' = p + dt * F * e_to_mv2
        """
        from pydyn.constants import Constants

        state = mock_state
        array_module = cp

        # Set specific initial momentum
        # 设置特定的初始动量
        state.local.p[:] = array_module.array([
            [0.01, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ], dtype=float)

        p_before = state.local.p.copy()

        force_model = MockForceModel()
        op = MomentumOp(force_evaluator(force_model))

        dt = 0.001
        op.apply(state, None, dt=dt)

        # Forces from MockForceModel are 0.001 N everywhere
        # 来自 MockForceModel 的力在各处都是 0.001 N
        # p' = p + dt * F * e_to_mv2
        expected_dp = dt * 0.001 * Constants.e_to_mv2
        expected_p = p_before + expected_dp

        assert array_module.allclose(state.local.p, expected_p, atol=1e-10)

    def test_momentum_zero_force(self, mock_state):
        """Test that zero force gives no momentum change.
        测试零力不改变动量。
        """
        class ZeroForceModel(ForceModel):
            def compute(self, state, context, properties=None):
                array_module = cp
                self.results[FORCES] = array_module.zeros_like(state.local.r)
                self.state = state.copy()

        state = mock_state
        array_module = cp

        state.local.p[:] = array_module.array([
            [0.01, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ], dtype=float)

        p_before = state.local.p.copy()

        force_model = ZeroForceModel()
        op = MomentumOp(force_evaluator(force_model))
        op.apply(state, None, dt=0.001)

        # Momentum should be unchanged
        # 动量应该不变
        assert array_module.allclose(state.local.p, p_before)


class TestEnsembleConservedEnergy:
    """Test ensemble conserved energy methods.
    测试系综守恒能量方法。
    """

    def test_get_conserved_energy_default_none(self):
        """Test that default ensemble returns None for conserved energy.
        测试默认系综对守恒能量返回 None。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        energy = ensemble.get_conserved_energy(None, None)
        assert energy is None

    def test_get_pressure_default_none(self):
        """Test that default ensemble returns None for pressure.
        测试默认系综对压力返回 None。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        pressure = ensemble.get_pressure(None, None)
        assert pressure is None
