"""Tests for the BZP isothermal-isobaric operators and ensemble.
BZP 等温等压算子与系综的测试。

The conventions under test are the ones the design already fixes: the piston mass
``W = 3*N*tau_p^2*P*k_B*T_ref``, the ``/P`` form of the instantaneous enthalpy with
``ln V`` carrying no extra ``P``, and a scaling range of **centroid and cell only**
-- a quantum fluctuation is not tied to the cell.

被测约定正是设计已定的三条：活塞质量 ``W``、瞬时焓的整体 ``/P`` 形式（``ln V`` 不带额外
``P``）、以及**只缩质心与 cell** 的缩放范围——量子涨落不随盒子缩放。
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from pydyn.constants import Constants
from pydyn.context import SimulationContext, pressure_from_eVA3
from pydyn.dynamics.beadforce import BeadForceEvaluator
from pydyn.dynamics.driver import Simulation
from pydyn.dynamics.ensembles.pimd import (
    BZPCentroidCellOp,
    BZPBarostatOUOp,
    PIMDNPT,
    PIMDNVT,
)
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension, State, use_backend

from tests.test_pimd_ops import (
    HarmonicProvider,
    MASSES,
    N_ATOMS,
    _context,
    _make_system,
)


def _npt_state(P=2, seed=3, amplitude=0.05):
    state, extension = _make_system(P, amplitude=amplitude, seed=seed)
    return state, extension


class TestPistonMass:
    """``W = 3*N*tau_p^2*P*k_B*T_ref`` in ``amu*Angstrom^2``."""

    def test_matches_the_design_formula(self):
        P, tau_p, temperature = 4, 0.5, 300.0
        state, extension = _npt_state(P)
        extension.T_ref = temperature
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNPT(evaluator, tau_p=tau_p)
        ensemble.prepare_barostat(state, _context(temperature))

        expected = (
            3.0 * N_ATOMS * tau_p**2 * P * Constants.kB * temperature
            * Constants.e_to_mv2
        )
        assert math.isclose(ensemble.barostat.mass, expected, rel_tol=1e-14)

    def test_uses_the_frozen_reference_temperature(self):
        """``W`` follows ``T_ref``, not a later ``target_temp``."""
        state, extension = _npt_state(2)
        extension.T_ref = 100.0
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNPT(evaluator, tau_p=0.5)
        ensemble.prepare_barostat(state, _context(300.0))
        cold = ensemble.barostat.mass
        ensemble.prepare_barostat(state, _context(600.0))
        assert ensemble.barostat.mass == cold


class TestCentroidCellScaling:
    """Only the centroid scales; the internal modes are carried across."""

    @pytest.mark.parametrize("P", [1, 2, 5])
    def test_internal_modes_are_preserved(self, P):
        state, extension = _npt_state(P)
        from pydyn.dynamics.ringpolymer import bead_to_mode, build_mode_matrix

        matrix = build_mode_matrix(P, xp=np)
        before = bead_to_mode(extension.bead_r, matrix)
        barostat = BZPBarostatOUOp(tau_p=0.5)
        barostat.mass = 1.0
        barostat.velocity = 0.3            # 0.3 /ps
        BZPCentroidCellOp(barostat).apply(state, _context(), 0.01)
        after = bead_to_mode(extension.bead_r, matrix)

        if P > 1:
            assert np.allclose(after[1:], before[1:], atol=1e-14)
        assert not np.allclose(after[0], before[0])

    def test_fractional_centroid_is_preserved(self):
        """With no momentum the scaling is a pure affine map."""
        state, extension = _npt_state(3)
        extension.bead_p[...] = 0.0
        extension.sync_from_beads(state)
        box_before = state.box.copy()
        centroid_before = state.r.copy()
        fractional = centroid_before @ np.linalg.inv(box_before)

        barostat = BZPBarostatOUOp(tau_p=0.5)
        barostat.mass = 1.0
        barostat.velocity = 0.2
        BZPCentroidCellOp(barostat).apply(state, _context(), 0.01)

        fractional_after = state.r @ np.linalg.inv(state.box)
        assert np.allclose(fractional_after, fractional, atol=1e-12)
        assert np.allclose(state.box, box_before * math.exp(0.2 * 0.01))

    def test_zero_rate_is_a_noop(self):
        state, extension = _npt_state(2)
        before = extension.bead_r.copy()
        box = state.box.copy()
        barostat = BZPBarostatOUOp(tau_p=0.5)
        barostat.mass = 1.0
        barostat.velocity = 0.0
        BZPCentroidCellOp(barostat).apply(state, _context(), 0.01)
        assert np.allclose(extension.bead_r, before)
        assert np.allclose(state.box, box)

    @pytest.mark.parametrize("rate", [0.0, 1e-12, -2e-12, 1e-320])
    def test_nearly_static_box_preserves_centroid_drift(self, rate):
        state, extension = _npt_state(2)
        extension.bead_r.fill(0.0)
        extension.bead_p[:] = state.m[None, :, None]
        extension.sync_from_beads(state)
        piston = BZPBarostatOUOp(tau_p=0.5)
        piston.velocity = rate
        dt = 5e-5
        BZPCentroidCellOp(piston).apply(state, _context(), dt)
        # At these strains the exact sinhc correction is below FP64 precision.
        np.testing.assert_allclose(extension.bead_r, dt, rtol=1e-15, atol=0.)

    def test_volume_follows_the_cell(self):
        state, extension = _npt_state(2)
        extension.bead_p[...] = 0.0
        extension.sync_from_beads(state)
        barostat = BZPBarostatOUOp(tau_p=0.5)
        barostat.mass = 1.0
        barostat.velocity = 0.1
        BZPCentroidCellOp(barostat).apply(state, _context(), 0.01)
        assert math.isclose(
            float(state.volume), abs(float(np.linalg.det(state.box))), rel_tol=1e-12
        )


class TestExtendedEnthalpy:
    """``H = H_R/P + ½Wv²/P + p_ext V − k_B T ln V``."""

    def test_components_are_the_documented_ones(self):
        P = 2
        state, extension = _npt_state(P)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNPT(evaluator, pressure=0.0, tau_p=0.5)
        context = _context(300.0)
        ensemble.prepare_barostat(state, context)
        ensemble.barostat.velocity = 0.05

        internal = ensemble.get_ring_polymer_hamiltonian(state, context)
        expected = internal / P
        expected += 0.5 * ensemble.barostat.mass * 0.05**2 * Constants.mv2_to_e / P
        expected += 0.0 * state.volume
        expected -= Constants.kB * 300.0 * math.log(float(state.volume))
        assert math.isclose(
            ensemble.get_extended_enthalpy(state, context), expected, rel_tol=1e-13
        )

    def test_pressure_term_uses_the_external_pressure(self):
        state, extension = _npt_state(2)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        low = PIMDNPT(evaluator, pressure=0.0, tau_p=0.5)
        high = PIMDNPT(evaluator, pressure=1.0, tau_p=0.5)
        context = _context(300.0)
        low.prepare_barostat(state, context)
        high.prepare_barostat(state, context)
        gap = high.get_extended_enthalpy(state, context) - low.get_extended_enthalpy(
            state, context
        )
        expected = 1.0 / pressure_from_eVA3(1.0, "GPa") * float(state.volume)
        assert math.isclose(gap, expected, rel_tol=1e-12)


@pytest.mark.parametrize(
    "ensemble_type,diagnostic",
    [
        (PIMDNVT, "get_ring_polymer_hamiltonian"),
        (PIMDNPT, "get_extended_enthalpy"),
    ],
)
def test_stochastic_bath_reports_only_instantaneous_energy(ensemble_type, diagnostic):
    state, extension = _npt_state()
    evaluator = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
    ensemble = ensemble_type(evaluator, seed=7)
    context = SimulationContext(300.0).resolve(step=0, time=0.0)
    assert ensemble.get_conserved_energy(state, context) is None

    if isinstance(ensemble, PIMDNPT):
        ensemble.prepare_barostat(state, context)
    energy = getattr(ensemble, diagnostic)
    before = energy(state, context)
    positions = extension.bead_r.copy()

    ensemble.thermostat.apply(state, context, 0.001)

    np.testing.assert_array_equal(extension.bead_r, positions)
    assert energy(state, context) != pytest.approx(before, abs=1e-12)
    assert ensemble.get_conserved_energy(state, context) is None


class TestBZPPeriodicity:
    @staticmethod
    def _ensemble():
        return PIMDNPT(
            BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)),
            seed=7,
        )

    @pytest.mark.parametrize("entry", ["initialize", "step"])
    def test_simulation_rejects_open_axis_before_initializers(self, entry):
        class Initializer:
            def initialize(self, state, conditions):
                pytest.fail("an initializer ran for an unsupported periodicity")

        with use_backend("numpy"):
            state = State(
                r=np.zeros((2, 3)), p=np.zeros((2, 3)), m=np.ones(2),
                box=np.eye(3) * 8.0, pbc=np.array([True, True, False]),
            )
            extension = RingPolymerExtension(P=2, T_ref=300.0)
            state.register_extension(extension)
            sim = Simulation(
                state, SimulationContext(300.0), 0.0005, [Initializer()], self._ensemble()
            )

            with pytest.raises(ValueError, match="periodic boundaries on all three axes"):
                getattr(sim, entry)()

            assert extension.bead_r is None and extension.bead_p is None
            assert sim.ensemble.barostat.mass is None
            assert sim.step_count == 0

    @pytest.mark.parametrize("pbc", [(True, False, True), None])
    @pytest.mark.parametrize("prepared", [False, True])
    def test_direct_step_rejects_open_axis_before_writes(self, pbc, prepared):
        state, extension = _npt_state()
        ensemble = self._ensemble()
        context = SimulationContext(300.0).resolve(step=0, time=0.0)
        if prepared:
            ensemble.prepare_barostat(state, context)
        state.pbc = pbc
        mass = ensemble.barostat.mass
        arrays = (state.r, state.p, state.box, extension.bead_r, extension.bead_p)
        before = tuple(array.copy() for array in arrays)

        with pytest.raises(ValueError, match="periodic boundaries on all three axes"):
            ensemble.step(state, context, 0.0005)

        after = (state.r, state.p, state.box, extension.bead_r, extension.bead_p)
        for expected, actual in zip(before, after):
            np.testing.assert_array_equal(actual, expected)
        assert ensemble.barostat.mass == mass
        assert ensemble.thermostat.draws == ensemble.barostat.draws == 0

    def test_fully_periodic_skew_cell_is_supported(self):
        state, _ = _npt_state()
        state.box[1, 0] = 0.6
        ensemble = self._ensemble()
        context = SimulationContext(300.0).resolve(step=0, time=0.0)
        old_box = state.box.copy()

        ensemble.step(state, context, 0.0005)

        scale = state.box[0, 0] / old_box[0, 0]
        assert scale != 1.0
        np.testing.assert_allclose(state.box, old_box * scale, rtol=1e-14)


class TestNPHDrift:
    """Without thermostats the enthalpy must be conserved as dt -> 0."""

    @staticmethod
    def _nph_drift(steps: int, dt: float) -> float:
        from pydyn.dynamics.ensembles.pimd import (
            BeadKickOp,
            ModePropagationOp,
            BZPBarostatKickOp,
        )

        P = 2
        state, extension = _npt_state(P, seed=11)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNPT(evaluator, pressure=0.02, tau_p=0.5)
        context = _context(300.0)
        ensemble.prepare_barostat(state, context)

        piston_kick = BZPBarostatKickOp(0.02, ensemble.barostat)
        piston_kick.force_evaluator = evaluator
        affine = BZPCentroidCellOp(ensemble.barostat)
        kick = BeadKickOp(evaluator)
        propagate = ModePropagationOp()
        ensemble.op_list = [
            (piston_kick, 0.5), (kick, 0.5),
            (affine, 0.5), (propagate, 0.5),
            (affine, 0.5), (propagate, 0.5),
            (piston_kick, 0.5), (kick, 0.5),
        ]

        reference = ensemble.get_extended_enthalpy(state, context)
        worst = 0.0
        for _ in range(steps):
            ensemble.step(state, context, dt)
            worst = max(
                worst,
                abs(ensemble.get_extended_enthalpy(state, context) - reference),
            )
        return worst / max(abs(reference), 1e-12)

    def test_drift_is_small(self):
        assert self._nph_drift(200, 0.0005) < 5e-3

    def test_drift_grows_with_dt(self):
        assert self._nph_drift(200, 0.001) > self._nph_drift(200, 0.0005)


class _FreeProvider:
    """No physical force: the only restoring force is the ring spring.
    无物理力：唯一的回复力来自环弹簧。

    This is the right system for an NPT test because the potential does not depend
    on the volume, so the pressure comes purely from the kinetic term and has a
    closed form.  A centre-fixed harmonic potential is useless here: it has no
    volume dependence, so nothing would set the equilibrium volume.

    这是适合检验 NPT 的体系：势能与体积无关，压强完全来自动能项且有闭式。中心固定的谐振势
    在这里没有用——它对体积没有依赖，没有任何东西能定出平衡体积。
    """

    cache_state_fields = frozenset({"r", "box", "atomic_number", "pbc"})
    cache_context_fields = frozenset()

    def cache_parameter_key(self):
        return ("free",)

    def validate_properties(self, properties):
        return None

    def compute_fresh(self, state, context, properties):
        result = {}
        n = int(state.r.shape[0])
        if FORCES in properties:
            result[FORCES] = np.zeros((n, 3))
        if POTENTIAL_ENERGY in properties:
            result[POTENTIAL_ENERGY] = np.array(0.0)
        if VIRIAL in properties:
            result[VIRIAL] = np.zeros((3, 3))
        return result


def _free_state(P: int, atoms: int, volume: float, seed: int = 4):
    """A ring polymer in a cubic box of the requested volume."""
    rng = np.random.default_rng(seed)
    length = volume ** (1.0 / 3.0)
    extension = RingPolymerExtension(P=P, T_ref=300.0, nm_factor=np.ones(P))
    from tests.test_pimd_ops import _NumpyState

    state = _NumpyState(
        r=rng.standard_normal((atoms, 3)) * 0.1,
        p=np.zeros((atoms, 3)),
        m=np.ones(atoms),
        box=np.eye(3) * length,
        atomic_number=np.ones(atoms, dtype=int),
        pbc=np.array([True, True, True]),
        N=atoms,
        _extensions={RingPolymerExtension.descriptor: extension},
    )
    state.get_extension = lambda name, required=False: state._extensions.get(name)
    extension.bead_r = state.r[None, :, :] + (
        rng.standard_normal((P, atoms, 3)) * 0.05
    )
    extension.bead_r -= extension.bead_r.mean(axis=0)[None, :, :]
    extension.bead_p = rng.standard_normal((P, atoms, 3)) * 0.01
    extension.bead_p -= extension.bead_p.mean(axis=0)[None, :, :]
    extension.sync_from_beads(state)
    return state, extension


class TestNPTEnsemble:
    """Mechanical equilibrium: the internal pressure relaxes to the target.

    With no physical force the centroid-virial pressure is ``2*K_c/(3V)`` and its
    mean is ``N*k_B*T/V``.  A barostat that works drives ``<p_cv>`` to ``p_ext``,
    so the two independent statements are ``<p_cv> -> p_ext`` and, at the
    equilibrium mean volume, ``<V> ~ N*k_B*T/p_ext``.

    无物理力时质心-维里压强是 ``2K_c/(3V)``，均值为 ``N·k_B·T/V``。正常工作的恒压器会把
    ``⟨p_cv⟩`` 驱到 ``p_ext``，因此两条独立判据是 ``⟨p_cv⟩ → p_ext``，以及在平衡平均体积上
    ``⟨V⟩ ~ N·k_B·T/p_ext``。
    """

    def test_pressure_relaxes_to_the_target(self):
        P, atoms, temperature = 4, 64, 300.0
        target_gpa = 0.05
        target = target_gpa / pressure_from_eVA3(1.0, "GPa")     # eV/Angstrom^3
        ideal_volume = atoms * Constants.kB * temperature / target

        state, extension = _free_state(P, atoms, ideal_volume)
        evaluator = BeadForceEvaluator(
            _FreeProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNPT(
            evaluator, pressure=target_gpa, tau_p=0.5, tau_t=0.1,
            rng=np.random.default_rng(17),
        )
        context = _context(temperature)
        ensemble.prepare_barostat(state, context)

        dt = 0.0005
        for _ in range(4000):
            ensemble.step(state, context, dt)

        pressures = []
        for _ in range(6000):
            ensemble.step(state, context, dt)
            pressures.append(ensemble.get_estimators(state, context)["p_cv"])
        mean = float(np.mean(pressures))
        error = float(np.std(pressures, ddof=1) / np.sqrt(len(pressures)))

        # The barostat's own job: hold the mean internal pressure at the target.
        assert abs(mean - target_gpa) < max(5.0 * error, 0.15 * target_gpa), (
            f"<p_cv> = {mean:.4f} GPa, target {target_gpa} GPa, se {error:.4f}"
        )

    def test_volume_distribution_matches_the_ideal_gas_law(self):
        """``rho(V) ~ V^N exp(-beta p V)`` gives ``<V> = (N+1)k_BT/p``.

        The variance ``(N+1)(k_BT/p)^2`` is checked only to a factor of two: the
        volume decorrelates on the barostat time, so a run short enough to live in
        a unit test holds only a handful of independent samples.  A tight variance
        test needs a much longer trajectory and belongs with the GPU acceptance,
        not here.

        体积分布的解析均值为 ``(N+1)k_BT/p``；方差只做两倍以内的宽松检查——体积在恒压器时间
        上退相关，能在单元测试里跑完的长度只含少数独立样本。严格的方差检验需要长得多的轨迹，
        应放在 GPU 验收里。
        """
        P, atoms, temperature = 4, 64, 300.0
        target_gpa = 0.05
        target = target_gpa / pressure_from_eVA3(1.0, "GPa")
        # Finite-N ideal gas: the mean is (N+1), not N.
        ideal_volume = (atoms + 1) * Constants.kB * temperature / target

        state, extension = _free_state(P, atoms, ideal_volume, seed=9)
        evaluator = BeadForceEvaluator(
            _FreeProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNPT(
            evaluator, pressure=target_gpa, tau_p=0.2, tau_t=0.1,
            rng=np.random.default_rng(23),
        )
        context = _context(temperature)
        ensemble.prepare_barostat(state, context)

        dt = 0.0005
        for _ in range(4000):
            ensemble.step(state, context, dt)
        volumes = []
        for _ in range(12000):
            ensemble.step(state, context, dt)
            volumes.append(float(state.volume))
        volumes = np.asarray(volumes)

        mean = float(volumes.mean())
        spread = float(volumes.std(ddof=1))
        expected_spread = math.sqrt(atoms + 1) * Constants.kB * temperature / target

        assert math.isclose(mean, ideal_volume, rel_tol=0.2), (
            f"<V> = {mean:.1f}, analytic {ideal_volume:.1f}"
        )
        # Generous: see the docstring.  A factor of two already rejects a wrong
        # normalisation, which is what this is here for.
        assert 0.5 * expected_spread < spread < 2.0 * expected_spread, (
            f"sd(V) = {spread:.1f}, analytic {expected_spread:.1f}"
        )


class TestIndependentNoiseStreams:
    """R1: the particle and piston thermostats must not share a stream.

    Passing one seed to both and drawing from ``(seed, draws)`` made the piston's
    scalar exactly equal to the first component of the particle noise array, since
    both started at draw zero and advanced together.

    把同一个 seed 传给两者并从 ``(seed, draws)`` 抽样，会让活塞的标量恰好等于粒子噪声数组
    的首分量——因为两者都从第零次抽样开始同步推进。
    """

    def test_the_two_operators_draw_from_different_streams(self):
        from pydyn.dynamics.ensembles.pimd import BZPBarostatOUOp, PILELangevinOp

        pile = PILELangevinOp(seed=123, stream_id=0)
        piston = BZPBarostatOUOp(seed=123, stream_id=1)
        assert pile.seed == piston.seed
        assert pile.stream_id != piston.stream_id

    def test_the_drawn_values_are_not_the_same_sequence(self):
        """The derivation is ``(seed, stream_id, draws)``; numpy exercises it on CPU.

        CuPy cannot run on a login node, but the seeding formula is the array
        module's own; checking it with numpy verifies the stream separation
        without a device.
        CuPy 无法在登录节点运行，但派生公式用的是数组模块自身的；用 numpy 检验即可验证流分离，
        不需要设备。
        """
        import numpy as np

        a = np.random.default_rng((123, 0, 0)).standard_normal((2, 4, 3))
        b = np.random.default_rng((123, 1, 0)).standard_normal(())
        assert float(a.flat[0]) != float(b)

    def test_the_same_stream_is_reproducible(self):
        import numpy as np

        a = np.random.default_rng((7, 3, 0)).standard_normal((3, 2, 2))
        b = np.random.default_rng((7, 3, 0)).standard_normal((3, 2, 2))
        assert np.array_equal(a, b)

    def test_the_npt_ensemble_assigns_distinct_streams(self):
        from pydyn.dynamics.ensembles.pimd import PIMDNPT

        state, extension = _npt_state(2)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNPT(evaluator, pressure=0.0, seed=123)
        assert ensemble.thermostat.seed == ensemble.barostat.seed == 123
        assert ensemble.thermostat.stream_id != ensemble.barostat.stream_id


class TestOnePressureSemantic:
    """A2: the constructor pressure drives the piston; the context target must agree.

    ``context.target_stress`` was ignored entirely, so an anisotropic or conflicting
    target was accepted and never applied.
    ``context.target_stress`` 原本被完全忽略，各向异性或冲突的目标会被接受却从不生效。
    """

    @staticmethod
    def _ensemble(pressure=0.5):
        state, extension = _npt_state(2)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        return PIMDNPT(
            evaluator, pressure=pressure, tau_t=0.1, tau_p=0.5, seed=7
        )

    def test_no_target_is_accepted(self):
        from pydyn import SimulationContext

        self._ensemble().check_context(
            SimulationContext(target_temp=300.0, constraints=[])
        )

    def test_an_agreeing_isotropic_target_is_accepted(self):
        from pydyn import SimulationContext, TargetStress

        self._ensemble().check_context(
            SimulationContext(
                target_temp=300.0, constraints=[],
                target_stress=TargetStress.constant(
                    {"x": 0.5, "y": 0.5, "z": 0.5}, unit="GPa"
                ),
            )
        )

    def test_a_conflicting_target_is_refused(self):
        from pydyn import SimulationContext, TargetStress

        with pytest.raises(ValueError, match="must agree"):
            self._ensemble().check_context(
                SimulationContext(
                    target_temp=300.0, constraints=[],
                    target_stress=TargetStress.constant(
                        {"x": 0.9, "y": 0.9, "z": 0.9}, unit="GPa"
                    ),
                )
            )

    def test_an_anisotropic_target_is_refused(self):
        from pydyn import SimulationContext, TargetStress

        with pytest.raises(ValueError, match="anisotropic"):
            self._ensemble().check_context(
                SimulationContext(
                    target_temp=300.0, constraints=[],
                    target_stress=TargetStress.constant(
                        {"x": 0.5, "y": 0.4, "z": 0.3}, unit="GPa"
                    ),
                )
            )

    def test_a_partial_target_is_refused(self):
        from pydyn import SimulationContext, TargetStress

        with pytest.raises(ValueError, match="anisotropic"):
            self._ensemble().check_context(
                SimulationContext(
                    target_temp=300.0, constraints=[],
                    target_stress=TargetStress.constant({"x": 0.5}, unit="GPa"),
                )
            )
