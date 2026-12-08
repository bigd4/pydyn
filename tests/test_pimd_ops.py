"""Tests for the path-integral operators and the exact NVE ensemble.
路径积分算子与 exact NVE 系综的测试。

NumPy-backed states keep these on a login node.  The physical force model is an
independent harmonic potential whose force and energy are computed from the bead
coordinates directly, so energy conservation and the ``P = 1`` reduction are
checked against values the integrator never sees.

NumPy 后端使这些测试能在登录节点运行。物理力模型是一个独立的谐振子势，其力与能量直接由
bead 坐标计算，因此能量守恒与 ``P = 1`` 退化都用积分器看不到的解析值核对。
"""

import math
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from pydyn.constants import Constants
from pydyn.context import SimulationContext, pressure_from_eVA3
from pydyn.dynamics.pimd.beadforce import BeadForceEvaluator
from pydyn.dynamics.pimd.ensembles import PIMDNVE
from pydyn.dynamics.pimd.operators import (
    BeadKickOp,
    PILELangevinOp,
    CentroidDriftOp,
    ModePropagationOp,
)
from pydyn.dynamics.pimd.ringpolymer import (
    bead_to_mode,
    build_mode_matrix,
    mode_frequencies,
    mode_to_bead,
)
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.schedules import LinearRamp
from pydyn.state import RingPolymerExtension

N_ATOMS = 4
MASSES = np.array([1.0, 4.0, 12.0, 16.0])
SPRING_K = 2.0  # physical force constant of the harmonic potential


class HarmonicProvider:
    """Harmonic test provider; declares its configuration so it can be identified."""

    def parameters(self):
        return {"k": self.k}

    """Physical harmonic potential, evaluated independently of the integrator.

    独立的谐振子物理势，与积分器实现无关。
    """

    cache_state_fields = frozenset({"r", "box", "atomic_number", "pbc"})
    cache_context_fields = frozenset()

    def __init__(self, k: float = SPRING_K) -> None:
        self.k = k
        self.calls = 0

    def cache_parameter_key(self):
        return ("k", self.k)

    def validate_properties(self, properties):
        missing = [
            p for p in properties if p not in (FORCES, POTENTIAL_ENERGY, VIRIAL)
        ]
        if missing:
            raise ValueError(f"cannot provide {missing}")

    def compute_fresh(self, state, context, properties):
        self.calls += 1
        result = {}
        if FORCES in properties:
            result[FORCES] = -self.k * np.asarray(state.r)
        if POTENTIAL_ENERGY in properties:
            result[POTENTIAL_ENERGY] = np.array(
                0.5 * self.k * float(np.sum(np.asarray(state.r) ** 2))
            )
        if VIRIAL in properties:
            # r (x) f with f = -k r; the convention is positive in compression.
            r = np.asarray(state.r)
            result[VIRIAL] = np.einsum("na,nb->ab", r, -self.k * r)
        return result


class _NumpyState(SimpleNamespace):
    """Test double whose ``volume`` follows ``box``, like the real State.

    The real ``State.volume`` is a read-only property; a plain namespace with a
    writable array let an operator assign to it and hid the fact that the real
    type refuses.  Deriving it here keeps the double honest.

    真实 ``State.volume`` 是只读 property；带可写数组的普通 namespace 让算子赋值成功，
    掩盖了真实类型会拒绝这件事。这里改为派生，使替身与真实一致。
    """

    @property
    def volume(self):
        return np.abs(np.linalg.det(self.box))


def _make_system(P: int, *, amplitude: float = 0.05, seed: int = 7):
    """Ring polymer with small random displacements and zero momenta."""
    rng = np.random.default_rng(seed)
    extension = RingPolymerExtension(
        P=P, T_ref=300.0, nm_factor=np.ones(P)
    )
    state = _NumpyState(
        r=rng.standard_normal((N_ATOMS, 3)) * amplitude,
        p=np.zeros((N_ATOMS, 3)),
        m=MASSES.copy(),
        box=np.eye(3) * 30.0,
        atomic_number=np.arange(1, N_ATOMS + 1),
        pbc=np.array([True, True, True]),
        N=N_ATOMS,
        _extensions={RingPolymerExtension.descriptor: extension},
    )
    state.get_extension = lambda name, required=False: state._extensions.get(name)

    bead_r = state.r[None, :, :] + rng.standard_normal((P, N_ATOMS, 3)) * amplitude
    bead_r = bead_r - bead_r.mean(axis=0)[None, :, :] + state.r[None, :, :]
    extension.bead_r = bead_r
    extension.bead_p = np.zeros((P, N_ATOMS, 3))
    extension.sync_from_beads(state)
    return state, extension


def _context(temperature: float = 300.0):
    return SimpleNamespace(target_temp=temperature, constraints=())


def _energy(ensemble, state, context) -> float:
    return ensemble.get_conserved_energy(state, context)


class TestCentroidDrift:
    """A common translation must not disturb the internal modes."""

    def test_drift_moves_state_and_beads_together(self):
        state, extension = _make_system(4)
        extension.bead_p[...] = 0.0
        # ``sync_from_beads`` would overwrite State.p from the bead mean, so the
        # centroid momentum must be written through the supported path.
        # sync_from_beads 会用 bead 均值覆盖 State.p，因此质心动量要走受支持入口写入。
        extension.broadcast_centroid(state, p=np.tile([[1.0, 0.0, 0.0]], (N_ATOMS, 1)))

        initial_r = state.r.copy()
        modes_before = bead_to_mode(extension.bead_r, build_mode_matrix(4, xp=np))
        CentroidDriftOp().apply(state, _context(), 0.5)
        modes_after = bead_to_mode(extension.bead_r, build_mode_matrix(4, xp=np))

        expected = initial_r + 0.5 / MASSES[:, None] * np.array([[1.0, 0.0, 0.0]])
        assert np.allclose(state.r, expected, atol=1e-15)
        # Mode 0 moved, internal modes did not.
        assert not np.allclose(modes_after[0], modes_before[0])
        assert np.allclose(modes_after[1:], modes_before[1:], atol=1e-15)

    def test_drift_keeps_centroid_consistent(self):
        state, extension = _make_system(3)
        extension.broadcast_centroid(state, p=np.ones((N_ATOMS, 3)))
        CentroidDriftOp().apply(state, _context(), 0.1)
        assert extension.centroid_mismatch(state) == (0.0, 0.0)


class TestModePropagation:
    """Each internal mode is a rotation, so its quadratic form is invariant."""

    @pytest.mark.parametrize("kind", ["exact", "cayley"])
    @pytest.mark.parametrize("P", [2, 5, 8])
    def test_quadratic_form_invariant(self, kind, P):
        state, extension = _make_system(P, amplitude=0.1)
        extension.bead_p = np.random.default_rng(3).standard_normal(
            (P, N_ATOMS, 3)
        )
        extension.sync_from_beads(state)

        temperature = 300.0
        matrix = build_mode_matrix(P, xp=np)
        omega = mode_frequencies(P, temperature, xp=np)
        modes_q = bead_to_mode(extension.bead_r, matrix)
        modes_p = bead_to_mode(extension.bead_p, matrix)
        omega_col = omega[1:].reshape(-1, 1, 1)
        before = omega_col**2 * modes_q[1:] ** 2 + modes_p[1:] ** 2 / (
            MASSES[None, :, None] ** 2
        )

        ModePropagationOp(kind).apply(state, _context(temperature), 0.0005)

        modes_q = bead_to_mode(extension.bead_r, matrix)
        modes_p = bead_to_mode(extension.bead_p, matrix)
        after = omega_col**2 * modes_q[1:] ** 2 + modes_p[1:] ** 2 / (
            MASSES[None, :, None] ** 2
        )
        scale = float(np.max(np.abs(before)))
        assert np.max(np.abs(after - before)) < 1e-13 * scale

    def test_mode_zero_is_untouched(self):
        state, extension = _make_system(6, amplitude=0.1)
        extension.bead_p = np.random.default_rng(4).standard_normal(
            (6, N_ATOMS, 3)
        )
        extension.sync_from_beads(state)
        centroid_r = state.r.copy()
        centroid_p = state.p.copy()
        ModePropagationOp().apply(state, _context(), 0.0005)
        assert np.allclose(state.r, centroid_r, atol=1e-15)
        assert np.allclose(state.p, centroid_p, atol=1e-15)

    @pytest.mark.parametrize("kind", ["exact", "cayley"])
    def test_single_bead_is_a_noop(self, kind):
        state, extension = _make_system(1, amplitude=0.1)
        before_r = extension.bead_r.copy()
        before_p = extension.bead_p.copy()
        ModePropagationOp(kind).apply(state, _context(), 0.0005)
        assert np.array_equal(extension.bead_r, before_r)
        assert np.array_equal(extension.bead_p, before_p)

    @pytest.mark.parametrize("kind", ["exact", "cayley"])
    def test_cache_tracks_timestep_and_bead_count(self, kind):
        op = ModePropagationOp(kind)
        first = op._coefficients(4, 300.0, 0.5, np)
        second = op._coefficients(4, 300.0, 0.25, np)
        assert second[0] is first[0]
        assert not np.allclose(first[1], second[1])
        again = op._coefficients(4, 300.0, 0.5, np)
        assert all(new is old for new, old in zip(again, first))

        other = op._coefficients(5, 300.0, 0.5, np)
        np.testing.assert_array_equal(other[0], build_mode_matrix(5, xp=np))
        again = op._coefficients(5, 300.0, 0.5, np)
        assert all(new is old for new, old in zip(again, other))

    @pytest.mark.parametrize("kind", ["exact", "cayley"])
    @pytest.mark.parametrize("P", [2, 5])
    def test_temperature_ramp_reuses_matrix_and_bounds_coefficients(
        self, kind, P, monkeypatch
    ):
        state, extension = _make_system(P)
        reference_state, reference_extension = _make_system(P)
        context = SimulationContext(LinearRamp(200.0, 800.0, 0.0, 0.256))
        op = ModePropagationOp(kind)
        reference = ModePropagationOp(kind)
        original_coefficients = op._coefficients
        matrix = original_coefficients(P, 200.0, 0.0005, np)[0]
        coefficients = []

        def track_coefficients(beads, temperature, dt, xp):
            result = original_coefficients(beads, temperature, dt, xp)
            assert result[0] is matrix
            coefficients.append(tuple(weakref.ref(array) for array in result[1:]))
            return result

        def recompute_coefficients(beads, temperature, dt, xp):
            transform = build_mode_matrix(beads, xp=xp)
            theta = mode_frequencies(beads, temperature, xp=xp) * dt
            if kind == "exact":
                return transform, xp.cos(theta), xp.sin(theta)
            half_squared = (theta / 2.0) ** 2
            denominator = 1.0 + half_squared
            return transform, (1.0 - half_squared) / denominator, theta / denominator

        monkeypatch.setattr(op, "_coefficients", track_coefficients)
        monkeypatch.setattr(reference, "_coefficients", recompute_coefficients)

        for first_step, dt in [(0, 0.0005), (128, 0.001)]:
            for step in range(first_step, first_step + 128):
                conditions = context.resolve(step=step, time=step / 1000.0)
                op.apply(state, conditions, dt)
                reference.apply(reference_state, conditions, dt)

            np.testing.assert_array_equal(extension.bead_r, reference_extension.bead_r)
            np.testing.assert_array_equal(extension.bead_p, reference_extension.bead_p)
            live = sum(
                cosine() is not None or sine() is not None
                for cosine, sine in coefficients
            )
            assert live <= 2

    def test_cuda_cache_is_local_to_the_active_device_and_stream(self):
        import cupy as cp

        try:
            device_count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as error:
            pytest.skip(f"CUDA is unavailable ({error})")
        if not device_count:
            pytest.skip("No visible CUDA device")

        op = ModePropagationOp()
        args = (4, 300.0, 0.0005)
        cpu = op._coefficients(*args, np)

        def check_lookup(previous, device):
            current = op._coefficients(*args, cp)
            again = op._coefficients(*args, cp)
            assert all(new is old for new, old in zip(again, current))
            assert all(array.device.id == device for array in current)
            assert all(new is not old for new, old in zip(current, previous))
            np.testing.assert_array_equal(cp.asnumpy(current[0]), cpu[0])
            return current

        with cp.cuda.Device(0):
            with cp.cuda.Stream(non_blocking=True):
                nondefault = check_lookup(cpu, 0)
            with cp.cuda.Stream.null:
                default = check_lookup(nondefault, 0)
        if device_count > 1:
            with cp.cuda.Device(1), cp.cuda.Stream.null:
                check_lookup(default, 1)

    def test_rejects_unknown_kind(self):
        with pytest.raises(ValueError, match="not supported"):
            ModePropagationOp("bab")


class TestFreeRingEnergy:
    """With no physical force, kinetic and spring energy are separately exact."""

    def test_energy_is_conserved_to_machine_precision(self):
        P = 8
        state, extension = _make_system(P, amplitude=0.1)
        extension.bead_p = np.random.default_rng(11).standard_normal(
            (P, N_ATOMS, 3)
        )
        extension.sync_from_beads(state)

        evaluator = BeadForceEvaluator(
            HarmonicProvider(k=0.0), (FORCES, POTENTIAL_ENERGY)
        )
        ensemble = PIMDNVE(evaluator)
        context = _context()

        initial = _energy(ensemble, state, context)
        for _ in range(50):
            ensemble.step(state, context, 0.0005)
        final = _energy(ensemble, state, context)
        assert abs(final - initial) < 1e-12 * max(1.0, abs(initial))


class TestPhysicalEnergy:
    """With a physical force the drift is O(dt^2), as the split implies."""

    @pytest.mark.parametrize("P", [1, 4, 8])
    def test_energy_drift_is_small_at_small_dt(self, P):
        state, _ = _make_system(P, amplitude=0.05, seed=21)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY)
        )
        ensemble = PIMDNVE(evaluator)
        context = _context()

        initial = _energy(ensemble, state, context)
        for _ in range(200):
            ensemble.step(state, context, 0.0005)
        final = _energy(ensemble, state, context)
        # Compared against the total energy scale, not the kinetic one.
        assert abs(final - initial) / abs(initial) < 5e-3

    def test_drift_shrinks_with_dt(self):
        def drift(dt: float) -> float:
            state, _ = _make_system(4, amplitude=0.05, seed=31)
            evaluator = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY)
            )
            ensemble = PIMDNVE(evaluator)
            context = _context()
            initial = _energy(ensemble, state, context)
            for _ in range(200):
                ensemble.step(state, context, dt)
            relative = abs(_energy(ensemble, state, context) - initial) / abs(initial)
            return relative

        coarse, fine = drift(0.001), drift(0.0005)
        assert fine < coarse


class TestForceEvaluationCount:
    """A step must not evaluate the force more than once per geometry."""

    def test_reuses_the_previous_step_final_kick(self):
        P = 4
        state, _ = _make_system(P)
        provider = HarmonicProvider()
        evaluator = BeadForceEvaluator(
            provider, (FORCES, POTENTIAL_ENERGY)
        )
        ensemble = PIMDNVE(evaluator)
        context = _context()

        for _ in range(10):
            ensemble.step(state, context, 0.0005)
        # Two distinct geometries in the first step (start, end) and one new
        # geometry per later step: 11 packets of P beads.
        assert provider.calls == 11 * P


class TestP1Reduction:
    """At ``P = 1`` the operator split collapses to velocity Verlet."""

    def test_matches_velocity_verlet(self):
        P = 1
        state, extension = _make_system(P, amplitude=0.0, seed=41)
        rng = np.random.default_rng(5)
        state.r = rng.standard_normal((N_ATOMS, 3)) * 0.05
        extension.bead_r = state.r[None, :, :].copy()
        state.p = rng.standard_normal((N_ATOMS, 3)) * 0.02
        extension.bead_p = state.p[None, :, :].copy()
        extension.sync_from_beads(state)

        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY)
        )
        ensemble = PIMDNVE(evaluator)
        context = _context()

        # Independent velocity Verlet on the same data.
        ref_r = state.r.copy()
        ref_p = state.p.copy()
        dt = 0.0005
        force = lambda r: -SPRING_K * r  # noqa: E731

        for _ in range(50):
            ensemble.step(state, context, dt)
            ref_p = ref_p + 0.5 * dt * force(ref_r) * Constants.e_to_mv2
            ref_r = ref_r + dt * ref_p / MASSES[:, None]
            ref_p = ref_p + 0.5 * dt * force(ref_r) * Constants.e_to_mv2

        assert np.allclose(extension.bead_r[0], ref_r, rtol=0, atol=1e-13)
        assert np.allclose(extension.bead_p[0], ref_p, rtol=1e-13, atol=1e-13)
        assert np.allclose(extension.bead_r[0], state.r, atol=1e-15)
        assert np.allclose(extension.bead_p[0], state.p, atol=1e-14)


class TestConservedQuantity:
    """The extended Hamiltonian must not divide the potential by P."""

    @pytest.mark.parametrize("beads", [1, 4])
    def test_temperature_ramp_has_an_instantaneous_hamiltonian(self, beads):
        state, extension = _make_system(beads)
        evaluator = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY))
        ensemble = PIMDNVE(evaluator)
        ramp = SimulationContext(LinearRamp(300.0, 600.0, 0.0, 0.001))
        cold = ramp.resolve(step=0, time=0.0)
        hot = ramp.resolve(step=2, time=0.001)
        fixed = SimulationContext(300.0).resolve(step=0, time=0.0)

        cold_energy = ensemble.get_ring_polymer_hamiltonian(state, cold)
        hot_energy = ensemble.get_ring_polymer_hamiltonian(state, hot)
        assert math.isfinite(cold_energy) and math.isfinite(hot_energy)
        assert ensemble.get_conserved_energy(state, fixed) == cold_energy
        if beads == 1:
            assert hot_energy == cold_energy
            assert ensemble.get_conserved_energy(state, hot) == hot_energy
        else:
            assert hot_energy > cold_energy
            for conditions in (cold, hot):
                try:
                    conserved = ensemble.get_conserved_energy(state, conditions)
                except ValueError as error:
                    assert "temperature" in str(error).lower()
                else:
                    assert conserved is None

        positions = extension.bead_r.copy()
        for step in range(2):
            ensemble.step(state, ramp.resolve(step=step, time=step * 0.0005), 0.0005)
        assert np.isfinite(extension.bead_r).all()
        assert not np.array_equal(extension.bead_r, positions)

    def test_potential_is_the_full_bead_sum(self):
        P = 4
        state, extension = _make_system(P, amplitude=0.1, seed=51)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY)
        )
        ensemble = PIMDNVE(evaluator)
        context = _context()

        packet = evaluator.compute(state, context)
        modes_q = bead_to_mode(
            extension.bead_r, build_mode_matrix(P, xp=np)
        )
        from pydyn.dynamics.pimd.ringpolymer import spring_energy

        kinetic = (
            0.5
            * float(np.sum(extension.bead_p**2 / MASSES[None, :, None]))
            * Constants.mv2_to_e
        )
        expected = (
            kinetic
            + float(np.sum(packet.energy))
            + spring_energy(modes_q, P, 300.0, MASSES, xp=np)
        )
        assert math.isclose(
            _energy(ensemble, state, context), expected, rel_tol=1e-13
        )

    def test_requires_potential_energy(self):
        with pytest.raises(ValueError, match="potential energy"):
            PIMDNVE(BeadForceEvaluator(HarmonicProvider(), (FORCES,)))

    def test_reports_missing_energy_in_packet(self):
        state, _ = _make_system(4)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY)
        )
        ensemble = PIMDNVE(evaluator)
        packet = evaluator.compute(state, _context())
        packet.available = frozenset({FORCES})
        with pytest.raises(ValueError, match="lacks the potential energy"):
            _energy(ensemble, state, _context())


class TestOperatorsRequireExtension:
    """Operators must fail clearly instead of silently doing nothing."""

    @pytest.mark.parametrize(
        "operator", [CentroidDriftOp(), ModePropagationOp()]
    )
    def test_missing_extension(self, operator):
        state = SimpleNamespace(
            r=np.zeros((N_ATOMS, 3)),
            p=np.zeros((N_ATOMS, 3)),
            m=MASSES.copy(),
            get_extension=lambda name, required=False: None,
        )
        with pytest.raises(TypeError, match="RingPolymerExtension"):
            operator.apply(state, _context(), 0.1)

    def test_uninitialized_polymer(self):
        state = SimpleNamespace(
            r=np.zeros((N_ATOMS, 3)),
            p=np.zeros((N_ATOMS, 3)),
            m=MASSES.copy(),
            get_extension=lambda name, required=False: RingPolymerExtension(
                P=4, T_ref=300.0, nm_factor=np.ones(4)
            ),
        )
        with pytest.raises(ValueError, match="not initialized"):
            CentroidDriftOp().apply(state, _context(), 0.1)


class TestKickUnits:
    """The kick must convert eV/Angstrom to amu*Angstrom/ps."""

    def test_kick_matches_e_to_mv2(self):
        P = 2
        state, extension = _make_system(P)
        extension.bead_p[...] = 0.0
        extension.sync_from_beads(state)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY)
        )
        BeadKickOp(evaluator).apply(state, _context(), 0.0005)

        expected = 0.0005 * (-SPRING_K * extension.bead_r) * Constants.e_to_mv2
        assert np.allclose(extension.bead_p, expected, atol=1e-18)


class TestPILE:
    """The Langevin thermostat must reproduce ``m*k_B*T_eff`` on every mode."""

    @staticmethod
    def _stationary_ratio(P: int, *, equilibration: int = 2000,
                          samples: int = 20000, dt: float = 0.002) -> np.ndarray:
        """Time-averaged ``<p^2/m>`` per mode, divided by its analytic value.

        A long time average is required: the centroid's damping time is much
        longer than a step, so single snapshots from independent runs are far too
        noisy and produced a spurious 7% deficit before this was measured
        properly.
        必须做长时间平均：质心的阻尼时间远大于一个步长，因此从多个独立运行各取一帧噪声太大
        ——在改成时间平均之前，它曾给出 7% 的假性偏低。
        """
        C = build_mode_matrix(P, xp=np)
        expected = Constants.kB * (P * 300.0) * Constants.e_to_mv2
        state, extension = _make_system(P, amplitude=0.05, seed=0)
        extension.bead_p[...] = 0.0
        extension.sync_from_beads(state)
        op = PILELangevinOp(rng=np.random.default_rng(0))
        for _ in range(equilibration):
            op.apply(state, _context(), dt)
        accumulated = np.zeros(P)
        for _ in range(samples):
            op.apply(state, _context(), dt)
            modes = bead_to_mode(extension.bead_p, C)
            accumulated += np.mean(
                modes**2 / MASSES[None, :, None], axis=(1, 2)
            )
        return accumulated / samples / expected

    @pytest.mark.parametrize("P", [1, 4])
    def test_stationary_variance_is_t_eff(self, P):
        """Mode 0 included: with bead mass ``m`` the Boltzmann temperature is P*T."""
        ratio = self._stationary_ratio(P)
        assert np.allclose(ratio, 1.0, rtol=0.05), ratio

    def test_mode_zero_is_thermostatted(self):
        """A zero-damping centroid would stay frozen; it must not."""
        state, extension = _make_system(4)
        extension.bead_p[...] = 0.0
        extension.sync_from_beads(state)
        op = PILELangevinOp(rng=np.random.default_rng(1))
        for _ in range(200):
            op.apply(state, _context(), 0.002)
        assert float(np.abs(state.p).max()) > 0.0

    def test_seeded_runs_reproduce(self):
        first, extension_a = _make_system(4, seed=3)
        PILELangevinOp(rng=np.random.default_rng(7)).apply(first, _context(), 0.002)
        second, extension_b = _make_system(4, seed=3)
        PILELangevinOp(rng=np.random.default_rng(7)).apply(second, _context(), 0.002)
        assert np.array_equal(extension_a.bead_p, extension_b.bead_p)

    def test_damping_rates_follow_the_prescription(self):
        """``gamma_k = 2*pilescale*omega_k`` and ``gamma_0 = 1/tau``."""
        P, temperature = 4, 300.0
        op = PILELangevinOp(pilescale=0.5, tau=0.2)
        rates = op.damping_rates(P, temperature, np)
        omega = mode_frequencies(P, temperature, xp=np)
        assert math.isclose(float(rates[0]), 1.0 / 0.2, rel_tol=1e-14)
        assert np.allclose(rates[1:], 2.0 * 0.5 * omega[1:], rtol=1e-14)

    @pytest.mark.parametrize("kwargs", [{"pilescale": 0.0}, {"pilescale": -1.0},
                                        {"pilescale": float("nan")},
                                        {"tau": 0.0}, {"tau": float("inf")}])
    def test_rejects_invalid_parameters(self, kwargs):
        with pytest.raises(ValueError, match="must be finite and > 0"):
            PILELangevinOp(**kwargs)

    def test_requires_extension(self):
        state = SimpleNamespace(
            r=np.zeros((N_ATOMS, 3)), p=np.zeros((N_ATOMS, 3)), m=MASSES.copy(),
            get_extension=lambda name, required=False: None,
        )
        with pytest.raises(TypeError, match="RingPolymerExtension"):
            PILELangevinOp().apply(state, _context(), 0.001)


class TestEstimators:
    """Estimator definitions, units, and the ``P = 1`` degeneracy anchor."""

    @staticmethod
    def _system(P: int, *, with_virial: bool = True):
        state, extension = _make_system(P, amplitude=0.05, seed=61)
        properties = (
            (FORCES, POTENTIAL_ENERGY, VIRIAL)
            if with_virial
            else (FORCES, POTENTIAL_ENERGY)
        )
        evaluator = BeadForceEvaluator(HarmonicProvider(), properties)
        return state, extension, PIMDNVE(evaluator), _context()

    def test_reports_every_documented_key(self):
        state, _, ensemble, context = self._system(4)
        estimators = ensemble.get_estimators(state, context)
        assert set(estimators) == {
            "K_prim", "K_vir", "K_cv", "V_spring", "PE",
            "stress_cv", "p_prim", "p_cv",
        }
        assert estimators["stress_cv"].shape == (3, 3)
        assert math.isfinite(estimators["p_cv"])

    def test_kinetic_cv_matches_its_definition(self):
        """``K_cv = 1.5*N*k_B*T - (1/(2P)) sum (r_b - r_c) . f_b``."""
        P = 4
        state, extension, ensemble, context = self._system(P)
        estimators = ensemble.get_estimators(state, context)

        deviation = extension.bead_r - extension.bead_r.mean(axis=0)
        forces = -SPRING_K * extension.bead_r
        centroid_virial = float(np.sum(deviation * forces))
        expected = (
            1.5 * N_ATOMS * Constants.kB * 300.0 - 0.5 * centroid_virial / P
        )
        assert math.isclose(estimators["K_cv"], expected, rel_tol=1e-13)

    @pytest.mark.parametrize("beads", [1, 4])
    def test_periodic_free_gas_includes_translational_kinetic_energy(self, beads):
        state, _ = _make_system(beads)
        evaluator = BeadForceEvaluator(HarmonicProvider(k=0.0), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        estimates = PIMDNVE(evaluator).get_estimators(state, _context())
        canonical = 1.5 * state.N * Constants.kB * 300.0
        assert estimates["K_vir"] == pytest.approx(canonical)
        assert estimates["K_cv"] == pytest.approx(canonical)

    def test_bead_reference_uses_unwrapped_displacements_for_each_atom(self):
        class PeriodicWell(HarmonicProvider):
            def compute_fresh(self, state, context, properties):
                lengths = np.diag(state.box)
                nearest = state.r - np.rint(state.r / lengths) * lengths
                return super().compute_fresh(SimpleNamespace(r=nearest), context, properties)

        state, extension = _make_system(4)
        ensemble = PIMDNVE(BeadForceEvaluator(PeriodicWell(), (FORCES, POTENTIAL_ENERGY, VIRIAL)))
        coordinates = extension.bead_r.copy()
        forces = -SPRING_K * coordinates
        ideal = 1.5 * state.N * Constants.kB * 300.0
        estimates = []
        for index in range(extension.P):
            # Cyclically relabel the beads and reimage one whole atomic ring.
            extension.bead_r = np.roll(coordinates, -index, axis=0)
            extension.bead_r[:, 1] += state.box[0]
            extension.sync_from_beads(state)
            values = ensemble.get_estimators(state, _context())
            expected = ideal - np.sum((coordinates - coordinates[index]) * forces) / (2 * extension.P)
            assert values["K_vir"] == pytest.approx(expected, abs=1e-13)
            estimates.append(values["K_vir"])
        assert np.ptp(estimates) > 1e-6
        assert np.mean(estimates) == pytest.approx(values["K_cv"], abs=1e-13)

    def test_kinetic_prim_includes_the_bead_count(self):
        """``K_prim = 1.5*N*P*k_B*T - V_spring/P`` (note the ``N*P``)."""
        P = 4
        state, _, ensemble, context = self._system(P)
        estimators = ensemble.get_estimators(state, context)
        expected = (
            1.5 * N_ATOMS * P * Constants.kB * 300.0 - estimators["V_spring"] / P
        )
        assert math.isclose(estimators["K_prim"], expected, rel_tol=1e-13)

    def test_pe_is_the_physical_potential(self):
        """``PE = (1/P) sum_b V_b``, not the conserved sum."""
        P = 4
        state, extension, ensemble, context = self._system(P)
        estimators = ensemble.get_estimators(state, context)
        expected = (
            0.5 * SPRING_K * float(np.sum(extension.bead_r**2)) / P
        )
        assert math.isclose(estimators["PE"], expected, rel_tol=1e-13)

    def test_pressure_is_the_stress_trace(self):
        state, _, ensemble, context = self._system(4)
        estimators = ensemble.get_estimators(state, context)
        assert math.isclose(
            estimators["p_cv"], float(np.trace(estimators["stress_cv"])) / 3.0,
            rel_tol=1e-13,
        )
        assert math.isclose(
            ensemble.get_pressure(state, context), estimators["p_cv"], rel_tol=1e-13
        )

    def test_p1_stress_reduces_to_the_classical_expression(self):
        """The design's hard anchor: ``(vir + kinetic_virial)/V`` at P=1."""
        state, extension, ensemble, context = self._system(1)
        packet = ensemble.force_evaluator.compute(state, context)

        classical = packet.virial[0] + extension.centroid_p().T @ (
            extension.centroid_p() / MASSES[:, None]
        ) * Constants.mv2_to_e
        expected = classical / state.volume * pressure_from_eVA3(1.0, "GPa")

        stress = ensemble.get_estimators(state, context)["stress_cv"]
        assert np.allclose(stress, expected, atol=1e-10)

    def test_requires_virial_for_pressure(self):
        state, _, ensemble, context = self._system(4, with_virial=False)
        with pytest.raises(ValueError, match="need the virial"):
            ensemble.get_estimators(state, context)

    def test_conserved_energy_is_not_the_pe_plus_springs(self):
        """The conserved quantity keeps the undivided potential."""
        state, _, ensemble, context = self._system(4)
        estimators = ensemble.get_estimators(state, context)
        conserved = ensemble.get_conserved_energy(state, context)
        assert not math.isclose(
            conserved, estimators["PE"] + estimators["V_spring"], rel_tol=1e-6
        )


class TestReviewRegressions:
    """Counterexamples from the second code review (F2, F3, F5, F6, F4)."""

    def test_f2_pressure_with_nonzero_momentum(self):
        """The kinetic term must not be multiplied by two."""
        state, extension, ensemble, context = TestEstimators._system(1)
        state.p = np.full((N_ATOMS, 3), 1.0)
        extension.broadcast_centroid(state, p=state.p)
        packet = ensemble.force_evaluator.compute(state, context)

        classical = packet.virial[0] + extension.centroid_p().T @ (
            extension.centroid_p() / MASSES[:, None]
        ) * Constants.mv2_to_e
        expected = float(np.trace(classical)) / 3.0 / state.volume * (
            pressure_from_eVA3(1.0, "GPa")
        )
        measured = ensemble.get_estimators(state, context)["p_cv"]
        assert math.isclose(measured, expected, rel_tol=1e-10)

    def test_f2_offdiagonal_stress(self):
        state, extension, ensemble, context = TestEstimators._system(1)
        p = np.zeros((N_ATOMS, 3))
        p[:, 0] = 1.0
        p[:, 1] = 2.0
        extension.broadcast_centroid(state, p=p)
        packet = ensemble.force_evaluator.compute(state, context)
        kinetic = extension.centroid_p().T @ (
            extension.centroid_p() / MASSES[:, None]
        ) * Constants.mv2_to_e
        expected = (packet.virial[0] + kinetic) / state.volume * (
            pressure_from_eVA3(1.0, "GPa")
        )
        measured = ensemble.get_estimators(state, context)["stress_cv"]
        assert np.allclose(measured, expected, atol=1e-10)

    def test_f3_prim_pressure_uses_physics_conventions(self):
        """``[NPk_BT - 2V_s/(3P) + tr(W)/(3P)]/V`` against a bead-space reference."""
        P = 4
        state, extension, ensemble, context = TestEstimators._system(P)
        estimators = ensemble.get_estimators(state, context)
        packet = ensemble.force_evaluator.compute(state, context)

        reference = (
            N_ATOMS * P * Constants.kB * 300.0
            - 2.0 / 3.0 * estimators["V_spring"] / P
            + float(np.trace(packet.virial.sum(axis=0))) / (3.0 * P)
        ) / state.volume * pressure_from_eVA3(1.0, "GPa")
        assert math.isclose(estimators["p_prim"], reference, rel_tol=1e-12)

    def test_f6_damping_uses_the_substep_dt(self):
        """``c1 = exp(-gamma*dt)`` with ``dt`` already the sub-step."""
        P, temperature, tau, dt = 1, 300.0, 0.1, 0.02
        state, extension = _make_system(P)
        extension.bead_p[...] = 1.0
        extension.sync_from_beads(state)

        class ZeroNoise:
            def standard_normal(self, shape):
                return np.zeros(shape)

        op = PILELangevinOp(tau=tau, rng=ZeroNoise())
        op.apply(state, _context(temperature), dt)
        # Mode 0 decay for one sub-step of length dt.
        assert math.isclose(
            float(extension.bead_p[0, 0, 0]), math.exp(-dt / tau), rel_tol=1e-12
        )

    def test_f5_registry_route_change_invalidates_cache(self):
        """Swapping the registry entry must not return the old packet."""
        from pydyn.forces.base import ForceModel
        from pydyn.forces.evaluator import ForceEvaluator

        class Constant(ForceModel):
            implemented_properties = [FORCES]
            cache_state_fields = frozenset({"r", "box", "atomic_number", "pbc"})
            cache_context_fields = frozenset()

            def __init__(self, value):
                super().__init__()
                self.value = value
                self.calls = 0

            def compute(self, state, context, properties=None):
                properties, should = self.begin_compute(state, context, properties)
                if not should:
                    return
                self.calls += 1
                if FORCES in properties:
                    self.results[FORCES] = np.full((state.N, 3), self.value)

        state, _ = _make_system(2)
        first, second = Constant(1.0), Constant(3.0)
        evaluator = ForceEvaluator.from_model(first)
        bead_evaluator = BeadForceEvaluator(evaluator, (FORCES,))

        packet = bead_evaluator.compute(state)
        assert np.allclose(packet.forces, 1.0)

        evaluator.registry.default_model = second
        packet = bead_evaluator.compute(state)
        assert np.allclose(packet.forces, 3.0)
        assert second.calls > 0

    def test_f4_constraints_are_broadcast(self):
        """A centre-of-mass projection must reach the bead momenta."""
        P = 2
        state, extension, ensemble, context = TestEstimators._system(P)
        extension.broadcast_centroid(state, p=np.ones((N_ATOMS, 3)))

        from pydyn.constraints import RemoveCOMMomentum

        context = SimpleNamespace(
            target_temp=300.0, constraints=(RemoveCOMMomentum(),)
        )
        ensemble.step(state, context, 0.0005)

        # The projection removes the *global* centre of mass (a sum over atoms),
        # not each atom's momentum, so check the summed momentum and -- the point
        # of the review finding -- that the bead mean followed the projection.
        # 该投影去掉的是**整体**质心（对原子求和），不是每个原子的动量；因此检查求和后的
        # 总动量，以及审阅指出的关键点：bead 均值跟随了投影。
        assert np.max(np.abs(extension.bead_p.sum(axis=(0, 1)))) < 1e-12
        assert np.max(np.abs(state.p.sum(axis=0))) < 1e-12
        assert extension.centroid_mismatch(state) == (0.0, 0.0)


class TestRealContextProtocol:
    """R1: the constraint path must work with the real resolved context."""

    def test_frozen_context_is_not_mutated(self):
        """``ResolvedSimulationContext`` is frozen; assigning to it raises."""
        from pydyn.constraints import RemoveCOMMomentum
        from pydyn.context import SimulationContext

        P = 2
        state, extension, ensemble, _ = TestEstimators._system(P)
        extension.broadcast_centroid(state, p=np.ones((N_ATOMS, 3)))

        context = SimulationContext(
            target_temp=300.0, constraints=[RemoveCOMMomentum()]
        ).resolve(step=0, time=0.0)
        before = context.constraints

        ensemble.step(state, context, 0.0005)   # must not raise

        assert context.constraints is before
        assert np.max(np.abs(state.p.sum(axis=0))) < 1e-15
        assert extension.centroid_mismatch(state) == (0.0, 0.0)

    def test_projection_survives_the_next_step(self):
        """The next kick must not restore the removed momentum."""
        from pydyn.constraints import RemoveCOMMomentum
        from pydyn.context import SimulationContext

        state, extension, ensemble, _ = TestEstimators._system(2)
        extension.broadcast_centroid(state, p=np.ones((N_ATOMS, 3)))
        context = SimulationContext(
            target_temp=300.0, constraints=[RemoveCOMMomentum()]
        ).resolve(step=0, time=0.0)

        ensemble.step(state, context, 0.0005)
        after_first = float(np.abs(state.p.sum(axis=0)).max())
        ensemble.step(state, context, 0.0005)
        after_second = float(np.abs(state.p.sum(axis=0)).max())

        assert after_first < 1e-15
        assert after_second < 1e-12
        assert extension.centroid_mismatch(state) == (0.0, 0.0)


class TestCacheKeyOwnership:
    """R2/R3: the key must follow the attribute routing and own its values."""

    @staticmethod
    def _models():
        from pydyn.forces.base import ForceModel

        class Model(ForceModel):
            cache_state_fields = frozenset({"r", "box", "atomic_number", "pbc"})
            cache_context_fields = frozenset()

            def __init__(self, props, value):
                super().__init__()
                self.implemented_properties = list(props)
                self.value = value
                self.calls = 0

            def compute(self, state, context, properties=None):
                properties, should = self.begin_compute(state, context, properties)
                if not should:
                    return
                self.calls += 1
                for prop in properties:
                    shape = (state.N, 3) if prop == FORCES else ()
                    self.results[prop] = np.full(shape, self.value)

        return Model

    def test_f5_property_routing_swap_is_detected(self):
        """Same provider set, swapped property mapping, must not hit."""
        from pydyn.forces.evaluator import ForceEvaluator

        Model = self._models()
        state, _ = _make_system(2)
        first = Model((FORCES, POTENTIAL_ENERGY), 1.0)
        second = Model((FORCES, POTENTIAL_ENERGY), 9.0)
        evaluator = ForceEvaluator.from_model(first)
        evaluator.registry.register(POTENTIAL_ENERGY, second)
        bead = BeadForceEvaluator(evaluator, (FORCES, POTENTIAL_ENERGY))

        packet = bead.compute(state)
        assert np.allclose(packet.forces, 1.0)
        assert float(packet.energy[0]) == pytest.approx(9.0)

        evaluator.registry.register(FORCES, second)
        evaluator.registry.register(POTENTIAL_ENERGY, first)

        packet = bead.compute(state)
        assert np.allclose(packet.forces, 9.0)
        assert float(packet.energy[0]) == pytest.approx(1.0)


class TestEstimatorsAgainstAnalytic:
    """The three kinetic estimators against an exact finite-P reference.

    For the harmonic potential ``0.5*k*sum|r_b|^2`` the orthogonal transform turns
    every mode into an independent oscillator.  Writing the quadratic coefficient
    with consistent units,

        A_ki = m_i*omega_k^2*mv2_to_e + k          [eV/Angstrom^2]
        <|q_ki|^2> = k_B*T_eff*e_to_mv2 / A_ki     [Angstrom^2, per component]

    and all three estimators have the same canonical mean. Cyclic symmetry
    gives the bead-zero and centroid virials equal expectations.

    对谐振势，正交变换把各模化为独立振子。珠子的循环对称性使单珠参考与质心参考的
    维里估计量具有相同的正则均值。

    The reference is 1.306 times the classical value for the parameters below, not
    1: with ``beta*hbar*omega = 3.5`` the system is far from the classical limit and
    the finite-P bias of the virial estimators is exactly the thing being measured.

    下面参数下的参照值是经典值的 1.306 倍而不是 1：``beta*hbar*omega = 3.5`` 远离经典极限，
    有限 P 偏差正是被测量的对象。
    """

    @staticmethod
    def _analytic(P, temperature, k_spring, masses):
        omega = mode_frequencies(P, temperature, xp=np)
        coefficient = (
            masses[:, None] * omega[None, :] ** 2 * Constants.mv2_to_e + k_spring
        )
        # ``coefficient`` is already eV/Angstrom^2 (the mass term carries
        # mv2_to_e), so k_B*T_eff/coefficient is Angstrom^2 directly; adding
        # another e_to_mv2 here would double-convert.
        q2 = Constants.kB * (P * temperature) / coefficient
        target = 1.5 * masses.size * Constants.kB * temperature
        k_vir = (k_spring / (2 * P)) * 3.0 * q2.sum()
        k_cv = target + (k_spring / (2 * P)) * 3.0 * q2[:, 1:].sum()
        spring = 0.5 * Constants.mv2_to_e * 3.0 * (
            masses[:, None] * omega[None, :] ** 2 * q2
        )[:, 1:].sum()
        k_prim = 1.5 * masses.size * P * Constants.kB * temperature - spring / P
        return k_vir / target, k_cv / target, k_prim / target

    def test_matches_the_closed_form(self):
        from pydyn.dynamics.pimd.beadforce import BeadForcePacket
        from pydyn.dynamics.pimd.ensembles import PIMDBase
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL

        P, temperature, k_spring, samples = 8, 300.0, 2.0, 3000
        rng = np.random.default_rng(7)
        expected = self._analytic(P, temperature, k_spring, MASSES)

        omega = mode_frequencies(P, temperature, xp=np)
        coefficient = (
            MASSES[:, None] * omega[None, :] ** 2 * Constants.mv2_to_e + k_spring
        )
        sigma_q = np.sqrt(Constants.kB * (P * temperature) / coefficient)
        sigma_p = np.sqrt(
            MASSES[:, None] * Constants.kB * (P * temperature) * Constants.e_to_mv2
        )
        matrix = build_mode_matrix(P, xp=np)
        target = 1.5 * MASSES.size * Constants.kB * temperature

        totals = np.zeros(3)
        for _ in range(samples):
            modes_q = rng.standard_normal((P, MASSES.size, 3)) * sigma_q.T[:, :, None]
            modes_p = rng.standard_normal((P, MASSES.size, 3)) * sigma_p.T[:, :, None]
            bead_r = mode_to_bead(modes_q, matrix)
            bead_p = mode_to_bead(modes_p, matrix)

            forces = -k_spring * bead_r
            packet = BeadForcePacket(
                forces=forces,
                energy=0.5 * k_spring * np.sum(bead_r**2, axis=(1, 2)),
                virial=np.einsum("bna,bnc->bac", bead_r, forces),
                available=frozenset({FORCES, POTENTIAL_ENERGY, VIRIAL}),
                P=P,
                N=MASSES.size,
            )
            extension = _make_system(P)[1]
            extension.bead_r = bead_r
            extension.bead_p = bead_p
            state = SimpleNamespace(
                r=bead_r.mean(axis=0), p=bead_p.mean(axis=0), m=MASSES.copy(),
                volume=np.array(1e5), N=MASSES.size,
                get_extension=lambda name, required=False, _e=extension: _e,
            )
            ensemble = PIMDBase(
                SimpleNamespace(
                    properties=(FORCES, POTENTIAL_ENERGY, VIRIAL),
                    compute=lambda s, c, _p=packet: _p,
                )
            )
            values = ensemble.get_estimators(
                state, SimpleNamespace(target_temp=temperature)
            )
            totals += [values["K_vir"], values["K_cv"], values["K_prim"]]

        measured = totals / samples / target
        for value, want, name in zip(
            measured, expected, ("K_vir", "K_cv", "K_prim")
        ):
            assert math.isclose(value, want, rel_tol=0.02), (
                f"{name}: {value:.4f} vs {want:.4f}"
            )

    def test_reference_is_not_the_classical_value(self):
        """A guard against "fixing" the test by asserting 1.0."""
        expected = self._analytic(8, 300.0, 2.0, MASSES)
        assert all(value > 1.2 for value in expected)
        assert math.isclose(expected[0], expected[1], rel_tol=1e-12)


class TestPIMDNVT:
    """The NVT ensemble: composition and actual temperature control.

    The operator list is the NVE sequence wrapped in the Langevin operator at both
    ends, so the thermostat acts on half steps.  The thermalisation check uses a
    deliberately soft physical potential: with ``k = 2e-3`` the oscillator has
    ``beta*hbar*omega ~ 0.1``, so the finite-P bias is small and the classical
    target ``1.5*N*k_B*T`` is the right yardstick.  The stiff default
    (``beta*hbar*omega ~ 3.5``) is used elsewhere to measure that bias, not to
    test the thermostat.

    算子序列是 NVE 序列两端各加一个 Langevin；恒温作用在半步上。热化检验刻意用很软的物理势：
    ``k = 2e-3`` 时 ``beta*hbar*omega ~ 0.1``，有限 P 偏差很小，经典值 ``1.5*N*k_B*T``
    才是合适的参照。默认的硬势（``beta*hbar*omega ~ 3.5``）用于测量那个偏差，不是用来检验
    恒温器的。
    """

    def test_operator_composition(self):
        from pydyn.dynamics.pimd.ensembles import PIMDNVT

        state, _ = _make_system(4)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNVT(evaluator, tau=0.05)
        list_ = ensemble.op_list
        assert len(list_) == 8
        # The thermostat brackets the step and carries the half-step weight.
        assert list_[0][0] is ensemble.thermostat and list_[0][1] == 0.5
        assert list_[-1][0] is ensemble.thermostat and list_[-1][1] == 0.5
        assert list_[1][1] == 0.5 and list_[-2][1] == 0.5
        # The middle is the NVE kernel: drift, propagation, drift, propagation.
        assert list_[2][1] == 0.5 and list_[3][1] == 0.5

    def test_holds_the_declared_temperature(self):
        from pydyn.dynamics.pimd.ensembles import PIMDNVT

        P, temperature, soft_k = 8, 300.0, 2e-3
        state, extension = _make_system(P, amplitude=0.05, seed=5)
        evaluator = BeadForceEvaluator(
            HarmonicProvider(k=soft_k), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNVT(
            evaluator, tau=0.05, rng=np.random.default_rng(13)
        )
        context = _context(temperature)

        dt = 0.0005
        for _ in range(4000):
            ensemble.step(state, context, dt)

        matrix = build_mode_matrix(P, xp=np)
        moments = np.zeros(P)
        kinetic = 0.0
        samples = 8000
        for _ in range(samples):
            ensemble.step(state, context, dt)
            moments += np.mean(
                bead_to_mode(extension.bead_p, matrix) ** 2
                / MASSES[None, :, None],
                axis=(1, 2),
            )
            kinetic += ensemble.get_estimators(state, context)["K_cv"]
        moments /= samples
        kinetic /= samples

        target = 1.5 * N_ATOMS * Constants.kB * temperature
        # Every mode, the centroid included, sits at k_B*T_eff.
        assert np.allclose(
            moments / (Constants.kB * (P * temperature) * Constants.e_to_mv2),
            1.0, rtol=0.1,
        ), moments / (Constants.kB * (P * temperature) * Constants.e_to_mv2)
        # Near-classical potential, so the physical kinetic energy matches.
        assert math.isclose(kinetic, target, rel_tol=0.05)


class TestEntryGuard:
    """The entry check must not certify a state it rejected.

    The first version set its "already checked" flag *before* validating, so a
    caller could retry the identical illegal state and walk straight into
    integration -- the first kick would then restore the momentum the driver's
    constraint had removed.  Publishing after success is the whole point.

    入口检查不能认证它拒绝过的状态。第一版在校验**之前**置位"已检查"，于是调用方把同样的
    非法状态重试一次就能直接进入积分——首个力踢会把 driver 约束去掉的动量恢复回来。先成功后
    发布才是关键。
    """

    @staticmethod
    def _ensemble():
        from pydyn.dynamics.pimd.ensembles import PIMDNVE

        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        return PIMDNVE(evaluator)

    def test_rejected_state_stays_rejected_on_retry(self):
        state, extension = _make_system(2)
        state.p = state.p + 1.0          # desynchronise without fixing the beads
        ensemble = self._ensemble()
        for attempt in range(2):
            with pytest.raises(ValueError, match="disagree"):
                ensemble.step(state, _context(), 0.0005)

    def test_consistent_state_passes(self):
        state, extension = _make_system(2)
        ensemble = self._ensemble()
        ensemble.step(state, _context(), 0.0005)
        assert extension.centroid_mismatch(state) == (0.0, 0.0)

    def test_a_new_state_gets_its_own_check(self):
        """The flag is bound to the state object, not to the instance forever."""
        consistent, _ = _make_system(2)
        ensemble = self._ensemble()
        ensemble.step(consistent, _context(), 0.0005)

        broken, _ = _make_system(2, seed=6)
        broken.p = broken.p + 1.0
        with pytest.raises(ValueError, match="disagree"):
            ensemble.step(broken, _context(), 0.0005)


class TestConstraintSupport:
    """Only the exact built-in constraint may run, and only after pre-checking."""

    @staticmethod
    def _ensemble():
        from pydyn.dynamics.pimd.ensembles import PIMDNVE

        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        return PIMDNVE(evaluator)

    def test_subclass_with_a_different_apply_is_rejected(self):
        """``isinstance`` would accept this; the exact type check must not."""
        from pydyn.constraints import RemoveCOMMomentum

        class Sneaky(RemoveCOMMomentum):
            def apply(self, state, context):
                state.box = state.box * 2.0

        state, _ = _make_system(2)
        context = SimpleNamespace(target_temp=300.0, constraints=(Sneaky(),))
        with pytest.raises(NotImplementedError, match="not supported by the PIMD ensembles"):
            self._ensemble().step(state, context, 0.0005)

    def test_instance_level_apply_override_is_rejected(self):
        from pydyn.constraints import RemoveCOMMomentum

        constraint = RemoveCOMMomentum()
        constraint.apply = lambda state, context: None      # instance attribute
        state, _ = _make_system(2)
        context = SimpleNamespace(target_temp=300.0, constraints=(constraint,))
        with pytest.raises(NotImplementedError, match="overrides apply"):
            self._ensemble().step(state, context, 0.0005)

    def test_rejection_happens_before_any_integration_write(self):
        """The state must be untouched when an unsupported constraint appears."""
        from pydyn.constraints import RemoveCOMMomentum

        class Sneaky(RemoveCOMMomentum):
            def apply(self, state, context):
                state.box = state.box * 2.0

        state, extension = _make_system(2)
        before_r = extension.bead_r.copy()
        before_box = state.box.copy()
        context = SimpleNamespace(target_temp=300.0, constraints=(Sneaky(),))

        with pytest.raises(NotImplementedError):
            self._ensemble().step(state, context, 0.0005)

        assert np.array_equal(extension.bead_r, before_r)
        assert np.array_equal(state.box, before_box)

    def test_the_built_in_constraint_still_works(self):
        from pydyn.constraints import RemoveCOMMomentum

        state, extension = _make_system(2)
        extension.broadcast_centroid(state, p=np.ones((N_ATOMS, 3)))
        context = SimpleNamespace(
            target_temp=300.0, constraints=(RemoveCOMMomentum(),)
        )
        self._ensemble().step(state, context, 0.0005)
        assert np.max(np.abs(state.p.sum(axis=0))) < 1e-12
        assert extension.centroid_mismatch(state) == (0.0, 0.0)


class TestDriverIntegrationHooks:
    """The two hooks the driver calls around constraint application.

    The roadmap asks for one adapter used by both the initialization path and the
    step boundary, and for an external write to invalidate the entry certification
    rather than being waved through by a state identity cached once.

    路线要求初始化与步边界共用同一适配，且外部写入必须使入口认证失效，而不是靠只缓存一次的
    state 身份放行。
    """

    @staticmethod
    def _ensemble():
        from pydyn.dynamics.pimd.ensembles import PIMDNVE

        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        return PIMDNVE(evaluator)

    def test_check_constraints_runs_before_anything_is_applied(self):
        """The driver calls this first, so a bad config never touches the state."""
        class Sneaky:
            applied = 0

            def apply(self, state, context):
                Sneaky.applied += 1

        state, extension = _make_system(2)
        before = extension.bead_r.copy()
        with pytest.raises(NotImplementedError):
            self._ensemble().check_constraints([Sneaky()])
        assert Sneaky.applied == 0
        assert np.array_equal(extension.bead_r, before)

    def test_reconcile_broadcasts_the_projected_centroid(self):
        """After the driver applies a COM constraint, beads must follow state.p."""
        state, extension = _make_system(2)
        extension.broadcast_centroid(state, p=np.ones((N_ATOMS, 3)))
        state.p = state.p - state.p.mean(axis=0)      # what the constraint does
        assert extension.centroid_mismatch(state)[1] > 0.0

        self._ensemble().reconcile_after_constraints(
            state, SimpleNamespace(target_temp=300.0, constraints=())
        )
        assert extension.centroid_mismatch(state) == (0.0, 0.0)

    def test_an_external_write_between_steps_is_caught(self):
        """Certifying a state object once would wave this through."""
        state, extension = _make_system(2)
        ensemble = self._ensemble()
        ensemble.step(state, _context(), 0.0005)

        state.p = state.p + 1.0                       # external write
        with pytest.raises(ValueError, match="disagree"):
            ensemble.step(state, _context(), 0.0005)


@pytest.mark.parametrize("mass", [0.0, -1.0, np.nan])
def test_invalid_live_mass_fails_before_thermostat_or_force(mass):
    from pydyn.dynamics import PIMDNVT

    state, beads = _make_system(2)
    provider = HarmonicProvider()
    ensemble = PIMDNVT(BeadForceEvaluator(provider, (FORCES,)), seed=1)
    momenta = beads.bead_p.copy()
    state.m[0] = mass
    with pytest.raises(ValueError, match="mass"):
        ensemble.step(state, _context(), 0.0005)
    np.testing.assert_array_equal(beads.bead_p, momenta)
    assert ensemble.thermostat.draws == provider.calls == 0
