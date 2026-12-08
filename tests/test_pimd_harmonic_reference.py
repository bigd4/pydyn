"""Finite-P reference from an analytically solvable system.
可解析体系的有限 P 参考。

A harmonic oscillator has
a closed-form bead distribution, so the finite-P expectation and the P -> infinity
quantum value are both known.

H 体系上的 P 扫描只能得出"未收敛"：没有独立参照就无从判断数值是否**正确**。谐振子的 bead
分布有闭式，因此有限 P 期望与 P→∞ 量子值都已知。

Conventions, as clarified by the review / 约定（按审阅的澄清）::

    C  = e_to_mv2                        [eV*ps^2/amu -> Angstrom^2]
    kappa = m*Omega^2 / C                [eV/Angstrom^2]  <-- NOT m*Omega^2
    omega_k = (P/(beta*hbar)) * sqrt(lambda_k),  lambda_k = 4*sin^2(pi*k/P)

    Var(Q_k) = P*C / (beta*m*(Omega^2 + omega_k^2))
    Var(q_c) = Var(Q_0)/P = 1/(beta*kappa)
    <q^2>_P  = (1/P) * sum_k Var(Q_k)
    K_cv,P   = kappa * <q^2>_P / 2                      (per Cartesian component)
    K_prim,P = K_cv,P                                   (equal for a harmonic system)

    <q^2>_inf = C*hbar/(2*m*Omega) * coth(x/2)
    K_inf     = hbar*Omega/4 * coth(x/2),   x = beta*hbar*Omega

"""

import math

import numpy as np
import pytest

from pydyn.constants import Constants
from pydyn.dynamics.pimd.estimators import kinetic_cv
from pydyn.dynamics.pimd.ringpolymer import mode_frequencies

TEMPERATURE = 300.0
BETA = 1.0 / (Constants.kB * TEMPERATURE)
MASS = 1.008
C = Constants.e_to_mv2


def _omega(beta_hbar_omega):
    """Angular frequency in 1/ps for a requested ``beta*hbar*Omega``."""
    return beta_hbar_omega / (BETA * Constants.hbar)


def _kappa(omega):
    """Spring constant in eV/Angstrom^2; ``m*Omega^2`` alone is not eV/Angstrom^2."""
    return MASS * omega**2 / C


def _mode_variances(P, omega):
    """``Var(Q_k)`` in Angstrom^2, per Cartesian component."""
    spring = np.asarray(mode_frequencies(P, TEMPERATURE, xp=np), dtype=float)
    return P * C / (BETA * MASS * (omega**2 + spring**2))


def _mean_square_closed_form(P, omega):
    """``<q^2>_P`` from the independent closed form (the review's expression)."""
    x = BETA * Constants.hbar * omega
    a = math.asinh(x / (2.0 * P))
    return (
        C * Constants.hbar / (2.0 * MASS * omega)
        * (1.0 / math.tanh(P * a))
        / math.sqrt(1.0 + (x / (2.0 * P)) ** 2)
    )


def _exact_quantum(omega):
    """``<q^2>_inf`` and ``K_inf`` per Cartesian component."""
    x = BETA * Constants.hbar * omega
    mean_square = C * Constants.hbar / (2.0 * MASS * omega) / math.tanh(x / 2.0)
    kinetic = Constants.hbar * omega / 4.0 / math.tanh(x / 2.0)
    return mean_square, kinetic


def test_the_mode_sum_matches_the_closed_form():
    """Two independent routes to ``<q^2>_P`` must agree."""
    for quantumness in (0.5, 1.0, 5.0, 20.0):
        omega = _omega(quantumness)
        for P in (2, 8, 16, 64, 256):
            summed = _mode_variances(P, omega).sum() / P
            closed = _mean_square_closed_form(P, omega)
            assert summed == pytest.approx(closed, rel=1e-12), (
                f"P={P}, beta*hbar*Omega={quantumness}: mode sum {summed:.12e} vs "
                f"closed form {closed:.12e}"
            )


def test_the_production_estimator_reproduces_the_finite_p_value():
    """``kinetic_cv`` on the exact moment must return ``kappa*<q^2>_P/2``."""
    N_ATOMS = 3
    for quantumness in (1.0, 5.0, 20.0):
        omega = _omega(quantumness)
        kappa = _kappa(omega)
        for P in (8, 16, 64):
            mean_square = _mode_variances(P, omega).sum() / P
            centroid_square = _mode_variances(P, omega)[0] / P
            # Three Cartesian components per atom, independent and identical.
            virial = 3.0 * N_ATOMS * (-kappa * P * (mean_square - centroid_square))
            measured = kinetic_cv(P, TEMPERATURE, N_ATOMS, virial)
            expected = 3.0 * N_ATOMS * kappa * mean_square / 2.0
            assert measured == pytest.approx(expected, rel=1e-12), (
                f"P={P}, beta*hbar*Omega={quantumness}: estimator {measured:.10f} eV "
                f"vs analytic {expected:.10f} eV"
            )


def test_strongly_quantum_kinetic_approaches_the_continuum_limit():
    """At beta*hbar*Omega=20, P=8 is 0.6247 of the quantum limit, not 0.312."""
    omega = _omega(20.0)
    kappa = _kappa(omega)
    _, kinetic_inf = _exact_quantum(omega)
    ratios = {
        P: kappa * (_mode_variances(P, omega).sum() / P) / 2.0 / kinetic_inf
        for P in (8, 16, 64, 256)
    }
    assert ratios[8] == pytest.approx(0.624695, abs=5e-6)
    assert ratios[16] == pytest.approx(0.847998, abs=5e-6)
    assert ratios[64] == pytest.approx(0.988012, abs=5e-6)
    assert ratios[256] == pytest.approx(0.999238, abs=5e-6)

    # Monotone approach to the limit.
    sizes = sorted(ratios)
    assert all(
        ratios[a] < ratios[b] for a, b in zip(sizes, sizes[1:])
    ), ratios


@pytest.mark.parametrize("quantumness", [0.5, 1.0, 5.0, 20.0])
def test_convergence_needs_larger_p_when_the_system_is_more_quantum(quantumness):
    """A strongly quantum *harmonic model* needs a larger P.

    This is a statement about the model, not a proof that every error source in the
    measured material has been accounted for -- the harmonic reference isolates the
    Trotter discretisation only.

    这是关于**模型**的陈述，不是"实测材料的所有误差来源都已排除"的证据——谐振参考只隔离
    Trotter 离散化这一项。
    """
    omega = _omega(quantumness)
    kappa = _kappa(omega)
    _, kinetic_inf = _exact_quantum(omega)
    at_64 = kappa * (_mode_variances(64, omega).sum() / 64) / 2.0 / kinetic_inf
    if quantumness >= 20.0:
        assert at_64 < 0.995, at_64      # still short of the limit at P=64
    elif quantumness <= 1.0:
        assert at_64 > 0.999, at_64      # already converged at P=64


def test_the_classical_estimate_is_wrong_when_quantum():
    """``1.5*k_B*T`` is the classical limit and must not be mistaken for the answer."""
    omega = _omega(20.0)
    _, kinetic_inf = _exact_quantum(omega)
    classical = 0.5 * Constants.kB * TEMPERATURE
    assert kinetic_inf / classical > 5.0


@pytest.mark.parametrize("kind", ["exact", "cayley"])
def test_stationary_nvt_kinetic_matches_finite_p_harmonic(kind, numpy_state):
    """Measure the exact stationary covariance of the implemented NVT step.

    Each Cartesian component of a harmonic ring has the same linear map. Probe
    one component with basis vectors for both the state and the two noise draws,
    then integrate the quadratic energy estimators against its covariance.
    """
    from pydyn import State
    from pydyn.dynamics import BeadForceEvaluator, PIMDNVT
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.state import RingPolymerExtension
    from tests.test_pimd_ops import HarmonicProvider, _context

    P = 4
    omega = _omega(5.)
    state = State(r=np.zeros((1, 3)), p=np.zeros((1, 3)), m=np.array([MASS]),
                  box=np.eye(3), atomic_number=np.array([1]), pbc=np.ones(3, dtype=bool))
    beads = RingPolymerExtension(P=P, bead_r=np.zeros((P, 1, 3)), bead_p=np.zeros((P, 1, 3)))
    state.register_extension(beads)
    evaluator = BeadForceEvaluator(HarmonicProvider(_kappa(omega)), (FORCES, POTENTIAL_ENERGY, VIRIAL))
    ensemble = PIMDNVT(evaluator, kind=kind)
    context = _context(TEMPERATURE)

    def load(vector):
        beads.bead_r[:, 0, :] = vector[:P, None]
        beads.bead_p[:, 0, :] = vector[P:, None]
        beads.sync_from_beads(state)

    class Noise:
        def __init__(self, vector):
            self.draws = iter(vector.reshape(2, P))

        def standard_normal(self, shape):
            return np.broadcast_to(next(self.draws)[:, None, None], shape)

    def step(vector, noise):
        load(vector)
        ensemble.thermostat.rng = Noise(noise)
        ensemble.step(state, context, dt=0.00005)
        return np.concatenate((beads.bead_r[:, 0, 0], beads.bead_p[:, 0, 0]))

    zero = np.zeros(2 * P)
    basis = np.eye(2 * P)
    A = np.column_stack([step(e, zero) for e in basis])
    B = np.column_stack([step(zero, e) for e in basis])
    # Stationarity solves S = A S A.T + B B.T for unit variance noise.
    assert max(abs(np.linalg.eigvals(A))) < 1
    S = np.linalg.solve(np.eye(A.size) - np.kron(A, A), (B @ B.T).ravel()).reshape(A.shape)

    # The equally weighted columns reproduce S exactly for quadratic estimators.
    estimates = []
    for sample in np.sqrt(2 * P) * np.linalg.cholesky(S).T:
        load(sample)
        values = ensemble.get_estimators(state, context)
        estimates.append([values["K_cv"], values["K_prim"]])
    exact = 1.5 * _kappa(omega) * _mean_square_closed_form(P, omega)
    assert exact > 2 * (1.5 * Constants.kB * TEMPERATURE)
    # The O(dt^2) bias of the splitting is retained in the measured covariance.
    np.testing.assert_allclose(np.mean(estimates, axis=0), exact, rtol=1.e-4)
