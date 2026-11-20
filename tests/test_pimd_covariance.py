"""CPU reference for the finite-timestep stationary distribution.
有限时间步稳态分布的 CPU 参考。

The question this answers: when a finite-timestep PIMD run shows ``K_prim`` and
``K_cv`` disagreeing by a few percent, is that an implementation error or the
expected consequence of the integrator not sampling the canonical distribution?

Everything here is linear algebra on a harmonic ring, so it is exact and needs no
GPU.  The decisive check is that feeding the estimators the *canonical* covariance
makes them agree identically -- so a normalisation error would show up as a
non-zero gap there -- while feeding them the *discrete* stationary covariance
produces a gap of the observed sign and ``O(dt^2)`` scaling.

这里要回答的是：有限 dt 下 ``K_prim`` 与 ``K_cv`` 差几个百分点，是实现错误，还是积分器没有
采到正则分布的必然结果？全部是谐振环上的线性代数，精确且无需 GPU。
决定性检查是：喂**正则**协方差时两者必须完全相同（因此归一化错误会在那里暴露），
喂**离散稳态**协方差时则产生观测到的符号与 ``O(dt²)`` 标度。
"""

import math

import numpy as np
import pytest

from pydyn.constants import Constants
from tests.gpu_checks._covariance import (
    canonical_covariance,
    induced_estimator_gap,
    relative_quadrature_error,
    stationary_covariance,
)

OMEGA = 628.4          # fastest mode at P=8, T=300
MASS = 1.0
SPRING = 2.0           # eV/Angstrom^2
RATE = 628.4           # PILE damping for that mode
TEMPERATURE = 300.0


class TestStationaryCovariance:
    def test_discrete_stationarity_differs_from_canonical(self):
        """If it did not differ, a finite-dt estimator comparison would be moot."""
        effective = 2.0 * TEMPERATURE
        discrete = stationary_covariance(
            OMEGA, MASS, 5e-4, SPRING, RATE, effective
        )
        exact = canonical_covariance(OMEGA, MASS, SPRING, effective)
        assert not np.allclose(discrete, exact, rtol=1e-3)
        assert np.all(np.diag(discrete) > 0.0)

    def test_deviation_is_second_order(self):
        """The quadrature error must fall as dt^2, confirming the mechanism."""
        dts = np.array([5e-4, 2.5e-4, 1.25e-4])
        errors = np.array([
            relative_quadrature_error(
                dt, OMEGA, MASS, SPRING, RATE, TEMPERATURE
            )
            for dt in dts
        ])
        assert np.all(errors > 0.0)
        order = np.polyfit(np.log(dts), np.log(errors), 1)[0]
        assert 1.8 < order < 2.2, order

    def test_smaller_dt_converges_to_canonical(self):
        effective = 2.0 * TEMPERATURE
        exact = canonical_covariance(OMEGA, MASS, SPRING, effective)
        coarse = stationary_covariance(
            OMEGA, MASS, 5e-4, SPRING, RATE, effective
        )
        fine = stationary_covariance(
            OMEGA, MASS, 5e-6, SPRING, RATE, effective
        )
        assert abs(fine[0, 0] / exact[0, 0] - 1.0) < abs(
            coarse[0, 0] / exact[0, 0] - 1.0
        )


class TestInducedEstimatorGap:
    def test_canonical_input_gives_no_gap(self):
        """This is the normalisation check: the two formulas share a mean.

        A coefficient error in either estimator would show up here as a non-zero
        gap, independently of any timestep.
        """
        _, canonical_gap = induced_estimator_gap(
            8, TEMPERATURE, MASS, SPRING, 5e-4, RATE
        )
        assert abs(canonical_gap) < 1e-12

    def test_discrete_input_produces_the_observed_sign(self):
        discrete_gap, _ = induced_estimator_gap(
            8, TEMPERATURE, MASS, SPRING, 5e-4, RATE
        )
        # The GPU runs showed K_prim below K_cv at every dt.
        assert discrete_gap < 0.0

    def test_discrete_gap_scales_as_dt_squared(self):
        gaps = [
            induced_estimator_gap(8, TEMPERATURE, MASS, SPRING, dt, RATE)[0]
            for dt in (5e-4, 2.5e-4, 1.25e-4)
        ]
        ratios = [gaps[i] / gaps[i + 1] for i in range(2)]
        for ratio in ratios:
            assert 3.0 < ratio < 5.0, ratios

    def test_discrete_gap_is_the_right_order_of_magnitude(self):
        """Same sign, same scaling, system-dependent coefficient.

        The reference is a harmonic ring with m=1, k=2; the real system is
        anharmonic with several masses, so the coefficient of the dt^2 term need
        not match.  What must match is the mechanism.
        """
        discrete_gap, _ = induced_estimator_gap(
            8, TEMPERATURE, MASS, SPRING, 5e-4, RATE
        )
        observed = -0.0689      # P=8, dt=0.5 fs, from job 140936 series
        assert 0.02 < abs(discrete_gap) / abs(observed) < 1.0
