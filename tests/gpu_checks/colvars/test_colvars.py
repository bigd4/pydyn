"""The coordination CV and its restraint, checked against finite differences.

The CV itself is demonstration grade -- production keeps its own copy.  What is tested
here is that the *restraint* turns a CV into a correct force and energy, because that is
what the centroid-bias path consumes.

CV 本身是示例级的（生产用自己的那份）。这里测的是**约束**把一个 CV 变成正确的力与能量，
因为质心偏置路径消费的是这个。
"""

import numpy as np
import pytest
import torch

from pydyn.bias.base.switch import LessThanCubic
from pydyn.bias.colvars import (
    CoordinationRestraint,
    GaussianBead,
    MolecularCount,
)


def _square(n=4, spacing=0.9):
    """A small square lattice of atoms, plus a directed pair list."""
    positions = []
    for a in range(n):
        for b in range(n):
            positions.append([a * spacing, b * spacing, 0.0])
    pos = torch.tensor(positions, dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64) * (n * spacing * 4.0)
    pairs = [
        (i, j)
        for i in range(len(positions))
        for j in range(len(positions))
        if i != j
    ]
    side = torch.tensor(pairs, dtype=torch.long)
    return pos, cell, side


class TestGaussianBead:
    def test_width_follows_plumed(self):
        """width = SMEAR*(UPPER-LOWER) = 0.2*0.4 = 0.08, not SMEAR itself."""
        bead = GaussianBead(0.8, 1.2, 0.2)
        assert bead.width == pytest.approx(0.08)

    def test_the_window_edges_are_half_and_the_middle_is_near_one(self):
        """A HistogramBead is not a flat window: edges 0.5, middle just under 1.

        Asserting a plateau above 0.99 was my own mistake -- it assumes a rectangle.
        The bead is the difference of two erf terms, so at the window edges the weight is
        exactly 0.5 and it rises smoothly to ~0.988 in the middle for this width.

        HistogramBead 不是平顶窗：边缘 0.5，中间略低于 1。断言">0.99 平台"是我自己的错，
        那是矩形窗的直觉。它是两个 erf 之差，边界恰为 0.5，中心平滑升到 ~0.988。
        """
        bead = GaussianBead(0.8, 1.2, 0.2)
        edges = bead(torch.tensor([0.8, 1.2], dtype=torch.float64))
        middle = bead(torch.tensor([1.0], dtype=torch.float64))
        assert np.allclose(edges.numpy(), 0.5, atol=1e-12)
        assert float(middle) == pytest.approx(0.98758, abs=1e-4)
        # And it must not be flat: a rectangle would give the same value everywhere.
        assert float(middle) > float(edges[0])

    def test_it_is_not_a_centred_gaussian(self):
        """The mistake this exists to prevent: a centred Gaussian differs a lot."""
        bead = GaussianBead(0.8, 1.2, 0.2)
        x = torch.tensor([0.9], dtype=torch.float64)
        plumed = float(bead(x))
        # A "0.5 +- 0.2" centred Gaussian would give a very different weight here.
        centred = float(torch.exp(-0.5 * ((x - 1.0) / 0.2) ** 2) / (0.2 * (2 * np.pi) ** 0.5))
        assert abs(plumed - centred) > 0.1 * max(plumed, centred)

    def test_outside_the_window_it_is_zero(self):
        bead = GaussianBead(0.8, 1.2, 0.2)
        out = bead(torch.tensor([0.1, 2.0], dtype=torch.float64))
        assert np.allclose(out.numpy(), 0.0, atol=1e-6)


class TestMolecularCount:
    def test_the_switch_is_a_ramp_not_a_step(self):
        """LessThanCubic(0.8,1.1) at 0.9 A is in the transition region, not 0 or 1."""
        switch = LessThanCubic(0.8, 1.1)
        value = float(switch(torch.tensor([0.9], dtype=torch.float64)))
        assert 0.0 < value < 1.0

    def test_it_counts_rather_than_averages_by_default(self):
        pos, cell, side = _square()
        cv = MolecularCount(16, LessThanCubic(0.8, 1.1), normalize=False)
        counted = float(cv(pos, cell, side))
        averaged = float(
            MolecularCount(16, LessThanCubic(0.8, 1.1), normalize=True)(pos, cell, side)
        )
        assert counted == pytest.approx(averaged * 16)

    def test_a_half_pair_list_is_refused_before_it_halves_the_cv(self):
        """The silent failure this guard exists for."""
        pos, cell, _side = _square()
        half = torch.tensor(
            [(i, j) for i in range(16) for j in range(i + 1, 16)], dtype=torch.long
        )
        cv = MolecularCount(16, LessThanCubic(0.8, 1.1))
        with pytest.raises(ValueError, match="not directed"):
            cv(pos, cell, half)

    def test_normalised_values_stay_inside_the_unit_interval(self):
        pos, cell, side = _square()
        value = float(
            MolecularCount(16, LessThanCubic(0.8, 1.1), normalize=True)(pos, cell, side)
        )
        assert 0.0 <= value <= 1.0


class TestCoordinationRestraint:
    def test_from_sigma_sets_kappa_from_the_width(self):
        """kappa = kT/sigma^2, the way a window is actually planned."""
        cv = MolecularCount(16, LessThanCubic(0.8, 1.1))
        restraint = CoordinationRestraint.from_sigma(cv, target=10.0, sigma=5.0,
                                                     temperature=1400.0)
        kT = 8.617333262e-5 * 1400.0
        assert restraint.kappa == pytest.approx(kT / 25.0)

    def test_a_zero_or_negative_kappa_is_refused(self):
        cv = MolecularCount(16, LessThanCubic(0.8, 1.1))
        with pytest.raises(ValueError, match="kappa must be positive"):
            CoordinationRestraint(cv, target=1.0, kappa=0.0)

    def test_energy_is_half_kappa_delta_squared(self):
        pos, cell, side = _square()
        cv = MolecularCount(16, LessThanCubic(0.8, 1.1))
        target, kappa = 1.0, 0.02
        restraint = CoordinationRestraint(cv, target=target, kappa=kappa)
        out = restraint.evaluate(pos.numpy(), cell.numpy(), side.numpy())
        delta = out["cv"] - target
        assert out["energy"] == pytest.approx(0.5 * kappa * delta * delta, rel=1e-12)

    def test_forces_match_a_finite_difference_of_the_energy(self):
        """The check that matters: dV/dq must be the force handed to the kick.

        A centred Gaussian or a missing chain-rule factor would both pass an energy test
        and fail here.

        真正要紧的检查：dV/dq 必须是交给 kick 的力。中心高斯或漏掉链式因子都能通过能量测试，
        却在这里失败。
        """
        pos, cell, side = _square()
        cv = MolecularCount(16, LessThanCubic(0.8, 1.1))
        restraint = CoordinationRestraint(cv, target=1.0, kappa=0.02)
        analytic = restraint.evaluate(pos.numpy(), cell.numpy(), side.numpy())["forces"]

        step = 1e-6
        numeric = np.zeros_like(analytic)
        for atom in range(pos.shape[0]):
            for axis in range(3):
                moved = pos.numpy().copy()
                moved[atom, axis] += step
                plus = restraint.evaluate(moved, cell.numpy(), side.numpy())["energy"]
                moved[atom, axis] -= 2 * step
                minus = restraint.evaluate(moved, cell.numpy(), side.numpy())["energy"]
                numeric[atom, axis] = -(plus - minus) / (2 * step)

        assert np.allclose(analytic, numeric, atol=2e-6, rtol=1e-5)

    def test_a_stiff_spring_is_flagged_at_the_failure_scale(self):
        """The 47 keV accident: kappa=1.0 on a 256-atom system."""
        pos, cell, side = _square()
        cv = MolecularCount(16, LessThanCubic(0.8, 1.1))
        restraint = CoordinationRestraint(cv, target=120.0, kappa=1.0)
        out = restraint.evaluate(pos.numpy(), cell.numpy(), side.numpy())
        assert out["energy"] > 10.0
        assert "too stiff" in (restraint.warning() or "")

    def test_a_sensible_spring_is_not_flagged(self):
        pos, cell, side = _square()
        cv = MolecularCount(16, LessThanCubic(0.8, 1.1))
        value = float(cv(pos, cell, side))
        restraint = CoordinationRestraint.from_sigma(
            cv, target=value, sigma=5.0, temperature=1400.0
        )
        restraint.evaluate(pos.numpy(), cell.numpy(), side.numpy())
        assert restraint.warning() is None


def _directed_pairs_within(positions, cell, cutoff):
    """A minimal directed pair list for a small periodic system.

    Stands in for the engine's neighbour machinery, which is what production uses.  The
    point of the test is the interface, not this loop: the bias receives the pairs it
    needs and nothing more, and the list is directed by construction.

    小周期系统的最小有向对表，替代生产用的引擎邻居机制。这里测的是接口——偏置拿到它需要的
    对表，且构造上就是有向的。
    """
    import numpy as np

    pos = np.asarray(positions, dtype=float)
    cell = np.asarray(cell, dtype=float)
    lengths = np.diag(cell)
    n = pos.shape[0]
    pairs = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = pos[j] - pos[i]
            d -= np.rint(d / lengths) * lengths
            if float(np.dot(d, d)) < cutoff * cutoff:
                pairs.append((i, j))
    return np.asarray(pairs, dtype=np.int64)


class TestRestraintThroughTheCentroidPath:
    """M1: the restraint runs inside a real PIMD driver, on the centroid.

    约束在真实 PIMD driver 里、在质心上运行。
    """

    @staticmethod
    def _build(kappa, target, pairs_provider):
        import numpy as np
        from ase import Atoms

        from pydyn import SimulationContext, state as pydyn_state
        from pydyn.bias.centroid import CentroidBiasBeadEvaluator
        from pydyn.dynamics import (
            BeadForceEvaluator,
            PIMDNVT,
            RingPolymerInitializer,
            Simulation,
        )
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
        from pydyn.state import RingPolymerExtension
        from tests.test_pimd_ops import HarmonicProvider

        atoms = Atoms(
            "H4",
            positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0],
                       [0.0, 0.9, 0.0], [0.9, 0.9, 0.0]],
            cell=np.eye(3) * 12.0, pbc=True,
        )
        with pydyn_state.use_backend("numpy"):
            state = pydyn_state.State().from_atoms(atoms)
            state.register_extension(
                RingPolymerExtension(P=4, T_ref=300.0, nm_factor=np.ones(4))
            )
            context = SimulationContext(target_temp=300.0, constraints=[])
            inner = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            cv = MolecularCount(4, LessThanCubic(0.8, 1.1), normalize=False)
            restraint = CoordinationRestraint(cv, target=target, kappa=kappa)
            wrapped = CentroidBiasBeadEvaluator(
                inner, restraint, pairs_provider=pairs_provider
            )
            simulation = Simulation(
                state, context, 5e-4,
                [RingPolymerInitializer(rng=np.random.default_rng(7))],
                PIMDNVT(wrapped, tau=0.1, seed=7),
            )
            simulation.initialize()
            return state, wrapped, simulation, restraint

    def test_the_cv_and_its_force_reach_the_centroid_kick(self):
        import numpy as np

        def provider(pos, cell):
            return _directed_pairs_within(pos, cell, 1.2)

        from pydyn import state as pydyn_state

        # use_backend restores the previous backend on exit, so the driver work has to
        # happen inside the block or it silently falls back to CuPy and needs a GPU.
        # use_backend 退出时会恢复原后端，因此 driver 的工作必须在块内进行，否则会静默回落到
        # CuPy 并要求 GPU。
        with pydyn_state.use_backend("numpy"):
            state, wrapped, simulation, restraint = self._build(0.02, 1.0, provider)
            packet = wrapped.compute(state, simulation.context, ("forces",))
            forces = np.asarray(packet.forces)
            assert np.abs(forces).max() > 0.0

            out = restraint.evaluate(
                np.asarray(state.r),
                np.asarray(state.box),
                provider(np.asarray(state.r), np.asarray(state.box)),
            )
            assert out["cv"] > 0.0
            assert np.isfinite(out["energy"])

    def test_the_bias_contribution_is_identical_on_every_bead(self):
        """Route B: one centroid force, broadcast -- no internal-mode bias force.

        The *total* force differs between beads because the physics does; only the bias
        part must be uniform, so it is isolated by differencing against an unbiased
        packet at the same geometry.

        总力逐 bead 不同是因为物理力不同；只有偏置部分必须均匀，因此用同一几何下无偏置力包做
        差来分离它。
        """
        import numpy as np

        def provider(pos, cell):
            return _directed_pairs_within(pos, cell, 1.2)

        from pydyn import state as pydyn_state

        with pydyn_state.use_backend("numpy"):
            state, wrapped, simulation, _restraint = self._build(0.02, 1.0, provider)
            biased = np.asarray(
                wrapped.compute(state, simulation.context, ("forces",)).forces
            )
            unbiased = np.asarray(
                wrapped.evaluator.compute(state, simulation.context, ("forces",)).forces
            )
            bias_only = biased - unbiased
            # A bare ``> 0`` would pass on 9e-14 of floating-point dust when the spring is
            # effectively zero, so the threshold is set above the noise floor: the bias
            # must actually move the force by a physically visible amount.
            # 弹簧实际为零时 ``> 0`` 会被 9e-14 的浮点尘埃满足，因此阈值设在噪声之上：
            # 偏置必须真的以可见量级改变力。
            assert np.abs(bias_only).max() > 1e-6, (
                "the bias contributed nothing beyond floating-point noise: "
                f"max {np.abs(bias_only).max():.3e}"
            )
            deviation = bias_only - bias_only.mean(axis=0, keepdims=True)
            assert np.allclose(deviation, 0.0, atol=1e-12)

    def test_the_pairs_provider_sees_the_centroid_not_a_bead(self):
        """The pair list must be built from the centroid geometry.

        Building it from bead 0 instead would look right on a symmetric ring and be wrong
        as soon as the beads are not identical.
        对表必须由质心几何构造。用第 0 个 bead 构造在对称环上看起来正常，但 bead 不同时就错了。
        """
        import numpy as np

        seen = []

        def provider(pos, cell):
            seen.append(np.asarray(pos).copy())
            return _directed_pairs_within(pos, cell, 1.2)

        from pydyn import state as pydyn_state

        with pydyn_state.use_backend("numpy"):
            state, wrapped, simulation, _restraint = self._build(0.02, 1.0, provider)
            wrapped.compute(state, simulation.context, ("forces",))
            assert seen, "the provider was never called"
            centroid = np.asarray(state.r)
            assert np.allclose(seen[-1], centroid)
