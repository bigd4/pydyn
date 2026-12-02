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
from ase import Atoms
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list

from pydyn.bias.base.switch import LessThanCubic
from pydyn.bias.colvars import (
    CartesianPCVectorLB,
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

    @pytest.mark.parametrize(("rows", "message"), [
        ([[0, 0]], "self pair"),
        ([[-1, 1], [1, -1]], "outside"),
        ([[0, 2], [2, 0]], "outside"),
        ([[0.1, 1.0], [1.0, 0.1]], "indices must be integers"),
    ])
    def test_pair_validation(self, rows, message):
        positions = torch.zeros((2, 3), dtype=torch.float64)
        cv = MolecularCount(2, LessThanCubic(0.91, 1.04))
        with pytest.raises(ValueError, match=message):
            cv(positions, None, torch.tensor(rows))

    def test_actual_atom_count_must_match_the_cv_configuration(self):
        cv = MolecularCount(3, LessThanCubic(0.91, 1.04))
        with pytest.raises(ValueError, match=r"expects positions of shape \(3, 3\)"):
            cv(torch.zeros((2, 3)), None, torch.tensor([[0, 1], [1, 0]]))

    def test_sparse_and_empty_tables_keep_isolated_atoms(self):
        positions = torch.tensor([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0], [0.0, 5.0, 0.0]])
        sparse = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32)
        cv = MolecularCount(3, LessThanCubic(0.91, 1.04), lower=0.45, upper=1.35)
        dimer = MolecularCount(2, LessThanCubic(0.91, 1.04), lower=0.45, upper=1.35)
        empty = torch.empty((0, 2), dtype=torch.long)
        torch.testing.assert_close(cv(positions, None, empty), 3 * cv.bead(torch.zeros(1)))
        torch.testing.assert_close(cv(positions, None, sparse),
                                   dimer(positions[:2], None, sparse) + cv.bead(torch.zeros(1)))


class TestCoordinationRestraint:
    def test_rejects_duplicate_directed_pairs_from_extra_periodic_images(self):
        atoms = Atoms("H2", [[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]], cell=[2.15, 8.0, 8.0], pbc=True)
        cv = MolecularCount(2, LessThanCubic(0.91, 1.04), lower=0.45, upper=1.35)
        restraint = CoordinationRestraint(cv, target=0.75, kappa=1.0)
        exact = np.column_stack(neighbor_list("ij", atoms, 1.04))
        padded = np.column_stack(neighbor_list("ij", atoms, 1.25))
        assert len(exact) == 2 and len(padded) == 4
        assert restraint.evaluate(atoms.positions, atoms.cell, exact)["cv"] == pytest.approx(1.449921, abs=1e-6)
        with pytest.raises(ValueError, match="duplicate directed pair"):
            restraint.evaluate(atoms.positions, atoms.cell, padded)

    def test_does_not_truncate_fractional_pair_indices(self):
        pos, cell, pairs = _square(n=2)
        restraint = CoordinationRestraint(MolecularCount(4, LessThanCubic(0.8, 1.1)), 0.75, 1.0)
        with pytest.raises(ValueError, match="indices must be integers"):
            restraint.evaluate(pos.numpy(), cell.numpy(), pairs.numpy() + 0.25)

    def test_custom_cv_receives_pair_rows_in_original_order(self):
        rows = np.array([[1, 0], [0, 0], [1, 0]], dtype=np.int32)

        class CustomCV(torch.nn.Module):
            def forward(self, pos, cell, pairs):
                torch.testing.assert_close(pairs, torch.tensor(rows, dtype=torch.long))
                return (pos[1] - pos[0]).norm()

        restraint = CoordinationRestraint(CustomCV(), target=0.0, kappa=1.0)
        assert restraint.evaluate([[0, 0, 0], [1, 0, 0]], side_array=rows)["cv"] == 1.0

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


def test_plain_torch_cv_reports_the_latest_bias_and_detects_changed_weights():
    from pydyn.bias.centroid import CentroidBiasBeadEvaluator
    from pydyn.dynamics import BeadForceEvaluator
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.state import use_backend
    from tests.test_pimd_ops import HarmonicProvider
    from tests.test_pimd_resume_end_to_end import _atoms, _driver

    class DistanceCV(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

        def forward(self, pos, cell, side_array):
            return self.scale * torch.linalg.vector_norm(pos[1] - pos[0])

    with use_backend("numpy"):
        cv = DistanceCV()
        restraint = CoordinationRestraint(cv, target=0.5, kappa=3.0)
        physical = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        evaluator = CentroidBiasBeadEvaluator(physical, restraint)
        sim, _, beads = _driver(_atoms(), initialize=True, force_evaluator=evaluator)
        sim.step()
        centroid = beads.bead_r.mean(axis=0)
        distance = np.linalg.norm(centroid[1] - centroid[0])
        assert distance > restraint.target

        evaluator.compute(sim.state, sim.conditions)
        report = evaluator.last_evaluation(sim.state)
        assert report["cv"] == pytest.approx(distance, abs=1e-12)
        assert report["energy"] == pytest.approx(
            0.5 * restraint.kappa * (distance - restraint.target)**2, abs=1e-12
        )
        estimators = sim.ensemble.get_estimators(sim.state, sim.conditions)
        assert estimators["CV"] == report["cv"]
        assert estimators["U_bias"] == report["energy"]

        with torch.no_grad():
            cv.scale.fill_(2.0)
        with pytest.raises(ValueError, match="stale"):
            evaluator.last_evaluation(sim.state)
        evaluator.compute(sim.state, sim.conditions)
        updated = evaluator.last_evaluation(sim.state)
        assert updated["cv"] == pytest.approx(2.0 * distance, abs=1e-12)
        assert updated["energy"] == pytest.approx(
            0.5 * restraint.kappa * (2.0 * distance - restraint.target)**2, abs=1e-12
        )


@pytest.mark.parametrize("kind", ["forward", "backward"])
def test_torch_cv_hooks_and_opaque_settings_run_fresh_at_the_same_geometry(kind):
    from types import SimpleNamespace
    from pydyn.bias.centroid import CentroidBiasBeadEvaluator
    from pydyn.dynamics import BeadForceEvaluator
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.state import use_backend
    from tests.test_pimd_ops import HarmonicProvider
    from tests.test_pimd_resume_end_to_end import _atoms, _driver

    class Distance(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.axes = slice(1, 3)
            self.scale = SimpleNamespace(value=1.0)

        def forward(self, pos, cell, pairs):
            return self.scale.value * (pos[1] - pos[0])[self.axes].norm()

    with use_backend("numpy"):
        sim, _, _ = _driver(_atoms(), initialize=True)
        physical = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        cv = Distance()
        wrapper = CentroidBiasBeadEvaluator(physical, CoordinationRestraint(cv, 0.0, 2.0))
        def packet():
            result = wrapper.compute(sim.state, sim.conditions)
            assert wrapper.last_evaluation(sim.state)["cv"] == result.cv
            return result
        bare = physical.compute(sim.state, sim.conditions).forces
        first = packet()
        assert first.cv > 0.5
        cv.scale.value = 1.5
        unhooked = packet()
        assert unhooked.cv == pytest.approx(first.cv * 1.5)
        factor = [2.0]
        if kind == "forward":
            hook = cv.register_forward_hook(lambda module, args, out: factor[0] * out)
        else:
            def adjust(module, grads, output_grads):
                return tuple(None if value is None else factor[0] * value for value in grads)
            hook = cv.register_full_backward_hook(adjust)
        with pytest.raises(ValueError, match="stale"):
            wrapper.last_evaluation(sim.state)
        for scale in (2.0, 3.0):
            factor[0] = scale
            changed = packet()
            cv_ratio = factor[0] if kind == "forward" else 1.0
            assert changed.cv == pytest.approx(unhooked.cv * cv_ratio)
            np.testing.assert_allclose(changed.forces - bare,
                                       (unhooked.forces - bare) * scale * cv_ratio,
                                       rtol=1e-13, atol=1e-13)
        hook.remove()
        with pytest.raises(ValueError, match="stale"):
            wrapper.last_evaluation(sim.state)
        np.testing.assert_array_equal(packet().forces, unhooked.forces)
        cv.axes = slice(0, 1)
        with pytest.raises(ValueError, match="stale"):
            wrapper.last_evaluation(sim.state)


def _dense_triclinic():
    """A dense triclinic cell whose coordination CV is non-zero.

    The CV must be positive for a strain test to mean anything: with CV = 0 both the
    analytic and the numeric virial are ~0 and they agree trivially.  Each pair sits at
    0.85 A so each atom has about one neighbour inside the bead window.

    配位数必须为正，应变测试才有意义：CV=0 时解析与数值维里都约为零，会平凡地一致。
    每对间距 0.85 A，使每个原子在 bead 窗口内约有 1 个邻居。
    """
    import numpy as np

    a = 4.0
    cell = np.array([[a, 0.0, 0.0], [0.30 * a, a, 0.0], [0.15 * a, 0.25 * a, a]])
    frac = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                base = np.array([0.15 + i * 0.45, 0.15 + j * 0.45, 0.15 + k * 0.45])
                frac.append(base)
                frac.append(base + np.array([0.85 / a, 0.0, 0.0]))
    return (np.array(frac) % 1.0) @ cell, cell


def _triclinic_pairs(pos, cell, cutoff=1.3):
    """Independent nearest-image pair list from ASE."""
    delta = pos[None, :, :] - pos[:, None, :]
    _, distance = find_mic(delta.reshape(-1, 3), cell)
    distance = distance.reshape(len(pos), len(pos))
    np.fill_diagonal(distance, np.inf)
    return np.argwhere(distance < cutoff).astype(np.int64)


def _rotated_triclinic():
    """Rotate the dimer forces into shear and move one atom across images."""
    pos, cell = _dense_triclinic()
    rotation = np.array([[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    pos, cell = pos @ rotation, cell @ rotation
    pos[1] += 2 * cell[0] - cell[1]
    return pos, cell


class _WrappedCV(torch.nn.Module):
    def __init__(self, cv):
        super().__init__()
        self.cv = cv

    def forward(self, positions, cell, pairs):
        return self.cv(positions, cell, pairs)


@pytest.mark.parametrize("internal_dtype", [None, "float32"], ids=["fp64", "fp32-internal"])
def test_cartesian_vectors_and_fixed_image_gradients(internal_dtype):
    pos, cell = _rotated_triclinic()
    displacement_pairs = _triclinic_pairs(pos, cell)
    positions = torch.tensor(pos, requires_grad=True)
    cell_tensor = torch.tensor(cell, requires_grad=True)
    pairs = torch.tensor(displacement_pairs)
    vectors = CartesianPCVectorLB(internal_dtype=internal_dtype)(positions, cell_tensor, pairs)
    pos_grad, cell_grad = torch.autograd.grad(vectors.square().sum(), (positions, cell_tensor))

    i, j = displacement_pairs.T
    delta = pos[j] - pos[i]
    expected, _ = find_mic(delta, cell)
    winding = np.rint((delta - expected) @ np.linalg.inv(cell))
    assert np.any(winding != 0)
    expected_pos_grad = np.zeros_like(pos)
    np.add.at(expected_pos_grad, i, -2.0 * expected)
    np.add.at(expected_pos_grad, j, 2.0 * expected)
    expected_cell_grad = -winding.T @ (2.0 * expected)
    tolerance = 1e-5 if internal_dtype == "float32" else 1e-12
    assert vectors.dtype == positions.dtype
    np.testing.assert_allclose(vectors.detach().numpy(), expected, rtol=0, atol=tolerance)
    np.testing.assert_allclose(pos_grad.numpy(), expected_pos_grad, rtol=0, atol=tolerance)
    np.testing.assert_allclose(cell_grad.numpy(), expected_cell_grad, rtol=0, atol=tolerance)


class TestVirialUnderFiniteStrain:
    """Compare the virial with simultaneous strain on positions and the cell."""

    @staticmethod
    def _finite_strain_virial(evaluate, positions, cell):
        step = 1e-6
        numeric = np.zeros((3, 3))
        for index in np.ndindex(3, 3):
            strain = np.zeros((3, 3))
            strain[index] = step
            plus = np.eye(3) + strain
            minus = np.eye(3) - strain
            e_plus = evaluate(positions @ plus, cell @ plus)["energy"]
            e_minus = evaluate(positions @ minus, cell @ minus)["energy"]
            numeric[index] = -(e_plus - e_minus) / (2.0 * step)
        return numeric

    @staticmethod
    def _periodic_restraint(cv, pos, cell):
        pairs = _triclinic_pairs(pos, cell)
        base = float(cv(torch.tensor(pos), torch.tensor(cell), torch.tensor(pairs)))
        return CoordinationRestraint(cv, target=base - 2.0, kappa=0.02)

    def test_wrapped_molecular_count_virial(self):
        pos, cell = _dense_triclinic()
        pairs = _triclinic_pairs(pos, cell)
        cv = MolecularCount(len(pos), LessThanCubic(0.8, 1.1))
        bare = self._periodic_restraint(cv, pos, cell)
        wrapped = CoordinationRestraint(_WrappedCV(cv), target=bare.target, kappa=bare.kappa)

        def evaluate(positions, cell):
            return wrapped.evaluate(positions, cell, _triclinic_pairs(positions, cell))

        packet = evaluate(pos, cell)
        reference = bare.evaluate(pos, cell, pairs)
        assert packet["energy"] == reference["energy"]
        np.testing.assert_array_equal(packet["forces"], reference["forces"])
        np.testing.assert_array_equal(packet["virial"], reference["virial"])
        assert packet["virial"][0, 0] == pytest.approx(0.8705228806731311, abs=1e-8)
        numeric = self._finite_strain_virial(evaluate, pos, cell)
        np.testing.assert_allclose(packet["virial"], numeric, rtol=0.0, atol=1e-8)

    def test_wrapped_molecular_count_and_coordinate_term_have_total_virial(self):
        class MixedCV(torch.nn.Module):
            def __init__(self, cv):
                super().__init__()
                self.wrapped = _WrappedCV(cv)

            def forward(self, positions, cell, pairs):
                separation = positions[-1, 0] - positions[-2, 0]
                return self.wrapped(positions, cell, pairs) + 0.5 * separation

        pos, cell = _rotated_triclinic()
        cv = MixedCV(MolecularCount(len(pos), LessThanCubic(0.8, 1.1)))
        restraint = self._periodic_restraint(cv, pos, cell)

        def evaluate(positions, cell):
            return restraint.evaluate(positions, cell, _triclinic_pairs(positions, cell))

        numeric = self._finite_strain_virial(evaluate, pos, cell)
        assert abs(numeric[0, 1]) > 0.1
        assert abs(numeric[0, 1] - numeric[1, 0]) > 0.01
        np.testing.assert_allclose(evaluate(pos, cell)["virial"], numeric, rtol=0.0, atol=1e-8)

    def test_custom_cv_can_use_cartesian_periodic_vectors(self):
        class MeanPairDistance(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.vectors = CartesianPCVectorLB()

            def forward(self, positions, cell, pairs):
                displacement = self.vectors(positions, cell, pairs)
                return torch.linalg.vector_norm(displacement, dim=1).mean().reshape(1)

        pos, cell = _rotated_triclinic()
        restraint = self._periodic_restraint(MeanPairDistance(), pos, cell)

        def evaluate(positions, cell):
            return restraint.evaluate(positions, cell, _triclinic_pairs(positions, cell))

        numeric = self._finite_strain_virial(evaluate, pos, cell)
        assert abs(numeric[0, 1]) > 0.005
        np.testing.assert_allclose(evaluate(pos, cell)["virial"], numeric, rtol=0.0, atol=1e-8)

    @pytest.mark.parametrize("with_cell", [True, False], ids=["with-cell", "no-cell"])
    def test_coordinate_only_virial(self, with_cell):
        class PairDistance(torch.nn.Module):
            def forward(self, positions, cell, pairs):
                assert positions.dtype == cell.dtype == torch.float64
                return torch.linalg.vector_norm(positions[1] - positions[0]).reshape(1)

        restraint = CoordinationRestraint(PairDistance(), target=0.0, kappa=2.0)
        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

        def evaluate(positions, cell):
            return restraint.evaluate(positions, cell if with_cell else None)

        cell = np.eye(3) * 10.0
        packet = evaluate(pos, cell)
        np.testing.assert_array_equal(
            packet["forces"], [[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]
        )
        assert packet["virial"][0, 0] == pytest.approx(-2.0, abs=1e-8)
        numeric = self._finite_strain_virial(evaluate, pos, cell)
        np.testing.assert_allclose(packet["virial"], numeric, rtol=0.0, atol=1e-8)

    def test_explicit_coordinate_and_cell_terms(self):
        class PositionAndCell(torch.nn.Module):
            def forward(self, positions, cell, pairs):
                separation = positions[1, 0] - positions[0, 0]
                return (separation + 0.5 * cell[1, 2]).reshape(1)

        pos = np.array([[0.2, 0.0, 0.0], [1.2, 2.0, 0.5]])
        cell = np.array([[10.0, 0.0, 0.0], [1.0, 9.0, 2.0], [0.0, 0.0, 8.0]])
        restraint = CoordinationRestraint(PositionAndCell(), target=0.0, kappa=1.0)
        packet = restraint.evaluate(pos, cell)
        numeric = self._finite_strain_virial(restraint.evaluate, pos, cell)

        assert numeric[1, 0] == pytest.approx(-4.0, abs=1e-8)
        assert numeric[1, 2] == pytest.approx(-9.0, abs=1e-8)
        np.testing.assert_allclose(packet["virial"], numeric, rtol=0.0, atol=1e-8)

    def test_the_analytic_virial_matches_a_central_difference(self):
        import numpy as np
        import torch

        pos, cell = _dense_triclinic()
        cv = MolecularCount(len(pos), LessThanCubic(0.8, 1.1), normalize=False)
        pairs = _triclinic_pairs(pos, cell)
        base = float(cv(torch.tensor(pos), torch.tensor(cell),
                        torch.tensor(pairs, dtype=torch.long)))
        # A zero CV would make the comparison trivially true.
        assert base > 1.0, f"the fixture must have a non-zero CV, got {base}"

        restraint = CoordinationRestraint(cv, target=base - 2.0, kappa=0.02)
        analytic = restraint.evaluate(pos, cell, pairs)["virial"]

        def evaluate(positions, cell):
            return restraint.evaluate(positions, cell, _triclinic_pairs(positions, cell))

        numeric = self._finite_strain_virial(evaluate, pos, cell)

        scale = np.abs(analytic).max()
        relative = np.abs(analytic - numeric).max() / scale
        assert relative < 1e-6, (
            f"virial is not the strain derivative: relative {relative:.3e}\n"
            f"analytic=\n{np.round(analytic, 10)}\nnumeric=\n{np.round(numeric, 10)}"
        )

    def test_the_comparison_would_catch_a_wrong_virial(self):
        """Counter-checks: the assertion above is capable of failing."""
        import numpy as np
        import torch

        pos, cell = _dense_triclinic()
        cv = MolecularCount(len(pos), LessThanCubic(0.8, 1.1), normalize=False)
        pairs = _triclinic_pairs(pos, cell)
        base = float(cv(torch.tensor(pos), torch.tensor(cell),
                        torch.tensor(pairs, dtype=torch.long)))
        restraint = CoordinationRestraint(cv, target=base - 2.0, kappa=0.02)
        analytic = restraint.evaluate(pos, cell, pairs)["virial"]
        scale = np.abs(analytic).max()

        # A 5% error must be visible.
        shifted = np.abs(analytic * 1.05 - analytic).max() / scale
        assert shifted > 1e-6

        # Dropping the diagonal -- "only the mirror term" -- must be visible.
        no_diagonal = analytic - np.diag(np.diag(analytic))
        dropped = np.abs(no_diagonal - analytic).max() / scale
        assert dropped > 1e-6

    def test_the_virial_is_symmetric(self):
        import numpy as np
        import torch

        pos, cell = _dense_triclinic()
        cv = MolecularCount(len(pos), LessThanCubic(0.8, 1.1), normalize=False)
        pairs = _triclinic_pairs(pos, cell)
        base = float(cv(torch.tensor(pos), torch.tensor(cell),
                        torch.tensor(pairs, dtype=torch.long)))
        restraint = CoordinationRestraint(cv, target=base - 2.0, kappa=0.02)
        virial = restraint.evaluate(pos, cell, pairs)["virial"]
        assert np.allclose(virial, virial.T, atol=1e-12, rtol=0)


class TestTheBiasVirialReachesThePressure:
    """The pressure difference must equal tr(W_bias)/(3V).

    A correct ``W_bias`` that never reaches ``stress_cv`` would still pass the strain
    test, so this checks the wiring rather than the formula.

    ``W_bias`` 算对但没进 ``stress_cv`` 也能通过应变测试，因此这里检查接线而非公式。
    """

    @staticmethod
    def _estimators(bias_on):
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

        pos, cell = _dense_triclinic()
        atoms = Atoms("H16", positions=pos, cell=cell, pbc=True)

        with pydyn_state.use_backend("numpy"):
            state = pydyn_state.State().from_atoms(atoms)
            extension = RingPolymerExtension(P=4, T_ref=300.0, nm_factor=np.ones(4))
            state.register_extension(extension)
            context = SimulationContext(target_temp=300.0, constraints=[])
            inner = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            if bias_on:
                cv = MolecularCount(len(pos), LessThanCubic(0.8, 1.1), normalize=False)
                pairs = _triclinic_pairs(pos, cell)
                base = float(cv(torch.tensor(pos), torch.tensor(cell),
                               torch.tensor(pairs, dtype=torch.long)))
                restraint = CoordinationRestraint(cv, target=base - 2.0, kappa=0.02)
                evaluator = CentroidBiasBeadEvaluator(
                    inner, restraint,
                    pairs_provider=lambda p, c: _triclinic_pairs(p, c),
                )
            else:
                restraint = None
                evaluator = inner
            ensemble = PIMDNVT(evaluator, tau=0.1, seed=7)
            simulation = Simulation(
                state, context, 5e-4,
                [RingPolymerInitializer(rng=np.random.default_rng(7))],
                ensemble,
            )
            simulation.initialize()

            plain = ensemble.get_estimators(state, context)
            packet = evaluator.compute(
                state, context, (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            # The bias part alone: the *total* virial differs per bead because the physics
            # does, so it is isolated against the unbiased packet at the same geometry.
            # 只看偏置部分：总维里逐 bead 不同是因为物理维里不同，用同一几何下的无偏置力包做差。
            total = np.asarray(packet.virial)
            physics = np.asarray(
                inner.compute(state, context, (FORCES, POTENTIAL_ENERGY, VIRIAL)).virial
            )
            virial = total - physics
            # state.volume is a (1,) device scalar in this backend, not a float.
            # state.volume 在本后端是 (1,) 的设备标量，不是 float。
            volume = float(np.asarray(state.volume).reshape(()))
            return plain, restraint, virial, volume

    def test_the_pressure_difference_is_trace_virial_over_three_volume(self):
        import numpy as np

        _plain, _restraint_b, _virial_b, _volume_b = self._estimators(True)
        # Compare the two packs at the same geometry: the unbiased estimator differs only
        # by the bias virial it never sees.
        plain_off, _r_off, _v_off, volume = self._estimators(False)

        plain_on, restraint, virial_bias, volume_on = self._estimators(True)
        assert volume == pytest.approx(volume_on)

        # tr(W_bias)/(3V), converted from eV/A^3 to GPa.  The packet virial is per bead
        # (P, 3, 3) and the bias puts the same W on every bead, so the bead sum is
        # P*W_bias; the estimator divides by P, leaving exactly W_bias.
        # 力包维里是逐 bead 的 (P,3,3)，偏置给每个 bead 同一个 W，因此 bead 求和为 P*W_bias；
        # 估计量除以 P，恰剩 W_bias。
        from pydyn.context import pressure_from_eVA3

        per_bead = np.asarray(virial_bias)
        assert per_bead.shape[0] > 1
        for bead in range(per_bead.shape[0]):
            assert np.allclose(per_bead[bead], per_bead[0]), (
                "the bias virial must be identical on every bead"
            )
        trace = float(np.trace(per_bead[0]))
        expected = trace / (3.0 * volume) * pressure_from_eVA3(1.0, "GPa")

        # The bias adds no centroid-virial term (its force is uniform across beads), so
        # the whole difference is the trace term.
        measured = float(plain_on["p_cv"]) - float(plain_off["p_cv"])
        assert expected != pytest.approx(0.0, abs=1e-12), (
            "the fixture must give a non-zero bias virial"
        )
        assert measured == pytest.approx(expected, rel=1e-8, abs=1e-10)


class TestZeroBiasIsBitwiseTransparentAtFixedCell:
    """A negligible restraint leaves the fixed-cell force packet untouched."""

    @staticmethod
    def _packets(bias_on):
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

        pos, cell = _dense_triclinic()
        atoms = Atoms("H16", positions=pos, cell=cell, pbc=True)
        with pydyn_state.use_backend("numpy"):
            state = pydyn_state.State().from_atoms(atoms)
            state.register_extension(
                RingPolymerExtension(P=4, T_ref=300.0, nm_factor=np.ones(4))
            )
            context = SimulationContext(target_temp=300.0, constraints=[])
            inner = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            if bias_on:
                cv = MolecularCount(len(pos), LessThanCubic(0.8, 1.1), normalize=False)
                evaluator = CentroidBiasBeadEvaluator(
                    inner, CoordinationRestraint(cv, target=0.0, kappa=0.0 + 1e-300),
                    pairs_provider=lambda p, c: _triclinic_pairs(p, c),
                )
            else:
                evaluator = inner
            ensemble = PIMDNVT(evaluator, tau=0.1, seed=7)
            simulation = Simulation(
                state, context, 5e-4,
                [RingPolymerInitializer(rng=np.random.default_rng(7))],
                ensemble,
            )
            simulation.initialize()
            packet = evaluator.compute(
                state, context, (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            return packet

    def test_the_packet_is_unchanged_at_zero_kappa(self):
        import numpy as np

        bare = self._packets(False)
        zero = self._packets(True)
        assert np.array_equal(
            np.asarray(zero.forces), np.asarray(bare.forces)
        )
        assert np.array_equal(
            np.asarray(zero.energy), np.asarray(bare.energy)
        )
        assert np.array_equal(
            np.asarray(zero.virial), np.asarray(bare.virial)
        )


class TestColvarLogging:
    """Every frame must carry the values the committed step actually used.

    每一帧必须携带已提交步真正用到的数值。
    """

    @staticmethod
    def _run(tmp_path, stride, steps=20):
        import numpy as np
        from ase import Atoms

        from pydyn import SimulationContext, state as pydyn_state
        from pydyn.bias.centroid import CentroidBiasBeadEvaluator
        from pydyn.bias.colvar_log import ColvarLogger, EV_TO_KJMOL
        from pydyn.dynamics import (
            BeadForceEvaluator,
            PIMDNVT,
            RingPolymerInitializer,
            Simulation,
        )
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
        from pydyn.state import RingPolymerExtension
        from tests.test_pimd_ops import HarmonicProvider

        pos, cell = _dense_triclinic()
        atoms = Atoms("H16", positions=pos, cell=cell, pbc=True)
        path = tmp_path / "COLVAR"
        with pydyn_state.use_backend("numpy"):
            state = pydyn_state.State().from_atoms(atoms)
            state.register_extension(
                RingPolymerExtension(P=4, T_ref=300.0, nm_factor=np.ones(4))
            )
            context = SimulationContext(target_temp=300.0, constraints=[])
            inner = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            cv = MolecularCount(len(pos), LessThanCubic(0.8, 1.1), normalize=False)
            pairs = _triclinic_pairs(pos, cell)
            base = float(cv(torch.tensor(pos), torch.tensor(cell),
                           torch.tensor(pairs, dtype=torch.long)))
            restraint = CoordinationRestraint(cv, target=base - 2.0, kappa=0.02)
            evaluator = CentroidBiasBeadEvaluator(
                inner, restraint,
                pairs_provider=lambda p, c: _triclinic_pairs(p, c),
            )
            ensemble = PIMDNVT(evaluator, tau=0.1, seed=7)
            simulation = Simulation(
                state, context, 5e-4,
                [RingPolymerInitializer(rng=np.random.default_rng(7))],
                ensemble,
            )
            logger = ColvarLogger(path, evaluator, interval=stride)
            simulation.attach(logger, interval=1)
            simulation.initialize()
            simulation.run(steps)
            return path, EV_TO_KJMOL, float(restraint.target), float(restraint.kappa)

    def test_the_header_matches_plumeds_colvar(self, tmp_path):
        path, *_ = self._run(tmp_path, 1, steps=5)
        first = path.read_text().splitlines()[0]
        assert first == "#! FIELDS time cnb umb.bias"

    def test_one_row_per_stride_step(self, tmp_path):
        path, *_ = self._run(tmp_path, 5, steps=20)
        rows = [ln for ln in path.read_text().splitlines() if not ln.startswith("#!")]
        assert len(rows) == 4, rows      # steps 5, 10, 15, 20
        times = [float(r.split()[0]) for r in rows]
        assert times == pytest.approx([5 * 5e-4 * k for k in (1, 2, 3, 4)])

    def test_the_bias_column_is_in_kj_per_mol(self, tmp_path):
        """The energy must equal 0.5*kappa*(CV-target)^2 in kJ/mol.

        The CV drifts from its initial value within a few steps, so the expected energy is
        derived from the logged CV rather than from the starting configuration -- assuming
        the initial offset still holds is what made the first version of this test fail.
        CV 会在几步内偏离初始值，因此期望能量由记录的 CV 反算，而不是沿用初始偏移——第一版
        测试正是因为假设偏移不变而失败。
        """
        path, factor, target, kappa = self._run(tmp_path, 1, steps=3)
        rows = [ln for ln in path.read_text().splitlines() if not ln.startswith("#!")]
        cv_value = float(rows[0].split()[1])
        energy = float(rows[0].split()[2])
        # Compare against the constraint's own target and kappa, both returned by the
        # fixture.  Recovering the offset from the logged energy would be circular --
        # that is what made the previous version of this test compare a number with itself.
        # 用 fixture 返回的 target 与 kappa 计算期望。由记录能量反推偏移是循环论证——上一版
        # 测试正是把一个数与它自己相比。
        expected = 0.5 * kappa * (cv_value - target) ** 2 * factor
        assert energy == pytest.approx(expected, rel=1e-6)

    def test_reading_a_stale_value_is_refused(self, tmp_path):
        """The guard that stops a logger reporting the previous step's number."""
        import numpy as np
        from ase import Atoms

        from pydyn import SimulationContext, state as pydyn_state
        from pydyn.bias.centroid import CentroidBiasBeadEvaluator
        from pydyn.dynamics import BeadForceEvaluator
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
        from pydyn.state import RingPolymerExtension
        from tests.test_pimd_ops import HarmonicProvider

        pos, cell = _dense_triclinic()
        atoms = Atoms("H16", positions=pos, cell=cell, pbc=True)
        with pydyn_state.use_backend("numpy"):
            state = pydyn_state.State().from_atoms(atoms)
            extension = RingPolymerExtension(P=4, T_ref=300.0, nm_factor=np.ones(4))
            state.register_extension(extension)
            context = SimulationContext(target_temp=300.0, constraints=[])
            inner = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            cv = MolecularCount(len(pos), LessThanCubic(0.8, 1.1), normalize=False)
            evaluator = CentroidBiasBeadEvaluator(
                inner, CoordinationRestraint(cv, target=0.0, kappa=0.02),
                pairs_provider=lambda p, c: _triclinic_pairs(p, c),
            )
            # The extension must be populated before any evaluation.
            # 求值前必须先填充扩展。
            extension.bead_r = np.repeat(
                np.asarray(state.r)[None, :, :], 4, axis=0
            )
            extension.bead_p = np.zeros_like(extension.bead_r)
            evaluator.compute(state, context, (FORCES,))
            first = evaluator.last_evaluation(state)

            # Move one bead: the geometry changes, so the stored values are stale.
            extension.bead_r = np.asarray(extension.bead_r) + 0.05
            with pytest.raises(ValueError, match="stale"):
                evaluator.last_evaluation(state)


class TestBiasedCheckpointRoundTrip:
    """Route B restart: capture, rebuild, restore, continue, compare.

    The review's acceptance list: the restored state matches at the restore point, the
    first post-restore force packet matches, and only 1-3 further steps are compared --
    a longer comparison is impossible for the reason already established (chaos amplifies
    any rounding difference).

    审阅的验收清单：恢复点状态一致、恢复后首个力包一致、只比较后续 1–3 步——更长的比较在原理上
    做不到（混沌会放大任何舍入差异）。
    """

    @staticmethod
    def _build(kappa=0.02, target=None):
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

        pos, cell = _dense_triclinic()
        atoms = Atoms("H16", positions=pos, cell=cell, pbc=True)
        with pydyn_state.use_backend("numpy"):
            state = pydyn_state.State().from_atoms(atoms)
            state.register_extension(
                RingPolymerExtension(P=4, T_ref=300.0, nm_factor=np.ones(4))
            )
            context = SimulationContext(target_temp=300.0, constraints=[])
            inner = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            cv = MolecularCount(len(pos), LessThanCubic(0.8, 1.1), normalize=False)
            pairs = _triclinic_pairs(pos, cell)
            base = float(cv(torch.tensor(pos), torch.tensor(cell),
                           torch.tensor(pairs, dtype=torch.long)))
            centre = base - 2.0 if target is None else target
            restraint = CoordinationRestraint(cv, target=centre, kappa=kappa)
            evaluator = CentroidBiasBeadEvaluator(
                inner, restraint,
                pairs_provider=lambda p, c: _triclinic_pairs(p, c),
            )
            ensemble = PIMDNVT(evaluator, tau=0.1, seed=7)
            simulation = Simulation(
                state, context, 5e-4,
                [RingPolymerInitializer(rng=np.random.default_rng(7))],
                ensemble,
            )
            simulation.initialize()
            return state, ensemble, simulation

    def test_biased_driver_checkpoint_is_refused_even_with_explicit_signature(self):
        from pydyn import state as pydyn_state
        from pydyn.dynamics import capture_simulation

        with pydyn_state.use_backend("numpy"):
            _state, _e, sim = self._build()
            sim.run(2)
            with pytest.raises(ValueError, match="bias"):
                capture_simulation(sim)
            with pytest.raises(ValueError, match="bias"):
                capture_simulation(sim, signature={"ensemble": "nvt"})
