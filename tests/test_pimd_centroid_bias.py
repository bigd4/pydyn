"""Route B: the centroid bias is added at ring level and broadcast to every bead.
路线 B：质心偏置在环级加入并广播到每个 bead。

The contract, from the plan:

    H_bias = P * V(q_c)     kick force = -grad V(q_c), the same on every bead
    U_bias = H_bias / P   = V(q_c)

and the force is **not** divided by P a second time.  The anchor used throughout:

    q = (0, 2, 1, 3),  V(x) = x^2   ->   U_bias = 2.25,  force = (-3, -3, -3, -3)

契约（引自计划）：``H_bias = P·V(q_c)``，kick 力为 ``−∇V(q_c)`` 且每个 bead 相同，
``U_bias = H_bias/P = V(q_c)``，力**不再**二次除以 P。锚点：
``q=(0,2,1,3)``、``V=x²`` → ``U_bias=2.25``、力 ``(−3,−3,−3,−3)``。
"""

import cupy as cp
import numpy as np
import pytest

from pydyn.bias.centroid import CentroidBiasBeadEvaluator, HarmonicUmbrella, centroid_of
from pydyn.dynamics import (
    BeadForceEvaluator, PIMDMTKNPH, PIMDMTKNPT, PIMDNPT, RingPolymerInitializer,
)
from pydyn.dynamics.beadforce import BeadForcePacket
from pydyn.dynamics.ensembles import BarostatConfig
from pydyn.forces import ForceEvaluator
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension, use_backend

from tests.test_beadforce_batch import HarmonicModel, PROPERTIES, system
from tests.test_pimd_ops import HarmonicProvider, _NumpyState
from tests.test_pimd_resume_end_to_end import _driver as _seeded_driver


class ZeroProvider:
    """No physical interaction, so the packet carries only the bias.
    没有物理相互作用，因此力包里只有偏置。"""

    cache_state_fields = frozenset({"r", "box"})
    cache_context_fields = frozenset()

    def cache_parameter_key(self):
        return ("zero",)

    def validate_properties(self, properties):
        missing = [p for p in properties if p not in (FORCES, POTENTIAL_ENERGY, VIRIAL)]
        if missing:
            raise ValueError(f"unsupported: {missing}")

    def compute_fresh(self, state, context, properties):
        r = np.asarray(state.r)
        out = {}
        if FORCES in properties:
            out[FORCES] = np.zeros_like(r)
        if POTENTIAL_ENERGY in properties:
            out[POTENTIAL_ENERGY] = np.array(0.0)
        if VIRIAL in properties:
            out[VIRIAL] = np.zeros((3, 3))
        return out


def _system(bead_x, box=20.0):
    """One atom, P beads with the given x coordinates and y=z=0.
    一个原子，P 个 bead 取给定 x 坐标，y=z=0。"""
    bead_x = np.asarray(bead_x, dtype=float)
    P = bead_x.size
    extension = RingPolymerExtension(P=P, T_ref=300.0, nm_factor=np.ones(P))
    state = _NumpyState(
        r=np.zeros((1, 3)),
        p=np.zeros((1, 3)),
        m=np.ones(1),
        box=np.eye(3) * box,
        atomic_number=np.array([1]),
        pbc=np.array([True, True, True]),
        N=1,
        _extensions={RingPolymerExtension.descriptor: extension},
    )
    state.get_extension = lambda name, required=False: state._extensions.get(name)
    bead_r = np.zeros((P, 1, 3))
    bead_r[:, 0, 0] = bead_x
    extension.bead_r = bead_r
    extension.bead_p = np.zeros((P, 1, 3))
    state.r = extension.bead_r.mean(axis=0)
    return state, extension


def _evaluator(bias):
    return CentroidBiasBeadEvaluator(
        BeadForceEvaluator(ZeroProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)), bias
    )


class TestTheAnchor:
    def test_the_plan_anchor_reproduces(self):
        state, _extension = _system([0.0, 2.0, 1.0, 3.0])
        evaluator = _evaluator(HarmonicUmbrella(k=2.0))
        packet = evaluator.compute(state, None, (FORCES, POTENTIAL_ENERGY))

        # V(x) = 0.5*k*x^2 with k=2 is V = x^2 at the centroid 1.5 -> 2.25
        assert float(np.mean(np.asarray(packet.energy))) == pytest.approx(2.25)
        forces = np.asarray(packet.forces)[:, 0, 0]
        assert np.allclose(forces, [-3.0, -3.0, -3.0, -3.0])

    def test_the_force_is_not_divided_by_p_again(self):
        """A second 1/P would give -0.75 instead of -3."""
        state, _extension = _system([0.0, 2.0, 1.0, 3.0])
        packet = _evaluator(HarmonicUmbrella(k=2.0)).compute(state, None, (FORCES,))
        assert float(np.asarray(packet.forces)[0, 0, 0]) == pytest.approx(-3.0)
        assert float(np.asarray(packet.forces)[0, 0, 0]) != pytest.approx(-0.75)


class TestRouteBProperties:
    def test_every_bead_gets_the_same_force(self):
        state, _extension = _system([0.0, 2.0, 1.0, 3.0])
        packet = _evaluator(HarmonicUmbrella(k=2.0)).compute(state, None, (FORCES,))
        forces = np.asarray(packet.forces)
        for bead in range(forces.shape[0]):
            assert np.allclose(forces[bead], forces[0])

    def test_the_bias_does_not_touch_internal_modes(self):
        """Route B acts on the centroid only: the force is uniform across beads."""
        state, _extension = _system([0.0, 2.0, 1.0, 3.0])
        packet = _evaluator(HarmonicUmbrella(k=2.0)).compute(state, None, (FORCES,))
        forces = np.asarray(packet.forces)
        deviation = forces - forces.mean(axis=0, keepdims=True)
        assert np.allclose(deviation, 0.0)

    def test_the_per_bead_sum_is_the_ring_hamiltonian_term(self):
        """Sum_b V(q_c) = P*V(q_c) = H_bias; the bead mean is U_bias."""
        state, extension = _system([0.0, 2.0, 1.0, 3.0])
        packet = _evaluator(HarmonicUmbrella(k=2.0)).compute(state, None, (POTENTIAL_ENERGY,))
        energy = np.asarray(packet.energy)
        P = int(extension.P)
        assert float(np.mean(energy)) == pytest.approx(2.25)
        assert float(np.sum(energy)) == pytest.approx(P * 2.25)


class TestOwnershipAndCaching:
    def test_the_inner_packet_is_not_modified(self):
        state, _extension = _system([0.0, 2.0, 1.0, 3.0])
        inner = BeadForceEvaluator(ZeroProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        wrapper = CentroidBiasBeadEvaluator(inner, HarmonicUmbrella(k=2.0))
        physics = inner.compute(state, None, (FORCES, POTENTIAL_ENERGY))
        physics_forces = np.array(np.asarray(physics.forces), copy=True)
        physics_energy = np.array(np.asarray(physics.energy), copy=True)

        merged = wrapper.compute(state, None, (FORCES, POTENTIAL_ENERGY))
        # The cached physics packet still holds the unbiased values.
        assert np.allclose(np.asarray(physics.forces), physics_forces)
        assert np.allclose(np.asarray(physics.energy), physics_energy)
        # And the merged packet owns its arrays.
        assert not np.shares_memory(np.asarray(merged.forces), np.asarray(physics.forces))
        assert not np.shares_memory(np.asarray(merged.energy), np.asarray(physics.energy))

    def test_the_same_geometry_reuses_the_bias(self):
        state, _extension = _system([0.0, 2.0, 1.0, 3.0])

        class Counting(HarmonicUmbrella):
            def __init__(self):
                super().__init__(k=2.0)
                self.calls = 0

            def evaluate(self, positions, cell=None):
                self.calls += 1
                return super().evaluate(positions, cell)

        bias = Counting()
        evaluator = _evaluator(bias)
        evaluator.compute(state, None, (FORCES,))
        evaluator.compute(state, None, (FORCES,))
        assert bias.calls == 1

    def test_a_changed_bead_geometry_invalidates_even_with_the_same_centroid(self):
        """Centroid unchanged, internal modes changed: the packet must not be reused."""
        state, extension = _system([0.0, 2.0, 1.0, 3.0])

        class Counting(HarmonicUmbrella):
            def __init__(self):
                super().__init__(k=2.0)
                self.calls = 0

            def evaluate(self, positions, cell=None):
                self.calls += 1
                return super().evaluate(positions, cell)

        bias = Counting()
        evaluator = _evaluator(bias)
        first = evaluator.compute(state, None, (FORCES,))
        # Same centroid (1.5, 0, 0) but a different internal-mode configuration:
        # x = (1, 2, 1, 2) averages to 1.5, whereas the original was (0, 2, 1, 3).
        # 质心仍是 (1.5,0,0)，但内模构型不同：x=(1,2,1,2) 平均为 1.5，原为 (0,2,1,3)。
        spread = np.zeros((4, 1, 3))
        spread[:, 0, 0] = [1.0, 2.0, 1.0, 2.0]
        extension.bead_r = spread
        second = evaluator.compute(state, None, (FORCES,))
        assert bias.calls == 2
        assert np.allclose(np.asarray(first.forces), np.asarray(second.forces))
        assert first is not second


class TestZeroBiasIsTransparent:
    def test_a_zero_bias_leaves_the_physics_packet_unchanged(self):
        state, _extension = _system([0.0, 2.0, 1.0, 3.0])
        inner = BeadForceEvaluator(ZeroProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        plain = inner.compute(state, None, (FORCES, POTENTIAL_ENERGY))
        merged = CentroidBiasBeadEvaluator(
            inner, HarmonicUmbrella(k=0.0)
        ).compute(state, None, (FORCES, POTENTIAL_ENERGY))
        assert np.allclose(np.asarray(merged.forces), np.asarray(plain.forces))
        assert np.allclose(np.asarray(merged.energy), np.asarray(plain.energy))


class TestCentroidHelper:
    def test_the_centroid_is_the_bead_mean(self):
        beads = np.arange(24, dtype=float).reshape(4, 2, 3)
        assert np.allclose(centroid_of(beads), beads.mean(axis=0))


class TestFiniteDifference:
    def test_the_analytic_force_matches_the_gradient_of_the_ring_term(self):
        """H_bias = P*V(q_c); dH/dq_b = grad V(q_c) for every bead, no 1/P.

        Perturbing one bead moves the centroid by eps/P, so the finite difference of
        H_bias must equal the analytic force exactly -- this is the check that catches a
        missing or duplicated 1/P.
        """
        beads = np.array([0.0, 2.0, 1.0, 3.0])
        P = beads.size
        k, center = 2.0, 1.5

        def h_bias(x):
            centroid = x.mean()
            return P * 0.5 * k * (centroid - center) ** 2

        eps = 1e-6
        for bead in range(P):
            shifted = beads.copy()
            shifted[bead] += eps
            numeric = (h_bias(shifted) - h_bias(beads)) / eps
            analytic = -k * (beads.mean() - center)      # -dH/dq_b, the kick force
            assert analytic == pytest.approx(-numeric, rel=1e-5, abs=1e-6)

    def test_the_kick_uses_ev_per_angstrom(self):
        """The packet force is eV/Angstrom; the kick converts with e_to_mv2."""
        from pydyn.constants import Constants

        state, _extension = _system([0.0, 2.0, 1.0, 3.0])
        packet = _evaluator(HarmonicUmbrella(k=2.0)).compute(state, None, (FORCES,))
        force = float(np.asarray(packet.forces)[0, 0, 0])
        # A kick of dt=1 ps would move p by force*e_to_mv2 (amu*A/ps).
        assert force == pytest.approx(-3.0)
        assert force * Constants.e_to_mv2 == pytest.approx(-3.0 * 9648.53, rel=1e-6)


class TestSingleBeadMatchesTheClassicPath:
    def test_p1_merged_packet_equals_physics_plus_bias(self):
        from tests.test_pimd_ops import HarmonicProvider

        state, _extension = _system([0.7])
        inner = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        merged = CentroidBiasBeadEvaluator(
            inner, HarmonicUmbrella(k=2.0)
        ).compute(state, None, (FORCES, POTENTIAL_ENERGY))

        physics = inner.compute(state, None, (FORCES, POTENTIAL_ENERGY))
        bias = HarmonicUmbrella(k=2.0).evaluate(np.asarray(state.r))

        assert np.allclose(
            np.asarray(merged.forces),
            np.asarray(physics.forces) + np.asarray(bias["forces"])[None, :, :],
        )
        assert np.allclose(
            np.asarray(merged.energy),
            np.asarray(physics.energy) + float(bias["energy"]),
        )


class TestRunningWithTheBias:
    """A real PIMDNVT driver, so the merge is exercised through the actual kick path.
    用真实 PIMDNVT driver，使合并逻辑走真正的 kick 路径。
    """

    @staticmethod
    def _driver(bias_k, *, steps=None):
        from pydyn import SimulationContext, state as pydyn_state
        from pydyn.dynamics import PIMDNVT, RingPolymerInitializer, Simulation
        from tests.test_pimd_ops import HarmonicProvider

        P = 4
        with pydyn_state.use_backend("numpy"):
            state = pydyn_state.State().from_atoms(_atoms())
            extension = RingPolymerExtension(P=P, T_ref=300.0, nm_factor=np.ones(P))
            state.register_extension(extension)
            inner = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            evaluator = (
                inner if bias_k is None
                else CentroidBiasBeadEvaluator(inner, HarmonicUmbrella(k=bias_k))
            )
            ensemble = PIMDNVT(evaluator, tau=0.1, seed=7)
            simulation = Simulation(
                state, SimulationContext(target_temp=300.0, constraints=[]), 5e-4,
                [RingPolymerInitializer(rng=np.random.default_rng(7))], ensemble,
            )
            simulation.initialize()
            if steps:
                simulation.run(steps)
            return state, extension, ensemble, simulation

    def test_a_zero_bias_reproduces_the_bare_trajectory(self):
        """k=0 must be exactly the unbiased run, not merely close."""
        _, bare_extension, _, _ = self._driver(None, steps=5)
        _, biased_extension, _, _ = self._driver(0.0, steps=5)
        assert np.array_equal(
            np.asarray(bare_extension.bead_r), np.asarray(biased_extension.bead_r)
        )
        assert np.array_equal(
            np.asarray(bare_extension.bead_p), np.asarray(biased_extension.bead_p)
        )

    def test_a_positive_bias_pulls_the_centroid(self):
        from tests.test_pimd_ops import HarmonicProvider

        bare_state, bare_extension, _, _ = self._driver(None, steps=20)
        biased_state, biased_extension, _, _ = self._driver(2.0, steps=20)

        bare_centroid = np.asarray(bare_extension.bead_r).mean(axis=0)
        biased_centroid = np.asarray(biased_extension.bead_r).mean(axis=0)
        # HarmonicProvider confines each atom near the origin, and the umbrella pulls
        # the centroid further in: the biased centroid must be closer to zero.
        # HarmonicProvider 把每个原子约束在原点附近，umbrella 再把质心拉得更近。
        assert np.linalg.norm(biased_centroid) < np.linalg.norm(bare_centroid)

    def test_estimator_reports_physical_pe_and_the_packet_carries_the_bias(self):
        """Compare the estimator and integration packet at the same bead geometry."""
        from pydyn import SimulationContext, state as pydyn_state
        from pydyn.dynamics import PIMDNVT, RingPolymerInitializer, Simulation
        from tests.test_pimd_ops import HarmonicProvider

        P = 4
        with pydyn_state.use_backend("numpy"):
            state = pydyn_state.State().from_atoms(_atoms())
            extension = RingPolymerExtension(P=P, T_ref=300.0, nm_factor=np.ones(P))
            state.register_extension(extension)
            inner = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            wrapped = CentroidBiasBeadEvaluator(inner, HarmonicUmbrella(k=2.0))
            ensemble = PIMDNVT(wrapped, tau=0.1, seed=7)
            simulation = Simulation(
                state, SimulationContext(target_temp=300.0, constraints=[]), 5e-4,
                [RingPolymerInitializer(rng=np.random.default_rng(7))], ensemble,
            )
            simulation.initialize()
            simulation.run(10)

            merged = wrapped.compute(state, simulation.context, (POTENTIAL_ENERGY,))
            plain = inner.compute(state, simulation.context, (POTENTIAL_ENERGY,))
            centroid = np.asarray(extension.bead_r).mean(axis=0)
            expected = float(HarmonicUmbrella(k=2.0).evaluate(centroid)["energy"])

            difference = np.asarray(merged.energy) - np.asarray(plain.energy)
            assert np.allclose(difference, expected)
            assert float(np.mean(np.asarray(merged.energy))) == pytest.approx(
                float(np.mean(np.asarray(plain.energy))) + expected
            )
            assert expected > 0.0
            estimators = ensemble.get_estimators(state, simulation.conditions)
            assert estimators["PE"] == pytest.approx(plain.energy.mean(), abs=1e-12)
            assert estimators["U_bias"] == pytest.approx(expected, abs=1e-12)
            assert wrapped.last_evaluation(state)["energy"] == pytest.approx(expected, abs=1e-12)

    def test_the_bias_force_is_visible_in_the_momenta(self):
        _, bare_extension, _, _ = self._driver(None, steps=1)
        _, biased_extension, _, _ = self._driver(2.0, steps=1)
        bare_p = np.asarray(bare_extension.bead_p)
        biased_p = np.asarray(biased_extension.bead_p)
        # Every bead receives the same momentum change from the centroid force, so the
        # difference between beads is identical in both runs.
        assert np.allclose(biased_p - bare_p, (biased_p - bare_p)[0])


def test_static_bias_energy_offset_preserves_the_four_bead_trajectory_and_physical_pe():
    class OffsetUmbrella(HarmonicUmbrella):
        def __init__(self, offset):
            super().__init__(k=5.0)
            self.offset = offset

        def parameters(self):
            return {**super().parameters(), "offset": self.offset}

        def evaluate(self, positions, cell=None):
            values = super().evaluate(positions, cell)
            values["energy"] += self.offset
            return values

    def configured(offset):
        physics = BeadForceEvaluator(HarmonicProvider(), PROPERTIES)
        evaluator = CentroidBiasBeadEvaluator(physics, OffsetUmbrella(offset))
        sim, _, _ = _seeded_driver(_atoms(), initialize=True, force_evaluator=evaluator)
        return sim, evaluator

    def observables(sim, evaluator):
        state, conditions = sim.state, sim.conditions
        packet = evaluator.compute(state, conditions)
        estimators = sim.ensemble.get_estimators(state, conditions)
        hamiltonian = sim.ensemble.get_ring_polymer_hamiltonian(state, conditions)
        return packet, estimators, hamiltonian

    offset = 0.75
    with use_backend("numpy"):
        reference, reference_evaluator = configured(0.0)
        shifted, shifted_evaluator = configured(offset)
        reference_beads = reference.state.ring_polymer
        shifted_beads = shifted.state.ring_polymer
        assert reference_beads.P == shifted_beads.P == 4
        initial = reference_beads.bead_r.copy()
        for step in range(1, 4):
            reference.step()
            shifted.step()
            assert reference.step_count == shifted.step_count == step
            assert reference.time == shifted.time
            for field in ("bead_r", "bead_p"):
                np.testing.assert_array_equal(
                    getattr(shifted_beads, field), getattr(reference_beads, field)
                )
            for field in ("r", "p", "box"):
                np.testing.assert_array_equal(
                    getattr(shifted.state, field), getattr(reference.state, field)
                )
        assert not np.array_equal(reference_beads.bead_r, initial)
        base_packet, base_estimates, base_h = observables(reference, reference_evaluator)
        shifted_packet, shifted_estimates, shifted_h = observables(shifted, shifted_evaluator)

        np.testing.assert_array_equal(shifted_packet.forces, base_packet.forces)
        np.testing.assert_array_equal(shifted_packet.virial, base_packet.virial)
        np.testing.assert_allclose(
            shifted_packet.energy - base_packet.energy, offset, rtol=0, atol=1e-12
        )
        assert shifted_h - base_h == pytest.approx(4 * offset, rel=0, abs=1e-12)
        assert shifted_estimates["PE"] == pytest.approx(base_estimates["PE"], rel=0, abs=1e-12)
        assert base_estimates["U_bias"] > 0.0
        assert shifted_estimates["U_bias"] - base_estimates["U_bias"] == pytest.approx(
            offset, rel=0, abs=1e-12
        )


def test_bzp_rejects_centroid_bias_before_initialization_or_a_step():
    with use_backend("numpy"):
        sim, bare, beads = _seeded_driver(_atoms(), initialize=False, ensemble_name="npt")
        sim.initializer = [RingPolymerInitializer(rng=np.random.default_rng(7))]
        evaluator = CentroidBiasBeadEvaluator(bare.force_evaluator, HarmonicUmbrella(k=5.0))
        before = {name: getattr(sim.state, name).copy() for name in ("r", "p", "box")}

        with pytest.raises(
            (ValueError, NotImplementedError),
            match=r"(?i)bias.*(?:bzp|npt|fixed)|(?:bzp|npt|fixed).*bias",
        ):
            sim.ensemble = PIMDNPT(evaluator, seed=7)
            sim.run(2)

        assert (sim.step_count, sim.time) == (0, 0.0)
        assert beads.bead_r is None and beads.bead_p is None
        for name, expected in before.items():
            np.testing.assert_array_equal(getattr(sim.state, name), expected)
        assert sim.ensemble.thermostat.draws == sim.ensemble.barostat.draws == 0
        assert sim.ensemble.barostat.mass is None
        assert sim.ensemble.barostat.velocity == 0.0


@pytest.mark.parametrize("active_bias", [True, False])
@pytest.mark.parametrize("base", [object, ForceEvaluator])
def test_bzp_checks_only_the_selected_transparent_property_routes(active_bias, base):
    class Forward(base):
        bead_route_passthrough = True
        properties = PROPERTIES

        def __init__(self, bare, biased):
            self.bare, self.biased = bare, biased
            if base is ForceEvaluator:
                super().__init__(ForceEvaluator.from_model(bare).registry)

        def providers(self):
            return self.bare, self.biased

        def model_for(self, prop):
            return self.biased if active_bias or prop == "unused" else self.bare

        def validate_properties(self, properties):
            self.model_for(FORCES).validate_properties(properties)

        def invalidate(self, *args, **kwargs):
            self.model_for(FORCES).invalidate(*args, **kwargs)

        def compute(self, *args, **kwargs):
            return self.model_for(FORCES).compute(*args, **kwargs)

    with use_backend("numpy"):
        bare = BeadForceEvaluator(HarmonicProvider(), PROPERTIES)
        route = Forward(bare, CentroidBiasBeadEvaluator(bare, HarmonicUmbrella()))
        if active_bias:
            with pytest.raises(ValueError, match="centroid bias"):
                _seeded_driver(_atoms(), initialize=True, ensemble_name="npt", force_evaluator=route)
        else:
            sim, _, _ = _seeded_driver(
                _atoms(), initialize=True, ensemble_name="npt", force_evaluator=route
            )
            sim.step()
            assert sim.step_count == 1


class _BeadEvaluatorChoice:
    properties = PROPERTIES

    def __init__(self, first, second):
        self.choices = (first, second)

    def providers(self):
        return self.choices

    def validate_properties(self, properties):
        self.choices[1].validate_properties(properties)

    def compute(self, *args, **kwargs):
        return self.choices[1].compute(*args, **kwargs)


@pytest.mark.parametrize("ensemble_type", [PIMDNPT, PIMDMTKNPT, PIMDMTKNPH])
def test_changing_cell_rejects_unresolved_centroid_bias_candidates(ensemble_type):
    with use_backend("numpy"):
        bare = BeadForceEvaluator(HarmonicProvider(), PROPERTIES)
        route = _BeadEvaluatorChoice(bare, CentroidBiasBeadEvaluator(bare, HarmonicUmbrella()))
        sim, _, beads = _seeded_driver(
            _atoms(), initialize=False, ensemble_name="npt", force_evaluator=route
        )
        if ensemble_type is not PIMDNPT:
            sim.ensemble = ensemble_type(route, BarostatConfig.iso(0.5))
        sim.initializer = [RingPolymerInitializer(rng=np.random.default_rng(7))]
        with pytest.raises(ValueError, match=r"centroid bias.*model_for"):
            sim.initialize()
        assert sim.step_count == 0
        assert beads.bead_r is None and beads.bead_p is None


@pytest.mark.parametrize("ensemble_name", ["npt", "nvt"])
def test_unresolved_routes_can_run_when_their_candidates_are_compatible(ensemble_name):
    with use_backend("numpy"):
        bare = BeadForceEvaluator(HarmonicProvider(), PROPERTIES)
        second = (CentroidBiasBeadEvaluator(bare, HarmonicUmbrella()) if ensemble_name == "nvt"
                  else BeadForceEvaluator(HarmonicProvider(), PROPERTIES))
        route = _BeadEvaluatorChoice(bare, second)
        sim, _, _ = _seeded_driver(
            _atoms(), initialize=True, ensemble_name=ensemble_name, force_evaluator=route
        )
        sim.step()
        assert sim.step_count == 1
        if ensemble_name == "nvt":
            assert route.compute(sim.state, sim.conditions).bias_energy > 0.0


@pytest.mark.parametrize("check_finite", [True, False])
def test_separate_physical_energy_obeys_the_finite_and_publication_policy(check_finite):
    class External:
        properties = PROPERTIES
        faulty = False

        def compute(self, *args):
            packet = physical.compute(*args)
            component = packet.energy.copy()
            if self.faulty:
                component[0] = np.nan
            return BeadForcePacket(packet.forces, packet.energy, packet.virial,
                                   packet.available, packet.P, packet.N, physical_energy=component)

    with use_backend("numpy"):
        state, beads = _system([0.0, 2.0, 1.0, 3.0])
        physical = BeadForceEvaluator(ZeroProvider(), PROPERTIES)
        external = External()
        external.check_finite = check_finite
        wrapped = CentroidBiasBeadEvaluator(external, HarmonicUmbrella())
        wrapped.compute(state)
        history = wrapped.last_evaluation(state)
        original = beads.bead_r.copy()
        beads.bead_r += 1.0
        external.faulty = True
        if check_finite:
            with pytest.raises(ValueError, match="non-finite physical energy"):
                wrapped.compute(state)
            with pytest.raises(ValueError, match="stale"):
                wrapped.last_evaluation(state)
            beads.bead_r[...] = original
            assert wrapped.last_evaluation(state) == history
        else:
            packet = wrapped.compute(state)
            assert np.isfinite(packet.energy).all() and np.isnan(packet.physical_energy[0])


@pytest.mark.parametrize(("problem", "reason"), [("nan", "finite"), ("broadcast", "shape")])
def test_invalid_centroid_bias_force_is_rejected_before_publish(problem, reason):
    class FailingUmbrella(HarmonicUmbrella):
        invalid = True

        def evaluate(self, positions, cell=None):
            values = super().evaluate(positions, cell)
            if self.invalid:
                if problem == "nan":
                    values["forces"][0, 0] = np.nan
                else:
                    values["forces"] = values["forces"][:1]
            return values

    with use_backend("numpy"):
        physics = BeadForceEvaluator(HarmonicProvider(), PROPERTIES, check_finite=True)
        bias = FailingUmbrella(k=5.0)
        evaluator = CentroidBiasBeadEvaluator(physics, bias)
        sim, _, beads = _seeded_driver(_atoms(), initialize=True, force_evaluator=evaluator)
        state, conditions = sim.state, sim.conditions
        assert state.N == 2
        positions = beads.bead_r.copy()
        momenta = beads.bead_p.copy()
        bare = physics.compute(state, conditions)
        before = {prop: bare.require(prop).copy() for prop in PROPERTIES}

        with pytest.raises((ValueError, FloatingPointError), match=r"(?i)force") as error:
            evaluator.compute(state, conditions)
        assert reason in str(error.value).lower()
        with pytest.raises(ValueError):
            evaluator.last_evaluation(state)
        np.testing.assert_array_equal(beads.bead_r, positions)
        np.testing.assert_array_equal(beads.bead_p, momenta)
        for prop, values in before.items():
            np.testing.assert_array_equal(bare.require(prop), values)

        # Repair the output at the same geometry and configuration.
        bias.invalid = False
        merged = evaluator.compute(state, conditions)
        np.testing.assert_array_equal(
            merged.forces, before[FORCES] - bias.k * positions.mean(axis=0)
        )


@pytest.mark.parametrize("system", [cp], indirect=True, ids=["cuda"])
def test_centroid_bias_rejects_a_force_array_on_the_wrong_backend(system):
    xp, state = system
    physics = BeadForceEvaluator(ForceEvaluator.from_model(HarmonicModel(xp)), PROPERTIES)

    class HostForceUmbrella(HarmonicUmbrella):
        def evaluate(self, positions, cell=None):
            values = super().evaluate(positions, cell)
            values["forces"] = cp.asnumpy(values["forces"])
            return values

    bias = HarmonicUmbrella(k=5.0)
    bare = physics.compute(state)
    merged = CentroidBiasBeadEvaluator(physics, bias).compute(state)
    assert isinstance(merged.forces, cp.ndarray)
    assert merged.forces.device == state.r.device
    cp.testing.assert_array_equal(
        merged.forces, bare.forces - bias.k * state.ring_polymer.bead_r.mean(axis=0)
    )

    evaluator = CentroidBiasBeadEvaluator(physics, HostForceUmbrella(k=5.0))
    with pytest.raises((ValueError, TypeError), match=r"(?i)force") as error:
        evaluator.compute(state)
    assert any(word in str(error.value).lower() for word in ("backend", "device", "cupy"))


def _atoms():
    from ase import Atoms

    return Atoms("H2", positions=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.4]],
                 cell=np.eye(3) * 12.0, pbc=True)


def _provider_for(state):
    """The same physics the driver used, for a same-geometry comparison."""
    from tests.test_pimd_ops import HarmonicProvider

    return HarmonicProvider()


class TestCheckpointIsRefusedAtCapture:
    """S4a: a biased run must not produce a checkpoint that omits the bias.

    Refusing only at restore would let the file exist, so a caller could hand it to
    someone else and discover the omission much later.  The refusal happens where the
    incomplete artefact would be created.

    S4a：带偏置的运行不得产出漏掉偏置的检查点。只在恢复时拒绝会让文件先存在，调用方可能把它
    交给别人、很久以后才发现缺失。拒绝发生在"不完整产物即将被创建"的地方。
    """

    def test_capture_refuses_a_biased_driver(self):
        from pydyn.dynamics import capture_simulation
        from tests.test_pimd_ops import HarmonicProvider
        from pydyn.dynamics import BeadForceEvaluator, PIMDNVT, RingPolymerInitializer
        from pydyn import SimulationContext, state as pydyn_state
        from pydyn.dynamics import Simulation

        with pydyn_state.use_backend("numpy"):
            state = pydyn_state.State().from_atoms(_atoms())
            state.register_extension(
                RingPolymerExtension(P=4, T_ref=300.0, nm_factor=np.ones(4))
            )
            context = SimulationContext(target_temp=300.0, constraints=[])
            inner = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            biased = CentroidBiasBeadEvaluator(inner, HarmonicUmbrella(k=2.0))
            simulation = Simulation(
                state, context, 5e-4,
                [RingPolymerInitializer(rng=np.random.default_rng(7))],
                PIMDNVT(biased, tau=0.1, seed=7),
            )
            simulation.initialize()
            simulation.run(3)

            with pytest.raises(ValueError, match="bias"):
                capture_simulation(simulation)

    def test_capture_still_accepts_the_unbiased_driver(self):
        """The guard must not block the supported path."""
        from pydyn.dynamics import capture_simulation
        from tests.test_pimd_ops import HarmonicProvider
        from pydyn.dynamics import BeadForceEvaluator, PIMDNVT, RingPolymerInitializer
        from pydyn import SimulationContext, state as pydyn_state
        from pydyn.dynamics import Simulation

        with pydyn_state.use_backend("numpy"):
            state = pydyn_state.State().from_atoms(_atoms())
            state.register_extension(
                RingPolymerExtension(P=4, T_ref=300.0, nm_factor=np.ones(4))
            )
            context = SimulationContext(target_temp=300.0, constraints=[])
            inner = BeadForceEvaluator(
                HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
            )
            simulation = Simulation(
                state, context, 5e-4,
                [RingPolymerInitializer(rng=np.random.default_rng(7))],
                PIMDNVT(inner, tau=0.1, seed=7),
            )
            simulation.initialize()
            simulation.run(3)
            capture = capture_simulation(simulation)
            assert capture is not None

    def test_the_guard_finds_a_bias_nested_in_another_wrapper(self):
        """A bias inside an adapter is still found; the walk descends."""
        from pydyn.bias.centroid import CentroidBiasBeadEvaluator, HarmonicUmbrella
        from pydyn.dynamics.pimd_signature import _bias_component
        from tests.test_pimd_ops import HarmonicProvider
        from pydyn.dynamics import BeadForceEvaluator

        class Outer:
            """Adapter that only forwards to the wrapped evaluator."""

            def __init__(self, evaluator):
                self.evaluator = evaluator

            def compute(self, *args, **kwargs):
                return self.evaluator.compute(*args, **kwargs)

        plain = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        nested = Outer(CentroidBiasBeadEvaluator(plain, HarmonicUmbrella(k=1.0)))

        class _Sim:
            ensemble = type("E", (), {"force_evaluator": nested})()

        # The guard now returns both the name and whether the bias opted in to static
        # checkpoints.  ``HarmonicUmbrella`` does not declare ``checkpoint_static``, so a
        # run using it is still refused -- that is asserted below.
        # 守卫现在同时返回名字与是否选择加入静态检查点。``HarmonicUmbrella`` 未声明
        # ``checkpoint_static``，因此使用它的运行仍被拒绝——下面断言这一点。
        name, static = _bias_component(_Sim())
        assert name == "HarmonicUmbrella"
        assert static is False


class TestTheBiasRejectsAmbiguousConfiguration:
    def test_k_none_is_refused_with_a_usable_message(self):
        """``k=None`` is not "no bias"; not wrapping is."""
        with pytest.raises(TypeError, match="do not wrap"):
            HarmonicUmbrella(k=None)

    def test_a_negative_k_is_still_accepted_by_the_umbrella(self):
        """The bias itself does not police the sign; that belongs to the caller.

        A caller-facing guard (the example) rejects a negative spring, but the physics
        object stays neutral so a future inverted well is possible.
        偏置本身不检查符号，那是调用方的事（示例会拒绝负弹簧）；物理对象保持中性。
        """
        umbrella = HarmonicUmbrella(k=-1.0)
        assert umbrella.k == -1.0


class TestCacheInvalidationReachesBothLayers:
    """S1 acceptance: invalidation must not stop at the wrapper.

    If the wrapper dropped its own packet but left the inner cache alive, the next
    compute would rebuild the merge on top of a stale physics packet -- and the wrapper's
    exact-geometry key would happily accept it, because the geometry really is unchanged.
    The interesting case is therefore invalidation *without* a geometry change.

    若包装层只丢弃自己的力包、却让内层缓存活着，下一次 compute 会把合并建在过期的物理力包上，
    而包装层的精确几何键会欣然接受它（几何确实没变）。因此有意义的情形是**几何不变时的失效**。
    """

    def test_invalidate_reaches_the_inner_evaluator(self):
        state, _extension = _system([0.0, 2.0, 1.0, 3.0])
        inner = BeadForceEvaluator(ZeroProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        wrapper = CentroidBiasBeadEvaluator(inner, HarmonicUmbrella(k=2.0))

        first = wrapper.compute(state, None, (FORCES,))
        # Force a fresh evaluation path: without this the inner cache would serve the
        # same object and the test could pass even if invalidation did nothing.
        # 先让内层真的求值一次，否则内层缓存复用同一对象，即使失效没生效测试也可能通过。
        wrapper.invalidate(None)
        second = wrapper.compute(state, None, (FORCES,))

        assert second is not first
        # The physics itself is unchanged, so only the identity may differ.
        assert np.allclose(np.asarray(first.forces), np.asarray(second.forces))

    def test_invalidate_drops_the_merged_packet_without_a_geometry_change(self):
        state, _extension = _system([0.0, 2.0, 1.0, 3.0])

        class Counting(HarmonicUmbrella):
            def __init__(self):
                super().__init__(k=2.0)
                self.calls = 0

            def evaluate(self, positions, cell=None):
                self.calls += 1
                return super().evaluate(positions, cell)

        bias = Counting()
        wrapper = CentroidBiasBeadEvaluator(
            BeadForceEvaluator(ZeroProvider(), (FORCES,)), bias
        )
        wrapper.compute(state, None, (FORCES,))
        assert bias.calls == 1

        wrapper.invalidate(None)
        wrapper.compute(state, None, (FORCES,))
        assert bias.calls == 2, "invalidation must force the bias to be recomputed"


class TestReadingOutputHasNoSideEffects:
    """A caller reading an energy must not change the trajectory or the history."""

    def test_reading_the_packet_repeatedly_is_idempotent(self):
        state, extension = _system([0.0, 2.0, 1.0, 3.0])
        wrapper = CentroidBiasBeadEvaluator(
            BeadForceEvaluator(ZeroProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)),
            HarmonicUmbrella(k=2.0),
        )
        before_r = np.array(np.asarray(extension.bead_r), copy=True)
        before_p = np.array(np.asarray(extension.bead_p), copy=True)

        energies = [
            float(np.mean(np.asarray(wrapper.compute(state, None, (POTENTIAL_ENERGY,)).energy)))
            for _ in range(5)
        ]
        assert len(set(energies)) == 1
        assert np.array_equal(np.asarray(extension.bead_r), before_r)
        assert np.array_equal(np.asarray(extension.bead_p), before_p)

    def test_reading_does_not_mutate_the_returned_packet_for_other_readers(self):
        """Two reads at one geometry return the same owned packet; neither corrupts it."""
        state, _extension = _system([0.0, 2.0, 1.0, 3.0])
        wrapper = CentroidBiasBeadEvaluator(
            BeadForceEvaluator(ZeroProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)),
            HarmonicUmbrella(k=2.0),
        )
        first = wrapper.compute(state, None, (FORCES, POTENTIAL_ENERGY))
        snapshot = np.array(np.asarray(first.forces), copy=True)

        second = wrapper.compute(state, None, (FORCES, POTENTIAL_ENERGY))
        # A caller writing into what it got must not leak into the cached packet.
        np.asarray(second.forces)[...] = 0.0
        assert np.allclose(np.asarray(second.forces), 0.0)

        third = wrapper.compute(state, None, (FORCES, POTENTIAL_ENERGY))
        assert np.allclose(np.asarray(third.forces), snapshot)


class TestZeroBiasAddsExactlyNothing:
    """The precise claim behind "k=0 is transparent".

    A trajectory comparison cannot carry this: integrating a zero bias still reorders
    floating-point sums, so two runs separate at rounding level even when the bias adds
    nothing.  The claim that holds exactly is about one packet: the merged arrays must be
    bitwise the physics arrays when k=0.

    轨迹比较承担不了这个结论：即使偏置加的是零，积分过程中的求和顺序也会让两次运行在舍入
    层面分开。真正精确成立的是单个力包：k=0 时合并数组必须与物理数组逐位相同。
    """

    def test_merged_forces_are_bitwise_the_physics_forces_at_k_zero(self):
        from tests.test_pimd_ops import HarmonicProvider

        state, _extension = _system([0.0, 2.0, 1.0, 3.0])
        inner = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        wrapper = CentroidBiasBeadEvaluator(inner, HarmonicUmbrella(k=0.0))

        merged = wrapper.compute(state, None, (FORCES, POTENTIAL_ENERGY, VIRIAL))
        physics = inner.compute(state, None, (FORCES, POTENTIAL_ENERGY, VIRIAL))

        assert np.array_equal(np.asarray(merged.forces), np.asarray(physics.forces))
        assert np.array_equal(np.asarray(merged.energy), np.asarray(physics.energy))
        assert np.array_equal(np.asarray(merged.virial), np.asarray(physics.virial))

    def test_a_nonzero_k_does_change_the_forces(self):
        """The companion assertion: the same test must be able to fail."""
        from tests.test_pimd_ops import HarmonicProvider

        state, _extension = _system([0.0, 2.0, 1.0, 3.0])
        inner = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        merged = CentroidBiasBeadEvaluator(
            inner, HarmonicUmbrella(k=2.0)
        ).compute(state, None, (FORCES,))
        physics = inner.compute(state, None, (FORCES,))
        assert not np.array_equal(
            np.asarray(merged.forces), np.asarray(physics.forces)
        )


class TestInnerValidationAndOwnership:
    """Closeout regressions: inner cache invalidation, ownership, and parameter immutability."""

    def test_parameter_key_change_at_same_geometry_refreshes_forces(self):
        class ParamProvider:
            cache_state_fields = ("r", "box")
            cache_context_fields = ()

            def __init__(self, f0):
                self.f0 = f0
                self.results = {}

            def cache_parameter_key(self):
                return ("ParamProvider", self.f0)

            def compute(self, state, context, properties):
                n = state.N
                forces = np.full((n, 3), self.f0, dtype=float)
                self.results = {
                    FORCES: forces,
                    POTENTIAL_ENERGY: 0.0,
                    VIRIAL: np.zeros((3, 3), dtype=float),
                }
                return self.results

            def compute_fresh(self, state, context, properties):
                return self.compute(state, context, properties)

        state, _ext = _system([0.0, 2.0, 1.0, 3.0])
        provider = ParamProvider(1.0)
        wrapper = CentroidBiasBeadEvaluator(
            BeadForceEvaluator(provider, (FORCES, POTENTIAL_ENERGY, VIRIAL)),
            HarmonicUmbrella(k=2.0),
        )
        first = wrapper.compute(state, None, (FORCES,))
        np.testing.assert_allclose(np.asarray(first.forces)[:, 0, 0], -2.0)

        provider.f0 = 9.0
        second = wrapper.compute(state, None, (FORCES,))
        np.testing.assert_allclose(np.asarray(second.forces)[:, 0, 0], 6.0)

    def test_hot_cache_does_not_bypass_property_validation(self):
        state, _ext = _system([0.0, 2.0, 1.0, 3.0])
        wrapper = CentroidBiasBeadEvaluator(
            BeadForceEvaluator(ZeroProvider(), (FORCES,)),
            HarmonicUmbrella(k=2.0),
        )
        wrapper.compute(state, None, (FORCES,))
        with pytest.raises(ValueError):
            wrapper.compute(state, None, (POTENTIAL_ENERGY,))

    def test_first_returned_packet_mutation_does_not_pollute_cache(self):
        state, _ext = _system([0.0, 2.0, 1.0, 3.0])
        wrapper = CentroidBiasBeadEvaluator(
            BeadForceEvaluator(ZeroProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)),
            HarmonicUmbrella(k=2.0),
        )
        first = wrapper.compute(state, None, (FORCES,))
        expected = np.array(np.asarray(first.forces), copy=True)
        np.asarray(first.forces)[...] = 123.0

        second = wrapper.compute(state, None, (FORCES,))
        np.testing.assert_allclose(np.asarray(second.forces), expected)

    def test_harmonic_umbrella_parameters_are_immutable_and_invalidate_clears_last(self):
        center = np.array([[1.0, 0.0, 0.0]], dtype=float)
        bias = HarmonicUmbrella(k=2.0, center=center)
        center[0, 0] = 99.0
        assert bias.parameters()["center"] == (1.0, 0.0, 0.0)
        with pytest.raises(AttributeError):
            bias.k = 5.0
        c_copy = bias.center
        c_copy[0, 0] = 999.0
        assert bias.center[0, 0] == pytest.approx(1.0)

        state, _ext = _system([0.0, 2.0, 1.0, 3.0])
        wrapper = CentroidBiasBeadEvaluator(
            BeadForceEvaluator(ZeroProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)),
            bias,
        )
        wrapper.compute(state, None, (FORCES, POTENTIAL_ENERGY))
        assert wrapper.last_evaluation(state)["energy"] == pytest.approx(0.25)
        wrapper.invalidate()
        with pytest.raises(ValueError, match="not been evaluated"):
            wrapper.last_evaluation(state)

    def test_pairs_provider_is_not_reused_across_external_state_changes(self):
        state, _ext = _system([0.0, 2.0, 1.0, 3.0])
        calls = {"n": 0}

        def provider(q_c, cell):
            calls["n"] += 1
            return np.zeros((0, 2), dtype=np.int64)

        wrapper = CentroidBiasBeadEvaluator(
            BeadForceEvaluator(ZeroProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)),
            HarmonicUmbrella(k=2.0),
            pairs_provider=provider,
        )
        wrapper.compute(state, None, (FORCES,))
        wrapper.compute(state, None, (FORCES,))
        assert calls["n"] == 2


class TestFinalCacheHardening:
    def test_numpy_center_getter_returns_independent_copy(self):
        from pydyn.bias.centroid import CentroidBiasBeadEvaluator, HarmonicUmbrella
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY
        from tests.test_pimd_ops import HarmonicProvider
        from pydyn.dynamics import BeadForceEvaluator

        u = HarmonicUmbrella(k=2.0, center=np.array([[1.0, 0.0, 0.0]]))
        c = u.center
        c.setflags(write=True)
        c[0, 0] = 999.0
        assert u.center[0, 0] == pytest.approx(1.0)

        # Also verify cached/cold evaluation is unaffected
        wrapper = CentroidBiasBeadEvaluator(
            BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY)), u
        )
        from types import SimpleNamespace
        state, _ = _system(np.zeros(2))
        ctx = SimpleNamespace(target_temp=300.0)
        p1 = wrapper.compute(state, ctx, (FORCES, POTENTIAL_ENERGY))
        p2 = wrapper.compute(state, ctx, (FORCES, POTENTIAL_ENERGY))
        wrapper.invalidate()
        p3 = wrapper.compute(state, ctx, (FORCES, POTENTIAL_ENERGY))
        assert np.allclose(p1.forces, p2.forces)
        assert np.allclose(p1.forces, p3.forces)

    def test_bias_wrapper_read_only_and_cache_distinguishes_bias_identity(self):
        from pydyn.bias.centroid import CentroidBiasBeadEvaluator, HarmonicUmbrella
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY
        from tests.test_pimd_ops import HarmonicProvider
        from pydyn.dynamics import BeadForceEvaluator

        class SameParamAltBias:
            def __init__(self, scale):
                self._scale = scale

            def parameters(self):
                return {"k": 1.0}

            def evaluate(self, positions, cell=None, side_array=None):
                pos = np.asarray(positions, dtype=float)
                return {
                    "energy": float(self._scale),
                    "forces": np.full_like(pos, self._scale),
                    "virial": np.zeros((3, 3), dtype=float),
                }

        b1 = SameParamAltBias(1.0)
        b2 = SameParamAltBias(5.0)
        wrapper = CentroidBiasBeadEvaluator(
            BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY)), b1
        )
        with pytest.raises(AttributeError):
            wrapper.bias = b2

        from types import SimpleNamespace
        state, _ = _system(np.zeros(2))
        ctx = SimpleNamespace(target_temp=300.0)
        p1 = wrapper.compute(state, ctx, (FORCES, POTENTIAL_ENERGY))
        # Even if private attribute is swapped, cache must miss because bias identity differs
        wrapper._bias = b2
        p2 = wrapper.compute(state, ctx, (FORCES, POTENTIAL_ENERGY))
        assert float(p2.energy.mean() - p1.energy.mean()) == pytest.approx(4.0)
