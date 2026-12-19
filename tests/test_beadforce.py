"""Tests for bead-resolved force routing.
bead 级力路由的测试。

These use NumPy arrays and a fake provider, so they run on a login node without
CUDA.  The fake provider deliberately reuses one scratch array per property and
returns it on every call, which is how native providers such as NEP behave: a
wrapper that keeps the returned reference instead of copying it would give every
bead the last bead's result, and these tests catch exactly that.

这些测试使用 NumPy 数组与假 provider，因此无需 CUDA 即可在登录节点运行。假 provider 刻意
对每个属性复用同一块临时数组并在每次调用时返回它——NEP 等原生 provider 正是这种行为：
若封装层保留返回引用而不复制，每个 bead 都会拿到最后一个 bead 的结果，而这些测试正是抓这点。

Not covered: real providers, device-to-device copies and CuPy stream semantics,
which need a compute node.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from pydyn.dynamics.pimd.beadforce import BeadForceEvaluator, BeadView
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension, State

pytestmark = pytest.mark.usefixtures("numpy_state")

N_ATOMS = 5
P_BEADS = 4


def _make_state(P: int = P_BEADS, seed: int = 2):
    """NumPy-backed State with a populated ring-polymer extension."""
    rng = np.random.default_rng(seed)
    extension = RingPolymerExtension(
        bead_r=rng.standard_normal((P, N_ATOMS, 3)),
        bead_p=rng.standard_normal((P, N_ATOMS, 3)),
        P=P,
        T_ref=300.0,
        nm_factor=np.ones(P),
    )
    state = State(
        r=extension.bead_r.mean(axis=0),
        p=extension.bead_p.mean(axis=0),
        m=np.linspace(1.0, 12.0, N_ATOMS),
        box=np.eye(3) * 20.0,
        atomic_number=np.arange(1, N_ATOMS + 1),
        pbc=np.array([True, True, True]),
        extensions=[extension],
    )
    return state, extension


class FakeProvider:
    """Provider that borrows one scratch array per property and reuses it.

    每个属性复用一块临时数组并返回引用，模拟原生 provider 的借用存储。
    """

    #: Geometry-only dependencies, as every supported provider must declare.
    cache_state_fields = frozenset({"r", "box", "atomic_number", "pbc"})
    cache_context_fields = frozenset()

    def __init__(
        self,
        outputs=(FORCES,),
        *,
        dtype=np.float64,
        nonfinite=False,
        skip_property=None,
        parameters=None,
        raise_at=None,
        geometry_gain=0.0,
    ):
        self.outputs = tuple(outputs)
        self.dtype = dtype
        self.nonfinite = nonfinite
        self.skip_property = skip_property
        self.calls = 0
        self.views = []
        self.invalidated = False
        self._scratch = {}
        self._parameters = {} if parameters is None else parameters
        self.raise_at = raise_at
        self.geometry_gain = geometry_gain

    def cache_parameter_key(self):
        return tuple(sorted(self._parameters.items()))

    def validate_properties(self, properties):
        missing = [p for p in properties if p not in self.outputs]
        if missing:
            raise ValueError(f"provider cannot provide {missing}")

    def compute_fresh(self, view, context, properties):
        self.calls += 1
        self.views.append(view)
        if self.raise_at is not None and self.calls == self.raise_at:
            raise RuntimeError("provider failure injected by the test")
        result = {}
        for prop in properties:
            if self.skip_property == prop:
                continue
            if prop == FORCES:
                shape = (view.N, 3)
                # ``geometry_gain`` makes the force depend on the bead geometry,
                # so a test can tell "old geometry" from "new geometry" in the
                # returned values instead of only counting calls.
                offset = self.geometry_gain * float(np.mean(view.r))
                value = float(view.bead_index) + 0.5 + offset
            elif prop == POTENTIAL_ENERGY:
                shape = ()
                value = float(view.bead_index) * 10.0
            elif prop == VIRIAL:
                shape = (3, 3)
                value = float(view.bead_index) * 100.0
            else:
                raise ValueError(f"unexpected property {prop}")

            scratch = self._scratch.get(prop)
            if scratch is None or scratch.shape != shape:
                scratch = np.empty(shape, dtype=self.dtype)
                self._scratch[prop] = scratch
            scratch[...] = value
            if self.nonfinite:
                scratch[...] = np.nan
            result[prop] = scratch
        return result

    def invalidate(self, fields=None, *, state=None, context=None):
        self.invalidated = True


class TestBeadView:
    """The view is a private, read-only window onto one bead."""

    def test_fields_come_from_the_right_bead(self):
        state, extension = _make_state()
        view = BeadView(state, 2)
        assert view.bead_index == 2
        assert view.N == N_ATOMS
        assert np.allclose(view.r, extension.bead_r[2])
        assert np.allclose(view.p, extension.bead_p[2])
        assert np.allclose(view.m, state.local.m)
        assert np.allclose(view.box, state.box)
        assert np.array_equal(view.atomic_number, state.local.atomic_number)
        assert np.array_equal(view.pbc, state.pbc)

    def test_volume_supports_item(self):
        state, _ = _make_state()
        assert BeadView(state, 0).volume.item() == pytest.approx(8000.0)

    def test_arrays_are_owned_copies(self):
        """Even with the read-only flag lifted, the copy protects the source."""
        state, extension = _make_state()
        before = extension.bead_r.copy()
        view = BeadView(state, 1)
        view.r.flags.writeable = True
        view.r[...] = 0.0
        assert np.array_equal(extension.bead_r, before)

    def test_numpy_copies_are_not_writeable(self):
        state, _ = _make_state()
        view = BeadView(state, 0)
        with pytest.raises(ValueError):
            view.r[0, 0] = 1.0

    def test_has_no_per_bead_extension(self):
        state, _ = _make_state()
        view = BeadView(state, 0)
        assert view.has_extension("spin") is False
        with pytest.raises(KeyError, match="per-bead extension"):
            view.get_extension("spin")

    def test_rejects_out_of_range_index(self):
        state, _ = _make_state()
        with pytest.raises(IndexError):
            BeadView(state, P_BEADS)

    def test_requires_populated_extension(self):
        state, extension = _make_state()
        extension.bead_r = None
        with pytest.raises(ValueError, match="populated"):
            BeadView(state, 0)


class TestPacketOwnership:
    """The packet must own its arrays, not alias provider storage."""

    def test_forces_are_distinct_per_bead(self):
        """A borrowed scratch array would make every bead equal to the last."""
        state, _ = _make_state()
        provider = FakeProvider(outputs=(FORCES,))
        packet = BeadForceEvaluator(provider).compute(state)
        for index in range(P_BEADS):
            assert np.allclose(packet.forces[index], index + 0.5)

    def test_packet_survives_provider_reuse(self):
        state, _ = _make_state()
        provider = FakeProvider(outputs=(FORCES,))
        evaluator = BeadForceEvaluator(provider)
        packet = evaluator.compute(state)
        snapshot = packet.forces.copy()
        # Change the geometry so the provider runs again and reuses its scratch.
        state.get_extension(RingPolymerExtension.descriptor).bead_r += 0.1
        evaluator.compute(state)
        assert np.array_equal(snapshot, packet.forces)
        assert np.allclose(packet.forces[0], 0.5)

    def test_all_properties_assembled(self):
        state, _ = _make_state()
        provider = FakeProvider(outputs=(FORCES, POTENTIAL_ENERGY, VIRIAL))
        packet = BeadForceEvaluator(
            provider, (FORCES, POTENTIAL_ENERGY, VIRIAL)
        ).compute(state)
        assert packet.forces.shape == (P_BEADS, N_ATOMS, 3)
        assert packet.energy.shape == (P_BEADS,)
        assert packet.virial.shape == (P_BEADS, 3, 3)
        assert np.allclose(packet.energy, np.arange(P_BEADS) * 10.0)
        assert np.allclose(packet.virial[:, 0, 0], np.arange(P_BEADS) * 100.0)


class TestCaching:
    """One evaluation per bead, reused until the geometry moves."""

    def test_evaluates_once_per_bead(self):
        state, _ = _make_state()
        provider = FakeProvider()
        evaluator = BeadForceEvaluator(provider)
        evaluator.compute(state)
        assert provider.calls == P_BEADS

    def test_same_geometry_hits(self):
        state, _ = _make_state()
        provider = FakeProvider()
        evaluator = BeadForceEvaluator(provider)
        first = evaluator.compute(state)
        second = evaluator.compute(state)
        assert provider.calls == P_BEADS
        assert first is second

    def test_momentum_change_still_hits(self):
        """The reuse contract: only geometry decides, not momenta."""
        state, extension = _make_state()
        provider = FakeProvider()
        evaluator = BeadForceEvaluator(provider)
        evaluator.compute(state)
        extension.bead_p += 0.5
        evaluator.compute(state)
        assert provider.calls == P_BEADS

    def test_bead_move_misses(self):
        state, extension = _make_state()
        provider = FakeProvider()
        evaluator = BeadForceEvaluator(provider)
        evaluator.compute(state)
        extension.bead_r[2, 0, 0] += 1e-12
        evaluator.compute(state)
        assert provider.calls == 2 * P_BEADS

    def test_cell_change_misses(self):
        state, _ = _make_state()
        provider = FakeProvider()
        evaluator = BeadForceEvaluator(provider)
        evaluator.compute(state)
        state.box = state.box * 1.01
        evaluator.compute(state)
        assert provider.calls == 2 * P_BEADS

    @pytest.mark.parametrize("field", ["atomic_number", "pbc"])
    def test_species_and_boundary_changes_miss(self, field):
        state, _ = _make_state()
        provider = FakeProvider()
        evaluator = BeadForceEvaluator(provider)
        evaluator.compute(state)
        if field == "atomic_number":
            state.local.atomic_number = state.local.atomic_number + 1
        else:
            state.pbc = np.array([True, True, False])
        evaluator.compute(state)
        assert provider.calls == 2 * P_BEADS

    def test_invalidate_forces_a_miss(self):
        state, _ = _make_state()
        provider = FakeProvider()
        evaluator = BeadForceEvaluator(provider)
        evaluator.compute(state)
        evaluator.invalidate()
        evaluator.compute(state)
        assert provider.calls == 2 * P_BEADS

    def test_invalidate_accepts_driver_signature(self):
        state, _ = _make_state()
        provider = FakeProvider()
        evaluator = BeadForceEvaluator(provider)
        evaluator.compute(state)
        evaluator.invalidate(["r"], state=state, context=None)
        evaluator.compute(state)
        assert provider.calls == 2 * P_BEADS
        assert provider.invalidated


class TestFailurePublishing:
    """A failed evaluation must not leave a key that matches the old packet."""

    def test_failure_does_not_publish_new_geometry(self):
        """The review's counterexample, with values that identify the geometry."""
        state, extension = _make_state(P=2)
        provider = FakeProvider(outputs=(FORCES,), geometry_gain=1.0)
        evaluator = BeadForceEvaluator(provider)

        # First success on geometry A: force = index + 0.5 + mean(r) = 1.5.
        extension.bead_r[...] = 1.0
        first = evaluator.compute(state)
        assert np.allclose(first.forces[0], 1.5)
        calls_after_success = provider.calls

        # Geometry B fails partway through the evaluation.
        extension.bead_r[...] = 2.0
        provider.raise_at = calls_after_success + 2
        with pytest.raises(RuntimeError, match="injected"):
            evaluator.compute(state)

        # Retry with the provider repaired: it must re-evaluate B, not reuse A.
        provider.raise_at = None
        second = evaluator.compute(state)
        assert provider.calls > calls_after_success + 2
        assert np.allclose(second.forces[0], 2.5)
        assert second is not first

    def test_failure_keeps_previous_packet_consistent(self):
        """The cache keeps the old geometry/packet pair, never a mixed one."""
        state, extension = _make_state(P=2)
        provider = FakeProvider(outputs=(FORCES,))
        evaluator = BeadForceEvaluator(provider)
        extension.bead_r[...] = 1.0
        first = evaluator.compute(state)

        extension.bead_r[...] = 2.0
        provider.raise_at = provider.calls + 1
        with pytest.raises(RuntimeError):
            evaluator.compute(state)

        # Rolling back the geometry must hit the still-consistent old entry.
        extension.bead_r[...] = 1.0
        again = evaluator.compute(state)
        assert again is first


class TestProviderDependencies:
    """Only declared geometry-only providers may be cached by geometry."""

    def test_rejects_undeclared_provider(self):
        class Unknown:
            def compute_fresh(self, view, context, properties):
                return {FORCES: np.zeros((view.N, 3))}

        with pytest.raises(ValueError, match="does not declare"):
            BeadForceEvaluator(Unknown())

    def test_rejects_context_dependence(self):
        class Contextual(FakeProvider):
            cache_context_fields = frozenset({"scale"})

        with pytest.raises(ValueError, match="context fields"):
            BeadForceEvaluator(Contextual())

    def test_physical_geometry_ids_preserve_bead_cache_lifetime(self):
        class Geometric(FakeProvider):
            cache_state_fields = frozenset({"atom.position", "system.cell",
                                            "atom.atomic_number", "system.periodicity"})

        state, extension = _make_state()
        provider = Geometric()
        evaluator = BeadForceEvaluator(provider)
        first = evaluator.compute(state)
        assert evaluator.compute(state) is first
        extension.bead_r[0, 0, 0] += 0.01
        assert evaluator.compute(state) is not first
        assert provider.calls == 2 * P_BEADS

    @pytest.mark.parametrize("momentum", ["p", "atom.momentum"])
    def test_rejects_non_geometry_state_field(self, momentum):
        class MomentumDependent(FakeProvider):
            cache_state_fields = frozenset({"r", momentum})

        with pytest.raises(ValueError, match="cannot cover"):
            BeadForceEvaluator(MomentumDependent())

    def test_parameter_change_misses(self):
        """The review's counterexample: a factor change must not hit."""
        state, _ = _make_state()
        provider = FakeProvider(parameters={"factor": 1.0})
        evaluator = BeadForceEvaluator(provider)
        evaluator.compute(state)
        calls = provider.calls
        provider._parameters = {"factor": 3.0}
        evaluator.compute(state)
        assert provider.calls == calls + P_BEADS

    def test_unchanged_parameters_hit(self):
        state, _ = _make_state()
        provider = FakeProvider(parameters={"factor": 1.0})
        evaluator = BeadForceEvaluator(provider)
        evaluator.compute(state)
        evaluator.compute(state)
        assert provider.calls == P_BEADS

    def test_extra_key_participates(self):
        state, _ = _make_state()
        provider = FakeProvider()
        token = {"value": 1}
        evaluator = BeadForceEvaluator(provider, extra_key=lambda s: token["value"])
        evaluator.compute(state)
        calls = provider.calls
        token["value"] = 2
        evaluator.compute(state)
        assert provider.calls == calls + P_BEADS

    def test_validate_properties_accepts_driver_shape(self):
        provider = FakeProvider(outputs=(FORCES,))
        BeadForceEvaluator(provider, (FORCES,)).validate_properties([FORCES])
        with pytest.raises(ValueError, match="outside the configured superset"):
            BeadForceEvaluator(provider, (FORCES,)).validate_properties([VIRIAL])


class TestContract:
    """Misconfiguration must fail loudly, not produce a plausible packet."""

    def test_validate_properties_propagates(self):
        provider = FakeProvider(outputs=(FORCES,))
        with pytest.raises(ValueError, match="cannot provide"):
            BeadForceEvaluator(provider, (FORCES, VIRIAL)).validate_properties()

    def test_rejects_unsupported_property(self):
        with pytest.raises(ValueError, match="unsupported bead properties"):
            BeadForceEvaluator(FakeProvider(), ("magnetic_forces",))

    def test_rejects_empty_properties(self):
        with pytest.raises(ValueError, match="at least one property"):
            BeadForceEvaluator(FakeProvider(), ())

    def test_requesting_outside_superset_raises(self):
        state, _ = _make_state()
        evaluator = BeadForceEvaluator(FakeProvider(outputs=(FORCES,)), (FORCES,))
        with pytest.raises(ValueError, match="outside the configured superset"):
            evaluator.compute(state, properties=(VIRIAL,))

    def test_missing_property_in_result_raises(self):
        state, _ = _make_state()
        provider = FakeProvider(outputs=(FORCES,), skip_property=FORCES)
        with pytest.raises(ValueError, match="did not return requested property"):
            BeadForceEvaluator(provider).compute(state)

    def test_wrong_force_shape_raises(self):
        class BadShape(FakeProvider):
            def compute_fresh(self, view, context, properties):
                return {FORCES: np.zeros((view.N, 2))}

        state, _ = _make_state()
        with pytest.raises(ValueError, match="has shape"):
            BeadForceEvaluator(BadShape()).compute(state)

    def test_wrong_dtype_raises(self):
        state, _ = _make_state()
        provider = FakeProvider(dtype=np.float32)
        with pytest.raises(ValueError, match="expected float64"):
            BeadForceEvaluator(provider).compute(state)

    def test_non_finite_raises(self):
        state, _ = _make_state()
        provider = FakeProvider(nonfinite=True)
        with pytest.raises(ValueError, match="non-finite"):
            BeadForceEvaluator(provider).compute(state)

    def test_finiteness_check_can_be_disabled(self):
        state, _ = _make_state()
        provider = FakeProvider(nonfinite=True)
        packet = BeadForceEvaluator(provider, check_finite=False).compute(state)
        assert np.isnan(packet.forces).all()

    def test_requires_populated_extension(self):
        state, extension = _make_state()
        extension.bead_r = None
        with pytest.raises(ValueError, match="populated"):
            BeadForceEvaluator(FakeProvider()).compute(state)

    def test_require_rejects_absent_property(self):
        state, _ = _make_state()
        packet = BeadForceEvaluator(FakeProvider(outputs=(FORCES,))).compute(state)
        assert packet.available == frozenset({FORCES})
        with pytest.raises(KeyError, match="was not requested"):
            packet.require(VIRIAL)

    def test_require_returns_requested_property(self):
        state, _ = _make_state()
        packet = BeadForceEvaluator(FakeProvider(outputs=(FORCES,))).compute(state)
        forces = packet.require(FORCES)
        assert forces.shape == (P_BEADS, N_ATOMS, 3)
        assert np.allclose(forces[0], 0.5)


class TestRealEvaluatorRouting:
    """The dependency check must see through a real ForceEvaluator."""

    def test_context_dependent_model_rejected_via_registry(self):
        """The review's second counterexample, using real routing classes."""
        from pydyn.forces.base import ForceModel
        from pydyn.forces.evaluator import ForceEvaluator
        from pydyn.forces.properties import FORCES

        class ScaledModel(ForceModel):
            implemented_properties = [FORCES]
            cache_state_fields = frozenset({"r"})
            cache_context_fields = frozenset({"scale"})

            def compute(self, view, context, properties=None):
                properties, should_compute = self.begin_compute(
                    view, context, properties
                )
                if not should_compute:
                    return
                if FORCES in properties:
                    self.results[FORCES] = (
                        np.ones((view.N, 3)) * getattr(context, "scale", 1.0)
                    )

        evaluator = ForceEvaluator.from_model(ScaledModel())
        with pytest.raises(ValueError, match="context fields"):
            BeadForceEvaluator(evaluator)

    def test_nep_like_model_accepted_via_registry(self):
        """A geometry-only model passes, so the check is not a blanket refusal."""
        from pydyn.forces.base import ForceModel
        from pydyn.forces.evaluator import ForceEvaluator
        from pydyn.forces.properties import FORCES

        class PlainModel(ForceModel):
            implemented_properties = [FORCES]
            cache_state_fields = frozenset({"r", "box", "atomic_number", "pbc"})
            cache_context_fields = frozenset()

            def compute(self, view, context, properties=None):
                properties, should_compute = self.begin_compute(
                    view, context, properties
                )
                if not should_compute:
                    return
                if FORCES in properties:
                    self.results[FORCES] = np.zeros((view.N, 3))

        BeadForceEvaluator(ForceEvaluator.from_model(PlainModel()))


class SignedProvider(FakeProvider):
    """Providers with equal parameter keys can still evaluate different models."""

    def __init__(self, sign):
        self.gain = np.ones(1)
        super().__init__(
            outputs=(FORCES, POTENTIAL_ENERGY), parameters={"gain": self.gain}
        )
        self.sign = sign

    def compute_fresh(self, state, context, properties):
        result = super().compute_fresh(state, context, properties)
        for array in result.values():
            array[...] = self.sign * self.gain[0]
        return result


def test_registry_free_adapter_caches_current_provider_and_parameters():
    class Adapter:
        bead_route_passthrough = True

        def providers(self):
            return (self.active,)

        def compute_fresh(self, state, context, properties):
            return self.active.compute_fresh(state, context, properties)

    state, _ = _make_state()
    positive, negative = SignedProvider(1), SignedProvider(-1)
    adapter = Adapter()
    adapter.active = positive
    evaluator = BeadForceEvaluator(adapter)

    first = evaluator.compute(state)
    np.testing.assert_array_equal(first.forces, 1.0)
    assert evaluator.compute(state, SimpleNamespace(target_temp=600.0)) is first
    assert positive.calls == P_BEADS

    adapter.active = negative
    second = evaluator.compute(state)
    np.testing.assert_array_equal(second.forces, -1.0)
    assert evaluator.compute(state) is second
    assert negative.calls == P_BEADS

    negative.gain[0] = 2.0
    np.testing.assert_array_equal(evaluator.compute(state).forces, -2.0)
    np.testing.assert_array_equal(first.forces, 1.0)
    np.testing.assert_array_equal(second.forces, -1.0)
    assert negative.calls == 2 * P_BEADS


@pytest.mark.parametrize("route", ["providers", "model_for"])
@pytest.mark.parametrize("dependency", ["temperature", "unknown-context", "unknown-state"])
def test_adapter_cannot_reuse_child_forces_across_its_own_input_changes(route, dependency):
    class Adapter:
        cache_state_fields = None if dependency == "unknown-state" else frozenset({"r"})
        cache_context_fields = {
            "temperature": frozenset({"target_temp"}),
            "unknown-context": None,
            "unknown-state": frozenset(),
        }[dependency]

        def __init__(self):
            self.child = SignedProvider(1.0)
            if route == "model_for":
                self.model_for = {FORCES: self.child}.__getitem__

        def cache_parameter_key(self):
            return ()

        def providers(self):
            return (self.child,)

        def compute_fresh(self, view, context, properties):
            result = self.child.compute_fresh(view, context, properties)
            if dependency == "unknown-state":
                scale = view.p[0, 0]
            else:
                scale = context.target_temp / 300.0
            return {FORCES: scale * result[FORCES]}

    state, extension = _make_state()
    cold = SimpleNamespace(target_temp=300.0)
    if dependency == "unknown-state":
        state.local.p[0, 0] = extension.bead_p[:, 0, 0] = 1.0

    # An adapter with dependencies outside the geometry cache may be refused
    # explicitly or evaluated through a route that accounts for those inputs.
    try:
        evaluator = BeadForceEvaluator(Adapter())
        first = evaluator.compute(state, cold)
    except ValueError as error:
        assert any(word in str(error).lower() for word in ("dependenc", "cache", "context"))
        return
    np.testing.assert_array_equal(first.forces, 1.0)

    if dependency == "unknown-state":
        state.local.p[0, 0] = extension.bead_p[:, 0, 0] = 2.0
        changed = cold
    else:
        changed = SimpleNamespace(target_temp=600.0)

    actual = evaluator.compute(state, changed)
    independent = BeadForceEvaluator(Adapter()).compute(state, changed)
    np.testing.assert_array_equal(independent.forces, 2.0)
    np.testing.assert_array_equal(actual.forces, independent.forces)
    np.testing.assert_array_equal(first.forces, 1.0)


@pytest.mark.parametrize(
    "resolution", ["explicit", "incomplete-route", "incomplete-providers", "opaque"]
)
def test_registry_free_adapter_tracks_property_routes_or_evaluates_fresh(resolution):
    state, extension = _make_state()
    coordinates = extension.bead_r.copy()
    positive, negative = SignedProvider(1), SignedProvider(-1)
    routes = {FORCES: positive, POTENTIAL_ENERGY: negative}

    class Adapter:
        cache_state_fields = frozenset({"r"})
        cache_context_fields = frozenset()

        def cache_parameter_key(self):
            return ()

        def providers(self):
            if resolution == "incomplete-providers":
                return positive, None
            return positive, negative

        def compute_fresh(self, view, context, properties):
            view.r.flags.writeable = True
            view.r[0, 0] += 100.0
            return {
                prop: routes[prop].compute_fresh(view, context, [prop])[prop]
                for prop in properties
            }

    adapter = Adapter()
    if resolution == "explicit":
        adapter.model_for = routes.__getitem__
    elif resolution == "incomplete-route":
        adapter.model_for = lambda prop: routes[prop] if prop == FORCES else None
    evaluator = BeadForceEvaluator(adapter, (FORCES, POTENTIAL_ENERGY))

    first = evaluator.compute(state)
    np.testing.assert_array_equal(first.forces, 1.0)
    np.testing.assert_array_equal(first.energy, -1.0)
    same_input = evaluator.compute(state)
    assert (same_input is first) == (resolution == "explicit")

    routes[FORCES], routes[POTENTIAL_ENERGY] = routes[POTENTIAL_ENERGY], routes[FORCES]
    swapped = evaluator.compute(state)
    np.testing.assert_array_equal(swapped.forces, -1.0)
    np.testing.assert_array_equal(swapped.energy, 1.0)
    np.testing.assert_array_equal(first.forces, 1.0)
    np.testing.assert_array_equal(first.energy, -1.0)
    np.testing.assert_array_equal(extension.bead_r, coordinates)


class TestParameterKeyOwnership:
    """R3: a nested parameter array must be snapshotted, not aliased."""

    @staticmethod
    def _owns_array(value, target) -> bool:
        """True when ``value`` contains ``target`` by identity."""
        if value is target:
            return True
        if isinstance(value, (tuple, list)):
            return any(
                TestParameterKeyOwnership._owns_array(item, target)
                for item in value
            )
        return False

    def test_nested_array_mutation_is_detected(self):
        state, _ = _make_state(2)
        provider = FakeProvider(parameters={"value": np.array([2.0])})
        bead = BeadForceEvaluator(provider, (FORCES,))

        first = bead.compute(state)
        assert np.allclose(first.forces[0], 0.5)
        calls = provider.calls

        # The stored key must hold its own copy: keeping a reference would make
        # it change together with the provider, so the comparison would always
        # succeed and the stale packet would be returned forever.
        # 存储的键必须持有自己的副本：只保存引用会让它随 provider 一起改变，比较永远成立，
        # 过期力包就会被永久返回。
        assert not self._owns_array(bead._geometry, provider._parameters["value"])

        provider._parameters["value"][0] = 7.0

        second = bead.compute(state)
        assert provider.calls > calls
        assert second is not first

    def test_unmutated_parameters_still_hit(self):
        """Snapshotting must not turn every call into a miss."""
        state, _ = _make_state(2)
        provider = FakeProvider(parameters={"value": np.array([2.0])})
        bead = BeadForceEvaluator(provider, (FORCES,))
        bead.compute(state)
        calls = provider.calls
        bead.compute(state)
        assert provider.calls == calls
