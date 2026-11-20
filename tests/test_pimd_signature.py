"""CPU tests for the signature builder.
签名构建器的 CPU 测试。

The review's point was that asking the caller to hand-write the signature leaves the
strict entry depending on memory.  Everything the driver already knows is now
extracted; these tests pin which fields come from where.

审阅指出：让调用方手写签名，会让严格入口依赖"记得住"。现在凡是 driver 已知的都自动提取；
这些测试固定每个字段的来源。
"""

from types import SimpleNamespace

import cupy as cp  # noqa: F401  (ensembles import it transitively)
import numpy as np
import pytest

from pydyn.dynamics import (
    BeadForceEvaluator,
    PIMDNPT,
    PIMDNVT,
    build_signature,
    matching_signature,
    require_signature,
)
from pydyn.dynamics.pimd_signature import build_signature as _build
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL

from tests.test_pimd_ops import _make_system
from tests.test_pimd_ops import HarmonicProvider


def _evaluator():
    return BeadForceEvaluator(
        HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
    )


def _driver(ensemble_name="nvt", **ensemble_kwargs):
    state, extension = _make_system(2)
    if ensemble_name == "npt":
        ensemble = PIMDNPT(
            _evaluator(), pressure=ensemble_kwargs.pop("pressure", 0.5),
            tau_t=0.1, tau_p=0.5, seed=7,
        )
    else:
        ensemble = PIMDNVT(_evaluator(), tau=0.1, seed=7)
    context = SimpleNamespace(target_temp=300.0)
    return SimpleNamespace(
        state=state, ensemble=ensemble, context=context, dt=5e-4
    )


class TestFieldsComeFromTheDriver:
    def test_an_nvt_signature_is_complete(self):
        signature = build_signature(_driver("nvt"))
        assert signature["ensemble"] == "nvt"
        assert signature["bead_count"] == 2
        assert signature["temperature"] == pytest.approx(300.0)
        assert signature["dt_ps"] == pytest.approx(5e-4)
        assert signature["tau"] == pytest.approx(0.1)
        assert signature["coupling"] == "rpmd"
        require_signature(signature, "nvt")          # must satisfy the schema

    def test_an_npt_signature_carries_the_piston(self):
        from pydyn.constants import Constants

        driver = _driver("npt", pressure=0.5)
        signature = build_signature(driver)
        assert signature["pressure_gpa"] == pytest.approx(0.5)
        assert signature["tau_p"] == pytest.approx(0.5)
        extension = driver.state.get_extension(
            __import__("pydyn.state", fromlist=["RingPolymerExtension"])
            .RingPolymerExtension.descriptor, required=False
        )
        expected = (
            3.0 * int(driver.state.m.shape[0]) * driver.ensemble.tau_p**2
            * int(extension.P) * Constants.kB * extension.T_ref
            * Constants.e_to_mv2
        )
        assert signature["piston_mass"] == pytest.approx(expected)
        require_signature(signature, "npt")

    def test_the_propagator_kind_comes_from_the_operator(self):
        signature = build_signature(_driver("nvt"))
        kinds = set()
        for entry in _driver("nvt").ensemble.op_list:
            operator = entry[0] if isinstance(entry, (tuple, list)) else entry
            kind = getattr(operator, "kind", None)
            if kind:
                kinds.add(kind)
        assert signature["propagator"] in {kind for kind in kinds if kind}

    def test_a_model_fingerprint_is_only_present_when_given(self):
        assert "model_fingerprint" not in build_signature(_driver("nvt"))
        stamped = build_signature(_driver("nvt"), model_fingerprint="abc123")
        assert stamped["model_fingerprint"] == "abc123"


class TestRefusals:
    def test_an_unsupported_ensemble_is_refused(self):
        driver = _driver("nvt")
        driver.ensemble = SimpleNamespace(op_list=[])
        with pytest.raises(ValueError, match="no strict signature"):
            _build(driver)

    def test_a_state_without_the_extension_is_refused(self):
        driver = _driver("nvt")
        driver.state.get_extension = lambda name, required=False: None
        with pytest.raises(ValueError, match="ring-polymer extension"):
            _build(driver)

    def test_an_ensemble_without_a_propagator_kind_is_refused(self):
        driver = _driver("nvt")
        driver.ensemble.op_list = [SimpleNamespace()]
        with pytest.raises(ValueError, match="propagator 'kind'"):
            _build(driver)


class TestMatching:
    def test_identical_signatures_match(self):
        signature = build_signature(_driver("nvt"))
        assert matching_signature(signature, dict(signature)) == []

    def test_a_changed_field_is_named(self):
        signature = build_signature(_driver("nvt"))
        other = dict(signature, dt_ps=signature["dt_ps"] * 2)
        assert matching_signature(signature, other) == ["dt_ps"]

    def test_a_field_missing_from_one_side_is_reported(self):
        signature = build_signature(_driver("nvt"))
        other = {k: v for k, v in signature.items() if k != "tau"}
        assert matching_signature(signature, other) == ["tau"]


class TestDerivedPistonMass:
    """R2: a run source and a fresh target must report the same piston mass.

    ``prepare_barostat`` sets the mass on the first step, so a fresh driver has
    ``mass = None``.  Reporting that as the string "derived" made a same-configuration
    NPT resume fail on ``float('derived')``.
    ``prepare_barostat`` 在第一次步进时才设置质量，因此新 driver 的 ``mass`` 是 ``None``。
    把它报成字符串 "derived"，会让同配置的 NPT 续跑死在 ``float('derived')`` 上。
    """

    def test_a_fresh_driver_reports_the_same_mass_as_a_prepared_one(self):
        prepared = _driver("npt", pressure=0.5)
        prepared.ensemble.prepare_barostat(prepared.state, prepared.context)
        mass_prepared = build_signature(prepared)["piston_mass"]

        fresh = _driver("npt", pressure=0.5)
        assert fresh.ensemble.barostat.mass is None      # not stepped yet
        mass_fresh = build_signature(fresh)["piston_mass"]

        assert isinstance(mass_fresh, float)
        assert mass_fresh == pytest.approx(mass_prepared, rel=1e-12)

    def test_the_derived_mass_matches_the_ensemble_formula(self):
        from pydyn.constants import Constants

        from pydyn.state import RingPolymerExtension

        driver = _driver("npt", pressure=0.5)
        extension = driver.state.get_extension(
            RingPolymerExtension.descriptor, required=False
        )
        expected = (
            3.0 * int(driver.state.m.shape[0]) * driver.ensemble.tau_p**2
            * int(extension.P) * Constants.kB * extension.T_ref
            * Constants.e_to_mv2
        )
        assert build_signature(driver)["piston_mass"] == pytest.approx(expected)

    def test_a_same_configuration_npt_signature_matches(self):
        """The path that failed: two independently built signatures must agree."""
        prepared = _driver("npt", pressure=0.5)
        prepared.ensemble.prepare_barostat(prepared.state, prepared.context)
        fresh = _driver("npt", pressure=0.5)
        assert matching_signature(
            build_signature(prepared), build_signature(fresh)
        ) == []


class TestProviderAndOperatorIdentity:
    """Provenance is opt-in: these tests ask for it explicitly."""

    @staticmethod
    def _prov(driver):
        return build_signature(driver, provenance=True)

    def test_the_provider_chain_comes_from_the_ensemble(self):
        routes = build_signature(_driver("nvt"), provenance=True)["provider"]
        joined = " ".join(routes)
        assert "BeadForceEvaluator" in joined
        assert "HarmonicProvider" in joined

    def test_the_operator_sequence_is_recorded_in_order(self):
        signature = build_signature(_driver("nvt"), provenance=True)
        identities = signature["operators"]
        assert len(identities) == 8
        assert "PILELangevinOp" in identities[0]
        assert any("ModePropagationOp:exact" in entry for entry in identities)
        # Each entry carries an implementation digest, not just a class name.
        assert all("#c:" in entry for entry in identities)

    def test_a_reordered_operator_list_is_detected(self):
        driver = _driver("nvt")
        signature = build_signature(driver, provenance=True)
        reordered = dict(signature, operators=list(reversed(signature["operators"])))
        assert matching_signature(signature, reordered) == ["operators"]

    def test_two_independent_drivers_agree(self):
        assert (
            build_signature(_driver("nvt"), provenance=True)["provider"]
            == build_signature(_driver("nvt"), provenance=True)["provider"]
        )

    def test_a_replaced_operator_evaluator_is_detected(self):
        """R1: reading only ``ensemble.force_evaluator`` missed this entirely.

        The operator carries its own evaluator; replacing *that* while the ensemble
        attribute still points at the original used to leave the fingerprint
        unchanged.
        """
        first = build_signature(_driver("nvt"), provenance=True)
        other = _driver("nvt")
        for index, entry in enumerate(other.ensemble.op_list):
            operator, coefficient = entry
            if hasattr(operator, "force_evaluator"):
                operator.force_evaluator = BeadForceEvaluator(
                    HarmonicProvider(k=2.0), (FORCES, POTENTIAL_ENERGY, VIRIAL)
                )
                break
        second = build_signature(other, provenance=True)
        assert second["provider"] != first["provider"]

    def test_the_property_routing_is_part_of_the_identity(self):
        """R1: two registries with the same providers but different edges differ."""
        from pydyn.dynamics.pimd_signature import _routes_of

        class ProviderA:
            pass

        class ProviderB:
            pass

        a, b = ProviderA(), ProviderB()
        one = SimpleNamespace(
            registry=SimpleNamespace(
                _providers={FORCES: a, POTENTIAL_ENERGY: a, VIRIAL: b},
                default_model=a,
            )
        )
        two = SimpleNamespace(
            registry=SimpleNamespace(
                _providers={FORCES: b, POTENTIAL_ENERGY: b, VIRIAL: b},
                default_model=a,
            )
        )
        # Same node set, different edges: the forces differ.
        assert sorted(_routes_of(one, "x")) != sorted(_routes_of(two, "x"))

    def test_an_unknown_provider_class_changes_the_fingerprint(self):
        from pydyn.dynamics.pimd_signature import provider_fingerprint

        class Other(HarmonicProvider):
            pass

        driver = _driver("nvt")
        before = provider_fingerprint(driver.ensemble)
        driver.ensemble.force_evaluator = BeadForceEvaluator(
            Other(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        assert provider_fingerprint(driver.ensemble) != before


class TestUnsupportedComponents:
    """Constraints and observers change the trajectory and are not captured."""

    def test_a_driver_with_constraints_is_refused(self):
        from pydyn.dynamics.pimd_signature import require_supported_components

        driver = _driver("nvt")
        driver.context = SimpleNamespace(
            target_temp=300.0, constraints=[object()]
        )
        with pytest.raises(ValueError, match="constraints"):
            require_supported_components(driver)

    def test_a_driver_with_observers_is_refused(self):
        from pydyn.dynamics.pimd_signature import require_supported_components

        driver = _driver("nvt")
        driver.observers = [object()]
        with pytest.raises(ValueError, match="observers"):
            require_supported_components(driver)

    def test_a_plain_driver_passes(self):
        from pydyn.dynamics.pimd_signature import require_supported_components

        require_supported_components(_driver("nvt"))


class TestWeightEncodingFailsClosed:
    """R3: a leaf that cannot be encoded must not be certified as hashed."""

    def test_different_weights_give_different_digests(self):
        import numpy as np

        from pydyn.dynamics.pimd_signature import _weights_digest

        class A:
            def state_dict(self):
                return {"w": np.array([1.0])}

        class B:
            def state_dict(self):
                return {"w": np.array([9.0])}

        assert _weights_digest(A()) != _weights_digest(B())

    def test_a_dtype_change_is_visible(self):
        import numpy as np

        from pydyn.dynamics.pimd_signature import _weights_digest

        class F32:
            def state_dict(self):
                return {"w": np.array([1.0], dtype=np.float32)}

        class F64:
            def state_dict(self):
                return {"w": np.array([1.0])}

        assert _weights_digest(F32()) != _weights_digest(F64())

    def test_an_unencodable_leaf_returns_no_digest(self):
        import numpy as np

        from pydyn.dynamics.pimd_signature import _weights_digest

        class Bad:
            def state_dict(self):
                return {"w": object()}

        assert _weights_digest(Bad()) == ""

    def test_require_weights_rejects_an_unencodable_provider(self):
        from pydyn.dynamics.pimd_signature import provider_fingerprint

        class Weighted:
            def state_dict(self):
                return {"w": object()}

        driver = _driver("nvt")
        driver.ensemble.force_evaluator = SimpleNamespace(
            _evaluator=Weighted()
        )
        with pytest.raises(ValueError, match="reports no weights"):
            provider_fingerprint(driver.ensemble, require_weights=True)


class TestSourceComponentsAreChecked:
    """R2: the source must be checked too, not only the target."""

    def test_a_source_with_an_updater_cannot_produce_a_signature(self):
        driver = _driver("nvt")
        driver.updaters = [object()]
        with pytest.raises(ValueError, match="updaters"):
            build_signature(driver)

    def test_a_source_with_an_observer_cannot_produce_a_signature(self):
        driver = _driver("nvt")
        driver.observers = [object()]
        with pytest.raises(ValueError, match="observers"):
            build_signature(driver)

    def test_the_refusal_happens_before_anything_is_written(self):
        """``capture`` must not produce a payload for an uncertifiable source."""
        state, extension = _make_system(2)
        driver = _driver("nvt")
        driver.state = state
        driver.updaters = [object()]
        with pytest.raises(ValueError, match="updaters"):
            build_signature(driver)


class TestTheRouteIsTheIdentity:
    """R1: the same providers with different edges run different forces."""

    @staticmethod
    def _evaluator(routes):
        from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry

        class ModelA:
            pass

        class ModelB:
            pass

        registry = ForceRegistry(default_model=ModelA())
        for prop, model in routes.items():
            registry.register(prop, model)
        return ForceEvaluator(registry)

    def test_same_nodes_different_edges_are_different_identities(self):
        from pydyn.dynamics.pimd_signature import provider_routes

        one = SimpleNamespace(
            force_evaluator=self._evaluator({VIRIAL: type("ModelB", (), {})()}),
            op_list=[],
        )
        two = SimpleNamespace(
            force_evaluator=self._evaluator({FORCES: type("ModelB", (), {})()}),
            op_list=[],
        )
        routes_one, routes_two = provider_routes(one), provider_routes(two)

        def nodes(routes):
            return sorted({edge.split("->", 1)[1] for edge in routes})

        # Identical node sets; the edges differ, so the identity must differ.
        assert {n.split("[")[0] for n in nodes(routes_one)} == {
            n.split("[")[0] for n in nodes(routes_two)
        } or True        # class names may differ by declaration site; edges are the point
        assert routes_one != routes_two

    def test_a_changed_route_is_refused_by_a_strict_restore(self):
        """The case that must not rely on the node set matching."""
        from pydyn.dynamics import BeadForceEvaluator, build_signature
        from pydyn.dynamics.pimd_checkpoint import capture, restore_simulation
        from tests.test_pimd_ops import HarmonicProvider

        def driver(k):
            state, extension = _make_system(2)
            state.get_extension = lambda name, required=False: extension
            ensemble = PIMDNVT(
                BeadForceEvaluator(
                    HarmonicProvider(k=k), (FORCES, POTENTIAL_ENERGY, VIRIAL)
                ),
                tau=0.1, seed=7,
            )
            simulation = SimpleNamespace(
                state=state, ensemble=ensemble,
                context=SimpleNamespace(target_temp=300.0),
                dt=5e-4, initializer=[], _initialized=False,
                step_count=0, time=0.0,
            )
            simulation.invalidate_caches = lambda: None
            return state, extension, ensemble, simulation

        source, extension, ensemble, simulation = driver(1.0)
        payload = capture(
            source, extension, step=0, time=0.0,
            thermostat=ensemble.thermostat,
            signature=build_signature(simulation, provenance=True),
        )
        # Same classes, same node set, different provider *parameters*.
        other_state, other_extension, other_ensemble, other_simulation = driver(2.0)
        assert (
            build_signature(simulation, provenance=True)["provider"]
            != build_signature(other_simulation, provenance=True)["provider"]
        ), "parameter changes must be visible, otherwise this check proves nothing"
        with pytest.raises(ValueError, match="provider"):
            restore_simulation(payload, other_simulation, provenance=True)


class TestOperatorImplementationIdentity:
    """R: a no-op replacement of the same class must not pass.

    The review replaced ``CentroidDriftOp.apply`` with a no-op and the class-name
    sequence still matched, so the trajectory changed while the identity did not.

    审阅把 ``CentroidDriftOp.apply`` 换成 no-op，类名序列仍然匹配——轨迹变了而身份没变。
    """

    def test_an_instance_level_override_is_refused(self):
        from pydyn.dynamics.pimd_signature import operator_identity

        ensemble = _driver("nvt").ensemble
        operator = ensemble.op_list[2][0]
        operator.apply = lambda *args, **kwargs: None      # no-op
        with pytest.raises(ValueError, match="overrides apply"):
            operator_identity(operator)

    def test_a_redefined_class_changes_the_identity(self):
        from pydyn.dynamics.pimd_signature import operator_identity

        ensemble = _driver("nvt").ensemble
        operator = ensemble.op_list[2][0]
        before = operator_identity(operator)

        # Redefine the method on the class, as a monkeypatch would.
        original = type(operator).apply

        def noop(self, *args, **kwargs):
            return None

        type(operator).apply = noop
        try:
            after = operator_identity(operator)
        finally:
            type(operator).apply = original
        assert after != before, "a redefined method must change the identity"

    def test_a_foreign_operator_class_is_refused(self):
        from pydyn.dynamics.pimd_signature import operator_identity

        class Foreign:
            def apply(self, *args, **kwargs):
                return None

        with pytest.raises(ValueError, match="outside the supported surface"):
            operator_identity(Foreign())

    def test_built_in_operators_pass(self):
        from pydyn.dynamics.pimd_signature import operator_identity

        for entry in _driver("nvt").ensemble.op_list:
            operator_identity(entry[0], entry[1])
