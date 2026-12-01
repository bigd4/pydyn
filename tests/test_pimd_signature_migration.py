"""Strict restore validates the provenance recorded by legacy PIMD writers."""

import math
from types import FunctionType

import numpy as np
import pytest

from pydyn.dynamics.pimd import (
    BeadForceEvaluator,
    BeadKickOp,
    CentroidDriftOp,
    build_signature,
    capture_simulation,
    restore_simulation,
)
from pydyn.dynamics.pimd.signature import operator_identities, operator_identity
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import use_backend
from tests.test_pimd_checkpoint_regressions import _simulation_snapshot
from tests.test_pimd_ops import HarmonicProvider
from tests.test_pimd_resume_end_to_end import _atoms, _driver as _resume_driver
from tests.test_pimd_signature import _driver


LEGACY_MODULE = "pydyn.dynamics.ensembles.pimd"


def test_relocated_operator_provenance_uses_legacy_labels():
    nvt = _driver("nvt").ensemble
    npt = _driver("npt").ensemble
    labels = set(operator_identities(nvt)) | set(operator_identities(npt))
    implementations = {label.split("#")[0] for label in labels}
    assert implementations == {
        f"{LEGACY_MODULE}.{name}"
        for name in (
            "BeadKickOp",
            "CentroidDriftOp",
            "ModePropagationOp:exact",
            "PILELangevinOp",
            "BZPBarostatKickOp",
            "BZPBarostatOUOp",
            "BZPCentroidCellOp",
        )
    }
    assert all(label.split("#")[1].startswith("c:") for label in labels)
    assert all(label.endswith("@0.5") for label in labels)


@pytest.mark.parametrize("module", [LEGACY_MODULE, CentroidDriftOp.__module__])
def test_a_same_named_operator_subclass_cannot_claim_a_legacy_label(module):
    subclass = type("CentroidDriftOp", (CentroidDriftOp,), {"__module__": module})
    with pytest.raises(ValueError, match="outside the supported surface"):
        operator_identity(subclass(), 0.5)


def test_original_bytecode_only_certifies_the_original_apply(monkeypatch):
    ensemble = _driver("nvt").ensemble
    original = CentroidDriftOp.apply
    cloned = FunctionType(original.__code__, original.__globals__, original.__name__)
    monkeypatch.setattr(CentroidDriftOp, "apply", cloned)
    with pytest.raises(ValueError, match="CentroidDriftOp.*apply"):
        operator_identities(ensemble)


def test_a_same_named_ensemble_subclass_cannot_build_a_strict_signature():
    driver = _driver("nvt")
    original = driver.ensemble
    subclass = type("PIMDNVT", (type(original),), {})
    driver.ensemble = subclass(original.force_evaluator, tau=0.1, seed=7)
    with pytest.raises(ValueError, match="no strict signature"):
        build_signature(driver, provenance=True)


@pytest.fixture
def signed_checkpoint():
    with use_backend("numpy"):
        source, _, _ = _resume_driver(_atoms(), initialize=True)
        source.run(1)
        yield capture_simulation(source, provenance=True)


def _legacy_checkpoint(payload, version):
    signature = payload["signature"]
    signature.pop("identity_schema", None)
    signature.pop("noise_algorithm", None)
    # Recorded by the 50ac68d writer for the direct HarmonicProvider(k=2.0) route.
    signature["provider"] = [
        "ensemble/HarmonicProvider:all->HarmonicProvider[p:847c50b3bec77d8e]",
        "ensemble:all->BeadForceEvaluator",
    ]
    payload["version"] = version
    if version == 2:
        stream, = payload.pop("operator_state")["streams"]
        payload["thermostat"] = stream["state"]
    return payload


@pytest.mark.parametrize("changed_field", ["digest", "coefficient"])
def test_strict_restore_checks_the_saved_v2_provenance(signed_checkpoint, changed_field):
    payload = _legacy_checkpoint(signed_checkpoint, version=2)
    labels = payload["signature"]["operators"]
    implementation, encoded = labels[2].split("#")
    digest, coefficient = encoded.split("@")
    if changed_field == "digest":
        digest = "c:0000000000000000"
    else:
        coefficient = "0.25"
    labels[2] = f"{implementation}#{digest}@{coefficient}"

    target, ensemble, extension = _resume_driver(_atoms(), initialize=False)
    with pytest.raises(ValueError, match="operators"):
        restore_simulation(payload, target, provenance=True)
    assert target.step_count == 0
    assert ensemble.thermostat.draws == 0
    assert extension.bead_r is None


@pytest.mark.parametrize("version", [2, 3], ids=["v2", "early-v3"])
@pytest.mark.parametrize("change", ["declared-k", "kick-route"])
def test_default_strict_restore_checks_recorded_legacy_provider(signed_checkpoint, version, change):
    payload = _legacy_checkpoint(signed_checkpoint, version)
    resumed, _, _ = _resume_driver(_atoms(), initialize=False)
    assert restore_simulation(payload, resumed) == payload["clock"]
    resumed.step()
    reference, _, _ = _resume_driver(_atoms(), initialize=True)
    reference.run(payload["clock"]["step"] + 1)
    np.testing.assert_equal(_simulation_snapshot(resumed), _simulation_snapshot(reference))

    different_force = BeadForceEvaluator(
        HarmonicProvider(k=3.0), (FORCES, POTENTIAL_ENERGY, VIRIAL)
    )
    if change == "declared-k":
        target, _, _ = _resume_driver(_atoms(), initialize=False, force_evaluator=different_force)
    else:
        target, ensemble, _ = _resume_driver(_atoms(), initialize=False)
        # Keep the ensemble look-up and operator types intact while changing one live kick route.
        slot = next(i for i, (op, _) in enumerate(ensemble.op_list) if type(op) is BeadKickOp)
        _, coefficient = ensemble.op_list[slot]
        ensemble.op_list[slot] = (BeadKickOp(different_force), coefficient)

    before = _simulation_snapshot(target)
    with pytest.raises(ValueError, match="checkpoint provider"):
        restore_simulation(payload, target)
    np.testing.assert_equal(_simulation_snapshot(target), before)


def test_v3_layout_still_checks_coefficients_at_full_precision(signed_checkpoint):
    target, ensemble, _ = _resume_driver(_atoms(), initialize=False)
    operator, coefficient = ensemble.op_list[0]
    ensemble.op_list[0] = (operator, math.nextafter(coefficient, 1.0))
    with pytest.raises(ValueError, match="operator layout"):
        restore_simulation(signed_checkpoint, target, provenance=True)
    assert target.step_count == 0
