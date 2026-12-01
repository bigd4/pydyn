"""The relocated operators carry checked identities in v2 provenance."""

import math
from types import FunctionType

import pytest

from pydyn.dynamics.pimd import (
    CentroidDriftOp,
    build_signature,
    capture_simulation,
    restore_simulation,
)
from pydyn.dynamics.pimd.signature import operator_identities, operator_identity
from pydyn.state import use_backend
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


@pytest.mark.parametrize("changed_field", ["digest", "coefficient"])
def test_strict_restore_checks_the_saved_v2_provenance(signed_checkpoint, changed_field):
    payload = signed_checkpoint
    payload["version"] = 2
    stream, = payload.pop("operator_state")["streams"]
    payload["thermostat"] = stream["state"]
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


def test_v3_layout_still_checks_coefficients_at_full_precision(signed_checkpoint):
    target, ensemble, _ = _resume_driver(_atoms(), initialize=False)
    operator, coefficient = ensemble.op_list[0]
    ensemble.op_list[0] = (operator, math.nextafter(coefficient, 1.0))
    with pytest.raises(ValueError, match="operator layout"):
        restore_simulation(signed_checkpoint, target, provenance=True)
    assert target.step_count == 0
