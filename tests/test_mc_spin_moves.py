import math

import cupy as cp
import numpy as np
import pytest

from pydyn.context import SimulationContext
from pydyn.mc.moves import CartesianSpinMove, SpinRotationMove
from pydyn.state import CanonicalSpinExtension, SpinExtension, State


def canonical_spin_state():
    state = State(
        r=cp.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ]
        ),
        p=cp.arange(12, dtype=float).reshape(4, 3),
        m=cp.ones(4),
        box=cp.eye(3) * 10.0,
        atomic_number=cp.asarray([26, 26, 26, 26]),
        pbc=cp.asarray([False, False, False]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            spins=cp.asarray(
                [
                    [1.0, 0.2, 0.1],
                    [0.1, 1.4, -0.2],
                    [-0.3, 0.4, 0.8],
                    [0.0, 0.0, 0.0],
                ]
            ),
            momenta=cp.asarray(
                [
                    [0.00, 0.01, 0.02],
                    [0.03, 0.04, 0.05],
                    [0.06, 0.07, 0.08],
                    [0.00, 0.00, 0.00],
                ]
            ),
            inertias=cp.ones(4),
            active_mask=cp.asarray([True, True, True, False]),
        )
    )
    return state


def context_300k():
    return SimulationContext(target_temp=300.0).resolve(step=0, time=0.0)


def test_cartesian_spin_move_changes_one_active_spin_only():
    state = canonical_spin_state()
    move = CartesianSpinMove(width=0.2)
    before_spins = state.spin.spins.copy()
    before_momenta = state.spin.momenta.copy()
    move.validate(state, context_300k())

    proposal = move.propose(state, context_300k(), np.random.default_rng(7))
    proposal.apply()

    changed = cp.any(state.spin.spins != before_spins, axis=1)
    assert int(cp.count_nonzero(changed)) == 1
    assert not bool(changed[-1])
    cp.testing.assert_array_equal(state.spin.momenta, before_momenta)
    assert proposal.log_proposal_ratio == 0.0
    assert proposal.metadata["domain"] == "canonical_spin"


@pytest.mark.parametrize("width", [True, "0.2", 0.0, -1.0, np.nan, np.inf])
def test_cartesian_spin_move_rejects_invalid_width(width):
    with pytest.raises((TypeError, ValueError), match="width"):
        CartesianSpinMove(width=width)


def test_cartesian_spin_move_rejects_legacy_spin_extension():
    state = canonical_spin_state()
    state.register_extension(SpinExtension(cp.ones((state.local.n_owned, 3))))

    with pytest.raises(TypeError, match="CanonicalSpinExtension"):
        CartesianSpinMove(0.2).validate(state, context_300k())


def test_cartesian_spin_move_rejects_state_without_active_sites():
    state = canonical_spin_state()
    state.spin.active_mask[:] = False

    with pytest.raises(ValueError, match="active"):
        CartesianSpinMove(0.2).validate(state, context_300k())


def test_cartesian_spin_move_reports_active_sites_as_default_attempts():
    state = canonical_spin_state()

    assert CartesianSpinMove(0.2).default_attempts(state) == 3


def test_cartesian_spin_move_state_dict_records_configuration():
    assert CartesianSpinMove(0.2, name="custom").state_dict() == {
        "type": "CartesianSpinMove",
        "name": "custom",
        "width": 0.2,
    }


def test_spin_rotation_move_preserves_site_magnitude():
    state = canonical_spin_state()
    move = SpinRotationMove(theta_max=0.4)
    move.validate(state, context_300k())
    before = state.spin.spins.copy()

    proposal = move.propose(state, context_300k(), np.random.default_rng(11))
    site = proposal.metadata["site"]
    proposal.apply()

    assert float(cp.linalg.norm(state.spin.spins[site])) == pytest.approx(
        float(cp.linalg.norm(before[site])), abs=1e-12
    )
    assert proposal.log_proposal_ratio == 0.0


@pytest.mark.parametrize(
    "theta_max",
    [True, "0.4", 0.0, -1.0, math.pi + 1e-12, np.nan, np.inf],
)
def test_spin_rotation_move_rejects_invalid_angle(theta_max):
    with pytest.raises((TypeError, ValueError), match="theta_max"):
        SpinRotationMove(theta_max=theta_max)


def test_spin_rotation_move_rejects_active_zero_length_spin():
    state = canonical_spin_state()
    state.spin.spins[1] = 0.0

    with pytest.raises(ValueError, match="zero-length"):
        SpinRotationMove(0.4).validate(state, context_300k())


@pytest.mark.parametrize(
    "move", [CartesianSpinMove(0.2), SpinRotationMove(0.4)]
)
def test_spin_move_revert_restores_all_state_exactly(move):
    state = canonical_spin_state()
    before = {
        "r": state.local.r.copy(),
        "p": state.local.p.copy(),
        "box": state.box.copy(),
        "atomic_number": state.local.atomic_number.copy(),
        "spins": state.spin.spins.copy(),
        "momenta": state.spin.momenta.copy(),
        "inactive": state.spin.spins[~state.spin.active_mask].copy(),
    }
    move.validate(state, context_300k())

    proposal = move.propose(state, context_300k(), np.random.default_rng(23))
    proposal.apply()
    proposal.revert()

    cp.testing.assert_array_equal(state.local.r, before["r"])
    cp.testing.assert_array_equal(state.local.p, before["p"])
    cp.testing.assert_array_equal(state.box, before["box"])
    cp.testing.assert_array_equal(state.local.atomic_number, before["atomic_number"])
    cp.testing.assert_array_equal(state.spin.spins, before["spins"])
    cp.testing.assert_array_equal(state.spin.momenta, before["momenta"])
    cp.testing.assert_array_equal(
        state.spin.spins[~state.spin.active_mask], before["inactive"]
    )


def test_spin_rotation_move_state_dict_records_configuration():
    assert SpinRotationMove(0.4, name="custom").state_dict() == {
        "type": "SpinRotationMove",
        "name": "custom",
        "theta_max": 0.4,
    }


@pytest.mark.parametrize(
    "move", [CartesianSpinMove(0.2), SpinRotationMove(0.4)]
)
def test_validated_spin_move_skips_full_array_validation_per_proposal(
    move, monkeypatch
):
    state = canonical_spin_state()
    move.validate(state, context_300k())

    def reject_hot_path_validation(*args, **kwargs):
        raise AssertionError("proposal repeated full spin validation")

    monkeypatch.setattr(
        state.spin, "validate_atom_count", reject_hot_path_validation
    )

    proposal = move.propose(
        state, context_300k(), np.random.default_rng(20260904)
    )

    assert proposal.status == "pending"


@pytest.mark.parametrize("move", [CartesianSpinMove(0.2), SpinRotationMove(0.4)])
def test_spin_move_uses_replacement_extension_and_its_active_sites(move):
    """Reconfigure the magnetic sites before starting the first trial.
    首次试探前重新配置磁性位点，提案只应作用于新扩展。
    """
    state = canonical_spin_state()
    original = state.spin
    before = original.spins.copy()
    move.validate(state, context_300k())

    active = cp.asarray([False, True, False, False])
    replacement = cp.where(active[:, None], before, 0.0)
    state.register_extension(CanonicalSpinExtension(
        spins=replacement, inertias=1.0, active_mask=active,
    ))
    assert move.default_attempts(state) == 1
    proposal = move.propose(state, context_300k(), np.random.default_rng(23))
    proposal.apply()
    assert proposal.metadata["site"] == 1
    assert not cp.array_equal(state.spin.spins[1], replacement[1])
    cp.testing.assert_array_equal(original.spins, before)
    proposal.revert()
    cp.testing.assert_array_equal(state.spin.spins, replacement)
