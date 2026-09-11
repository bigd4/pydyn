import numpy as np
import cupy as cp
import pytest

from pydyn.mc.proposal import ArrayPatch, PatchProposal
from pydyn.mc.random import AttemptRandomStream


def test_patch_proposal_apply_and_revert_restores_exact_array():
    array = cp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    original = array.copy()
    proposal = PatchProposal(
        state=object(),
        patches=[
            ArrayPatch(array, 1, array[1].copy(), cp.asarray([7.0, 8.0, 9.0]))
        ],
        metadata={"move": "test", "site": 1},
    )

    proposal.apply()
    cp.testing.assert_array_equal(array[1], [7.0, 8.0, 9.0])
    proposal.revert()

    cp.testing.assert_array_equal(array, original)
    assert proposal.status == "reverted"


def test_patch_proposal_enforces_lifecycle():
    array = cp.zeros((1, 3))
    proposal = PatchProposal(
        state=object(),
        patches=[ArrayPatch(array, 0, array[0].copy(), cp.ones(3))],
    )

    with pytest.raises(RuntimeError, match="apply"):
        proposal.commit()
    proposal.apply()
    proposal.commit()
    with pytest.raises(RuntimeError, match="committed"):
        proposal.revert()


def test_pending_proposal_can_be_rejected_without_writing():
    array = cp.zeros((1, 3))
    proposal = PatchProposal(
        state=object(),
        patches=[ArrayPatch(array, 0, array[0].copy(), cp.ones(3))],
    )

    proposal.revert()

    cp.testing.assert_array_equal(array, cp.zeros((1, 3)))
    assert proposal.status == "reverted"


def test_patch_proposal_apply_failure_restores_earlier_patches():
    array = cp.asarray([1.0, 2.0])
    original = array.copy()
    proposal = PatchProposal(
        state=object(),
        patches=[
            ArrayPatch(array, 0, array[0].copy(), cp.asarray(3.0)),
            ArrayPatch(array, 99, cp.asarray(0.0), cp.asarray(4.0)),
        ],
    )

    with pytest.raises(IndexError):
        proposal.apply()

    cp.testing.assert_array_equal(array, original)
    assert proposal.status == "reverted"


def test_patch_proposal_rejects_empty_patches():
    with pytest.raises(ValueError, match="patches"):
        PatchProposal(state=object(), patches=[])


@pytest.mark.parametrize("ratio", [True, "0", np.nan, np.inf, -np.inf])
def test_patch_proposal_rejects_invalid_log_proposal_ratio(ratio):
    array = cp.zeros((1, 3))
    with pytest.raises((TypeError, ValueError), match="log_proposal_ratio"):
        PatchProposal(
            state=object(),
            patches=[ArrayPatch(array, 0, array[0].copy(), cp.ones(3))],
            log_proposal_ratio=ratio,
        )


def test_patch_proposal_copies_metadata():
    array = cp.zeros((1, 3))
    metadata = {"move": "test"}
    proposal = PatchProposal(
        state=object(),
        patches=[ArrayPatch(array, 0, array[0].copy(), cp.ones(3))],
        metadata=metadata,
    )

    metadata["move"] = "changed"

    assert proposal.metadata == {"move": "test"}


def test_attempt_random_stream_restarts_by_seed_and_attempt():
    stream = AttemptRandomStream(seed=20260904)
    first = stream.generator(17).normal(size=8)
    restored = AttemptRandomStream(seed=1)
    restored.load_state_dict(stream.state_dict())
    second = restored.generator(17).normal(size=8)

    assert (first == second).all()


def test_attempt_random_stream_separates_attempts():
    stream = AttemptRandomStream(seed=20260904)

    assert not (
        stream.generator(3).normal(size=8)
        == stream.generator(4).normal(size=8)
    ).all()


@pytest.mark.parametrize("seed", [True, 1.0, "1"])
def test_attempt_random_stream_rejects_non_integer_seed(seed):
    with pytest.raises(TypeError, match="seed"):
        AttemptRandomStream(seed)


@pytest.mark.parametrize("attempt_index", [True, 1.0, "1"])
def test_attempt_random_stream_rejects_non_integer_attempt(attempt_index):
    with pytest.raises(TypeError, match="attempt_index"):
        AttemptRandomStream(1).generator(attempt_index)


def test_attempt_random_stream_rejects_negative_attempt():
    with pytest.raises(ValueError, match="nonnegative"):
        AttemptRandomStream(1).generator(-1)


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"version": 2, "seed": 1},
        {"version": 1, "seed": True},
        {"version": 1, "seed": 1, "extra": 2},
    ],
)
def test_attempt_random_stream_load_rejects_incompatible_state(state):
    with pytest.raises((TypeError, ValueError), match="state|version|seed"):
        AttemptRandomStream(1).load_state_dict(state)
