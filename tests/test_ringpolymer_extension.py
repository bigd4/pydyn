"""Tests for the ring-polymer State extension.
环聚合物 State 扩展的测试。

The extension stores bead arrays and keeps ``State.r``/``State.p`` in step with
their centroid.  These tests use NumPy-backed bead arrays so they run on a
login node without CUDA; the extension dispatches on the array module, so the
same code runs on CuPy in production.

扩展保存 bead 数组并保持 ``State.r``/``State.p`` 与它们的质心同步。这些测试使用 NumPy
后端的 bead 数组，因此无需 CUDA 即可在登录节点运行；扩展按数组模块分派，生产中同一份
代码走 CuPy。

What is and is not covered here:
- covered: construction validation, centroid arithmetic, the sync/broadcast
  contract, copy independence, ``configure_same_as`` and checkpoint payload
  handling, all with NumPy storage.
- not covered: the CuPy-specific branches of the shared extension loader (shape,
  dtype and finiteness checks for device arrays) and registration into a real
  ``State`` instance, both of which require a GPU.  The loader is shared with
  the existing thermostat and barostat extensions and is exercised by the GPU
  suite.

覆盖范围：构造校验、质心算术、同步/广播契约、副本独立性、``configure_same_as`` 与
checkpoint 载荷处理，全部使用 NumPy 存储。未覆盖：共享扩展加载器的 CuPy 专属分支
（设备数组的形状/类型/有限性检查）以及注册进真实 ``State`` 实例——这两项需要 GPU。
"""

from types import SimpleNamespace

import numpy as np
import pytest

from pydyn.state import RingPolymerExtension, State

P_DEFAULT, N_ATOMS = 4, 3


def _beads(seed: int = 5, P: int = P_DEFAULT, N: int = N_ATOMS):
    """Random bead coordinates and momenta as NumPy arrays."""
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal((P, N, 3)),
        rng.standard_normal((P, N, 3)),
    )


def _extension(seed: int = 5, P: int = P_DEFAULT, **kwargs):
    """Build a populated extension plus the arrays it was built from."""
    bead_r, bead_p = _beads(seed=seed, P=P)
    ext = RingPolymerExtension(
        bead_r=bead_r, bead_p=bead_p, T_ref=300.0, **kwargs
    )
    return ext, bead_r, bead_p


def _fake_state(N: int = N_ATOMS):
    """Minimal stand-in for a State: the extension only needs r and p.

    A real ``State`` allocates on the GPU, so a plain namespace keeps these
    tests runnable on a login node.  The extension touches no other attribute.
    """
    return SimpleNamespace(
        r=np.zeros((N, 3)), p=np.zeros((N, 3)), m=np.ones(N), N=N
    )


class TestConstruction:
    """Layout metadata must be validated, not inferred by broadcasting."""

    def test_infers_p_from_arrays(self):
        ext, bead_r, _ = _extension()
        assert ext.P == P_DEFAULT
        assert ext.bead_r.shape == bead_r.shape

    def test_rejects_rank(self):
        with pytest.raises(ValueError, match="rank 3"):
            RingPolymerExtension(bead_r=np.zeros((P_DEFAULT, N_ATOMS)))

    def test_rejects_p_mismatch(self):
        bead_r, bead_p = _beads()
        with pytest.raises(ValueError, match="expected P"):
            RingPolymerExtension(bead_r=bead_r, bead_p=bead_p, P=P_DEFAULT + 1)

    def test_rejects_r_p_shape_mismatch(self):
        bead_r, bead_p = _beads()
        with pytest.raises(ValueError, match="differs from"):
            RingPolymerExtension(bead_r=bead_r, bead_p=bead_p[:, :2])

    @pytest.mark.parametrize("bad", [0, -1])
    def test_rejects_non_positive_p(self, bad):
        with pytest.raises(ValueError, match="P must be"):
            RingPolymerExtension(P=bad, nm_factor=np.ones(1))

    @pytest.mark.parametrize("bad", [1.5, "4", True])
    def test_rejects_non_integer_p(self, bad):
        with pytest.raises(TypeError, match="integer"):
            RingPolymerExtension(P=bad, nm_factor=np.ones(1))

    @pytest.mark.parametrize("bad", [0.0, -300.0, float("inf"), float("nan")])
    def test_rejects_bad_t_ref(self, bad):
        with pytest.raises(ValueError, match="T_ref"):
            RingPolymerExtension(P=P_DEFAULT, T_ref=bad, nm_factor=np.ones(P_DEFAULT))

    def test_default_nm_factor_is_ones(self):
        ext = RingPolymerExtension(P=P_DEFAULT, nm_factor=np.ones(P_DEFAULT))
        assert np.array_equal(ext.nm_factor, np.ones(P_DEFAULT))

    def test_rejects_nm_factor_length(self):
        with pytest.raises(ValueError, match="expected P"):
            RingPolymerExtension(P=P_DEFAULT, nm_factor=np.ones(P_DEFAULT + 1))

    def test_rejects_unimplemented_coupling(self):
        """TRPMD/CMD are later milestones; silently accepting them would be wrong."""
        with pytest.raises(ValueError, match="not implemented"):
            RingPolymerExtension(P=P_DEFAULT, nm_factor=np.ones(P_DEFAULT),
                                 coupling="trpmd")

    def test_descriptor_does_not_shadow_state(self):
        """A registered name must not collide with a State attribute."""
        assert RingPolymerExtension.descriptor == "ring_polymer"
        assert not hasattr(State, "ring_polymer")


class TestCentroid:
    """``State.r``/``State.p`` are the arithmetic bead means."""

    def test_centroid_is_mean(self):
        ext, bead_r, bead_p = _extension()
        assert np.allclose(ext.centroid_r(), bead_r.mean(axis=0))
        assert np.allclose(ext.centroid_p(), bead_p.mean(axis=0))

    def test_sync_updates_state(self):
        ext, bead_r, bead_p = _extension()
        state = _fake_state()
        ext.sync_from_beads(state)
        assert np.allclose(state.r, bead_r.mean(axis=0))
        assert np.allclose(state.p, bead_p.mean(axis=0))

    def test_mismatch_reports_zero_after_sync(self):
        ext, _, _ = _extension()
        state = _fake_state()
        ext.sync_from_beads(state)
        assert ext.centroid_mismatch(state) == (0.0, 0.0)

    def test_mismatch_reports_gap(self):
        ext, _, _ = _extension()
        state = _fake_state()
        ext.sync_from_beads(state)
        state.r = state.r + 1.0
        assert ext.centroid_mismatch(state)[0] == pytest.approx(1.0)


class TestBroadcast:
    """Moving the centroid must translate every bead and keep internal modes."""

    def test_broadcast_position_only(self):
        ext, bead_r, bead_p = _extension()
        state = _fake_state()
        ext.sync_from_beads(state)
        before_modes = bead_r - bead_r.mean(axis=0)

        target = np.arange(N_ATOMS * 3, dtype=float).reshape(N_ATOMS, 3)
        ext.broadcast_centroid(state, r=target)

        assert np.allclose(state.r, target)
        assert np.allclose(ext.centroid_r(), target)
        # Internal shape unchanged: a common shift cannot alter it.
        assert np.allclose(ext.bead_r - ext.bead_r.mean(axis=0), before_modes)
        # Momentum untouched by a position broadcast.
        assert np.allclose(ext.bead_p, bead_p)

    def test_broadcast_momentum_only(self):
        ext, bead_r, bead_p = _extension()
        state = _fake_state()
        ext.sync_from_beads(state)
        before_modes = bead_p - bead_p.mean(axis=0)

        target = np.full((N_ATOMS, 3), 2.5)
        ext.broadcast_centroid(state, p=target)

        assert np.allclose(state.p, target)
        assert np.allclose(ext.centroid_p(), target)
        assert np.allclose(ext.bead_p - ext.bead_p.mean(axis=0), before_modes)
        assert np.allclose(ext.bead_r, bead_r)

    def test_broadcast_both(self):
        ext, _, _ = _extension()
        state = _fake_state()
        ext.sync_from_beads(state)
        r = np.ones((N_ATOMS, 3))
        p = np.full((N_ATOMS, 3), -3.0)
        ext.broadcast_centroid(state, r=r, p=p)
        assert np.allclose(state.r, r) and np.allclose(state.p, p)
        assert ext.centroid_mismatch(state) == (0.0, 0.0)

    def test_broadcast_none_is_a_noop(self):
        ext, bead_r, bead_p = _extension()
        state = _fake_state()
        ext.sync_from_beads(state)
        ext.broadcast_centroid(state)
        assert np.allclose(ext.bead_r, bead_r)
        assert np.allclose(ext.bead_p, bead_p)


class TestCopyAndReuse:
    """Copies own their arrays; reuse compares identity metadata."""

    def test_copy_owns_arrays(self):
        ext, _, _ = _extension()
        clone = ext.copy()
        assert not np.shares_memory(clone.bead_r, ext.bead_r)
        assert not np.shares_memory(clone.bead_p, ext.bead_p)
        assert not np.shares_memory(clone.nm_factor, ext.nm_factor)
        assert np.array_equal(clone.bead_r, ext.bead_r)

    def test_copy_mutates_independently(self):
        ext, _, _ = _extension()
        clone = ext.copy()
        clone.bead_r = clone.bead_r + 1.0
        assert not np.allclose(clone.bead_r, ext.bead_r)

    def test_configure_same_as_accepts_identical(self):
        ext, _, _ = _extension()
        assert ext.configure_same_as(ext.copy())

    @pytest.mark.parametrize("field,value", [("P", 8), ("T_ref", 400.0),
                                             ("coupling", "rpmd")])
    def test_configure_same_as_detects_metadata_change(self, field, value):
        ext, _, _ = _extension()
        other = ext.copy()
        setattr(other, field, value)
        if field == "coupling":
            # Identical value: still the same system.
            assert ext.configure_same_as(other)
        else:
            assert not ext.configure_same_as(other)

    def test_configure_same_as_detects_nm_factor_change(self):
        ext, _, _ = _extension()
        other = ext.copy()
        other.nm_factor = other.nm_factor * 2.0
        assert not ext.configure_same_as(other)

    def test_configure_same_as_rejects_other_types(self):
        ext, _, _ = _extension()
        assert not ext.configure_same_as(object())


class TestCheckpoint:
    """``state_dict``/``load_state_dict`` must round trip and refuse mismatches."""

    def test_state_dict_owns_every_field(self):
        ext, _, _ = _extension()
        payload = ext.state_dict(None, None)
        assert set(payload) == {
            "bead_r", "bead_p", "P", "T_ref", "nm_factor", "coupling"
        }

    def test_round_trip_preserves_data(self):
        ext, bead_r, bead_p = _extension()
        payload = ext.state_dict(None, None)

        target, _, _ = _extension(seed=99)
        target.load_state_dict(payload, None, None)

        assert np.allclose(target.bead_r, bead_r)
        assert np.allclose(target.bead_p, bead_p)
        assert target.P == ext.P and target.T_ref == ext.T_ref

    def test_round_trip_does_not_alias(self):
        ext, _, _ = _extension()
        payload = ext.state_dict(None, None)
        payload["bead_r"] = np.asarray(payload["bead_r"]) + 1.0
        assert not np.allclose(ext.bead_r, payload["bead_r"])

    def test_rejects_missing_field(self):
        ext, _, _ = _extension()
        payload = ext.state_dict(None, None)
        payload.pop("bead_p")
        with pytest.raises(ValueError, match="fields differ"):
            ext.load_state_dict(payload, None, None)

    def test_rejects_configuration_change(self):
        ext, _, _ = _extension()
        payload = ext.state_dict(None, None)
        payload["P"] = ext.P + 1
        with pytest.raises(ValueError, match="configuration differs"):
            ext.load_state_dict(payload, None, None)

    def test_rejects_nm_factor_change(self):
        """A different virtual-mass scaling is a different system."""
        ext, _, _ = _extension()
        payload = ext.state_dict(None, None)
        payload["nm_factor"] = np.asarray(payload["nm_factor"]) * 2.0
        with pytest.raises(ValueError, match="nm_factor"):
            ext.load_state_dict(payload, None, None)


class TestVirtualMassContract:
    """R3: rpmd must reject any virtual-mass factor other than one."""

    @pytest.mark.parametrize("bad", [[1.0, 4.0], [1.0, 0.0], [1.0, -1.0],
                                     [1.0, float("nan")], [1.0, float("inf")]])
    def test_rejects_non_unit_nm_factor(self, bad):
        with pytest.raises(ValueError, match="nm_factor"):
            RingPolymerExtension(P=2, nm_factor=np.array(bad))

    def test_accepts_unit_nm_factor(self):
        extension = RingPolymerExtension(P=4, nm_factor=np.ones(4))
        assert np.array_equal(extension.nm_factor, np.ones(4))

    def test_revalidation_catches_mutation(self):
        """Public fields can be mutated; the boundary must re-check them."""
        extension = RingPolymerExtension(P=4, nm_factor=np.ones(4))
        extension.nm_factor = np.array([1.0, 1.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="all ones"):
            extension.validate_physical_parameters()


class TestLayoutContract:
    """R4: the last axis and the atom count must match the state."""

    @pytest.mark.parametrize("last", [2, 4])
    def test_rejects_wrong_component_count(self, last):
        with pytest.raises(ValueError, match="expected 3"):
            RingPolymerExtension(bead_r=np.zeros((P_DEFAULT, N_ATOMS, last)))

    def test_sync_rejects_atom_count_mismatch(self):
        """A (P, N, 3) array must not rewrite a State with a different N."""
        ext, _, _ = _extension()
        state = _fake_state(N=N_ATOMS + 1)
        before_r = state.r.copy()
        with pytest.raises(ValueError, match="bead atom count"):
            ext.sync_from_beads(state)
        assert np.array_equal(state.r, before_r)

    def test_broadcast_rejects_atom_count_mismatch(self):
        ext, _, _ = _extension()
        state = _fake_state(N=N_ATOMS + 1)
        with pytest.raises(ValueError, match="bead atom count"):
            ext.broadcast_centroid(state, r=np.zeros((N_ATOMS + 1, 3)))

    def test_sync_rejects_mass_mismatch(self):
        ext, _, _ = _extension()
        state = _fake_state()
        state.m = np.ones(N_ATOMS - 1)
        with pytest.raises(ValueError, match="state.m has"):
            ext.sync_from_beads(state)
