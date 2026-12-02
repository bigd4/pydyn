"""A PLUMED-compatible coordination CV and its harmonic restraint (demo grade).

This is **not** a project-standard collective variable.  It exists so the centroid-bias
path has something concrete to run against, and it is deliberately kept as an example
rather than promoted into the vendored upstream tree.  The authoritative CV used in
production lives with the sampling project that owns it.

**这不是**项目标准 CV。它存在只是为了让质心偏置这条路径有一个具体的东西可跑；刻意保持在
示例级别，而不是提升进 vendor 的 base/ 树。生产用的权威 CV 由使用它的采样项目维护。

Why the obvious implementation would be wrong
---------------------------------------------
PLUMED's ``cn.between-1`` is **not** a Gaussian centred at 1.0.  It is a ``HistogramBead``:

    width = SMEAR * (UPPER - LOWER)
    f(x)  = 0.5 * [ erf((x-LOWER)/(sqrt(2)*width))
                  - erf((x-UPPER)/(sqrt(2)*width)) ]

and it is a **count** (0..N), not an average -- ``MEAN`` applies only to ``cn.mean``.  A
centred Gaussian is larger by 5-30x in the half-dissociated region and biases the whole
CV high by about 12 %, with no error.  The formula above is reproduced here so that a
later reader cannot "simplify" it back into the wrong shape.

PLUMED 的 ``cn.between-1`` **不是**中心在 1.0 的高斯，而是 ``HistogramBead``；而且是**计数**
（0..N）而非平均。中心高斯在半解离区偏大 5–30 倍，整条 CV 系统性偏大 ~12%，且不报错。

Pair list and precision
-----------------------
- ``side_array`` lists each directed minimum-image pair exactly once. Every
  pair has its reverse, and pairs join distinct atoms.
- ``internal_dtype`` changes the arithmetic inside the CV.  Left at ``None`` the caller's
  dtype is used; forcing ``float32`` gives a different answer for the same input, again
  without an error.
"""

from __future__ import annotations

import math
from hashlib import sha256
from typing import Any, List, Optional, Tuple

import numpy as np
import torch

from ..dynamics.pimd.ringpolymer import _array_module
from ._centroid_geometry import _active_pbc, _call_with_pbc, _normalize_pbc
from .base.neighbor import PCVectorLB

__all__ = ["GaussianBead", "CartesianPCVectorLB", "MolecularCount", "CoordinationRestraint"]

_MODULE_FIELDS = frozenset(vars(torch.nn.Module()))
_CALL_HOOKS = ("forward_pre_hooks", "forward_hooks", "backward_pre_hooks", "backward_hooks")


def _to_host(array: Any) -> "np.ndarray":
    """Move an array to the host as float64 without assuming a backend.

    ``np.asarray`` on a CuPy array raises rather than copying -- implicit device-to-host
    transfer is refused by design -- so the transfer is made explicit here.

    把数组取回主机并转成 float64，不假设后端。对 CuPy 数组调用 ``np.asarray`` 会直接抛错
    （隐式设备到主机拷贝被刻意禁止），因此这里显式做这个转换。
    """
    if hasattr(array, "get") and not isinstance(array, np.ndarray):
        array = array.get()
    return np.asarray(array).astype(np.float64, copy=True)


def _to_host_int(array: Any) -> "np.ndarray":
    """Copy pair indices without truncating fractions or overflowing int64."""
    if hasattr(array, "get") and not isinstance(array, np.ndarray):
        array = array.get()
    indices = np.asarray(array)
    if indices.size:
        if indices.dtype.kind not in "iu":
            raise ValueError("side_array indices must be integers")
        if indices.dtype.kind == "u" and int(indices.max()) > np.iinfo(np.int64).max:
            raise ValueError("side_array indices must fit in int64")
    return indices.astype(np.int64, copy=True)


class GaussianBead(torch.nn.Module):
    """Per-value weight of PLUMED's ``BETWEEN={GAUSSIAN LOWER UPPER SMEAR}``.

    Equivalent to the gaussian branch of ``HistogramBead::calculate``; the width is
    ``SMEAR * (UPPER - LOWER)``, which is the part that is easy to get wrong.

    PLUMED ``BETWEEN={GAUSSIAN ...}`` 的逐值权重，宽度为 ``SMEAR*(UPPER-LOWER)``。
    """

    def __init__(self, lower: float, upper: float, smear: float) -> None:
        super().__init__()
        if not lower < upper:
            raise ValueError("lower must be below upper")
        if smear <= 0.0:
            raise ValueError("smear must be positive")
        self.lower = float(lower)
        self.upper = float(upper)
        self.smear = float(smear)
        self.width = self.smear * (self.upper - self.lower)
        self._sqrt2_width = math.sqrt(2.0) * self.width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (
            torch.erf((x - self.lower) / self._sqrt2_width)
            - torch.erf((x - self.upper) / self._sqrt2_width)
        )

    def extra_repr(self) -> str:  # pragma: no cover - repr only
        return (
            f"lower={self.lower}, upper={self.upper}, smear={self.smear}, "
            f"width={self.width:.6g}"
        )



def _switch_parameters(coord: Any) -> dict:
    """Capture a switch module's numbers, so a changed window is detectable."""
    switch = getattr(coord, "switch", None)
    if switch is None:
        return {}
    captured = {}
    for name in ("d0", "dmax", "r0", "d_0"):
        value = getattr(switch, name, None)
        if isinstance(value, (int, float)):
            captured[name] = float(value)
    return captured


def _check_directed(side_array: torch.Tensor, n_atoms: int) -> None:
    """Validate a directed minimum-image graph, allowing isolated atoms."""
    if not isinstance(side_array, torch.Tensor) or side_array.layout != torch.strided:
        raise ValueError("side_array must be a dense (M, 2) tensor of pair indices")
    if side_array.ndim != 2 or side_array.shape[1] != 2:
        raise ValueError(
            f"side_array must have shape (M, 2), got {tuple(side_array.shape)}"
        )
    if side_array.numel() == 0:
        return
    if (side_array.is_floating_point() or side_array.is_complex()
            or side_array.dtype == torch.bool or side_array.is_quantized):
        raise ValueError("side_array indices must be integers")
    directed = set()
    for i, j in side_array.tolist():
        pair = (i, j)
        if not (0 <= i < n_atoms and 0 <= j < n_atoms):
            raise ValueError(f"side_array pair {pair} has an atom index outside [0, {n_atoms})")
        if i == j:
            raise ValueError(f"side_array has self pair {pair}. Each pair must join distinct atoms")
        if pair in directed:
            raise ValueError(f"side_array has duplicate directed pair {pair}. Supply unique minimum-image pairs")
        directed.add(pair)
    for i, j in directed:
        if (j, i) not in directed:
            raise ValueError(f"side_array is not directed: pair {(i, j)} has no reverse entry")


def _reduce_lattice_basis(basis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Use LLL row operations to make closest-image enumeration small."""
    reduced = basis.clone()
    size = basis.shape[0]
    change = torch.eye(size, dtype=basis.dtype, device=basis.device)
    k = 1
    while k < size:
        _, r = torch.linalg.qr(reduced.T)
        if bool((r.diagonal() == 0).any()):
            raise ValueError("periodic cell vectors must be linearly independent")
        for j in range(k - 1, -1, -1):
            multiple = torch.round(r[j, k] / r[j, j])
            reduced[k] = reduced[k] - multiple * reduced[j]
            change[k] = change[k] - multiple * change[j]
            r[:j + 1, k] = r[:j + 1, k] - multiple * r[:j + 1, j]
        # The Lovász condition keeps consecutive Gram-Schmidt lengths comparable
        # in the direction that controls the search bound.
        ratio = r[k, k] / r[k - 1, k - 1]
        coupling = r[k - 1, k] / r[k - 1, k - 1]
        if bool(ratio.square() + coupling.square() < 0.75):
            previous = reduced[k - 1].clone()
            reduced[k - 1] = reduced[k]
            reduced[k] = previous
            previous = change[k - 1].clone()
            change[k - 1] = change[k]
            change[k] = previous
            k = max(1, k - 1)
        else:
            k += 1
    return reduced, change


def _nearest_plane(
    projected: torch.Tensor, r: torch.Tensor, second: int = 0, third: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Round backwards through a triangular basis, with optional offsets."""
    remaining = projected.clone()
    winding = torch.empty_like(projected)
    offsets = (0, second, third)
    for j in range(r.shape[0] - 1, -1, -1):
        count = torch.round(remaining[:, j] / r[j, j]) + offsets[j]
        winding[:, j] = count
        remaining[:, :j + 1] = remaining[:, :j + 1] - count[:, None] * r[:j + 1, j]
    return winding, remaining


def _closest_lattice_images(displacement: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    q, r = torch.linalg.qr(basis.T)
    diagonal: List[float] = r.diagonal().abs().tolist()
    if any(length == 0.0 for length in diagonal):
        raise ValueError("periodic cell vectors must be linearly independent")

    # With higher indices fixed, a nearest-plane completion through index j has
    # squared error at most sum(r[i,i]**2 for i <= j) / 4. An integer farther
    # than this radius along axis j alone cannot minimize that completion.
    # The additional half accounts for centering on the nearest integer.
    first, second = diagonal[0], diagonal[1]
    second_limit = int(0.5 + 0.5 * math.sqrt(1.0 + (first / second)**2))
    third_limit = 0
    if len(diagonal) == 3:
        third = diagonal[2]
        third_limit = int(0.5 + 0.5 * math.sqrt(1.0 + (first / third)**2 + (second / third)**2))

    anchor, residual = _nearest_plane(displacement @ q, r)
    best_offset = torch.zeros_like(anchor)
    best_residual = residual
    for k in range(-third_limit, third_limit + 1):
        for j in range(-second_limit, second_limit + 1):
            if j == 0 and k == 0:
                continue
            offset, candidate = _nearest_plane(residual, r, j, k)
            # Compare squared lengths without adding any shared large components.
            difference = ((candidate - best_residual) * (candidate + best_residual)).sum(dim=1)
            better = (difference < 0.0)[:, None]
            best_offset = torch.where(better, offset, best_offset)
            best_residual = torch.where(better, candidate, best_residual)
    return anchor + best_offset


def _minimum_image(
    displacement: torch.Tensor, basis: torch.Tensor, infer_pbc: bool
) -> torch.Tensor:
    # A double-precision image search retains integral windings after many wraps,
    # including for a CV configured to evaluate its inputs in single precision.
    basis = basis.to(dtype=torch.float64)
    displacement = displacement.to(dtype=torch.float64)
    reference = basis.detach()
    gram = reference @ reference.T
    lengths2 = gram.diagonal()
    if not bool((torch.isfinite(lengths2) & (lengths2 > 0.0)).all()):
        if infer_pbc and not bool(reference.any()):
            return displacement - basis[:0].sum()
        raise ValueError("periodic cell vectors must be finite and nonzero")
    if torch.equal(gram, torch.diag(lengths2)):
        winding = torch.round((displacement.detach() @ reference.T) / lengths2)
        return displacement - winding @ basis

    reduced, change = _reduce_lattice_basis(reference)
    reduced_images = _closest_lattice_images(displacement.detach(), reduced)
    # Compute the value in the reduced cell to avoid cancelling large windings
    # in the supplied basis. At fixed Cartesian positions the cell partial uses
    # those supplied-basis windings, held fixed during differentiation.
    winding = reduced_images @ change
    return displacement - reduced_images @ reduced - winding @ (basis - reference)


class CartesianPCVectorLB(PCVectorLB):
    """Nearest Cartesian pair images with a cell partial at fixed positions.

    The optional ``pbc`` flags select periodic cell rows. With no flags, a
    supplied nonzero cell is fully periodic. An absent or zero cell is open.
    """

    def forward(
        self,
        pos: torch.Tensor,
        cell: Optional[torch.Tensor],
        side_array: torch.Tensor,
        pbc: Optional[Tuple[bool, bool, bool]] = None,
    ) -> torch.Tensor:
        if not torch.jit.is_scripting():
            pbc = _active_pbc.get() if pbc is None else _normalize_pbc(pbc)
        out_dtype = pos.dtype
        if self.use_internal_dtype:
            pos = pos.to(dtype=self.internal_dtype)
        displacement = pos[side_array[:, 1]] - pos[side_array[:, 0]]
        if cell is None:
            if pbc is not None and (pbc[0] or pbc[1] or pbc[2]):
                raise ValueError("periodic axes require a cell")
            return displacement.to(dtype=out_dtype)
        if self.use_internal_dtype:
            cell = cell.to(dtype=self.internal_dtype)
        basis = cell
        if pbc is not None and not (pbc[0] and pbc[1] and pbc[2]):
            rows = torch.jit.annotate(List[torch.Tensor], [])
            for i, periodic in enumerate(pbc):
                if periodic:
                    rows.append(cell[i])
            if not rows:
                return (displacement - cell[:0].sum()).to(dtype=out_dtype)
            basis = torch.stack(rows)
        wrapped = _minimum_image(displacement, basis, pbc is None)
        return wrapped.to(dtype=displacement.dtype).to(dtype=out_dtype)


class MolecularCount(torch.nn.Module):
    """PLUMED-style molecular count: ``sum_i f(n_i)``, or the mean when normalized.

    ``n_i`` is the coordination number from :class:`~pydyn.bias.base.colvar.CoordNum`,
    usually paired with ``LessThanCubic(0.8, 1.1)`` for PLUMED's
    ``SWITCH={CUBIC D_0=0.08 D_MAX=0.11}``.

    The ``MORE_THAN1`` component is deliberately **not** included: the production deck
    uses ``ARG=cn.between-1``, and ``cn.morethan-1`` is a different quantity.  Read
    columns by name, never by index -- reading the wrong column silently flips the sign.

    刻意**不**包含 ``MORE_THAN1`` 分量：生产 deck 用的是 ``ARG=cn.between-1``，而
    ``cn.morethan-1`` 是另一个量。列要按名字取，不要按序号——取错列会静默把符号弄反。

    Args:
        n_atoms: Number of atoms. / 原子数。
        bond_switch: Switch module, e.g. ``LessThanCubic(0.8, 1.1)``.
            / 开关模块，例如 ``LessThanCubic(0.8, 1.1)``。
        lower, upper, smear: The bead window. / bead 窗口。
        normalize: ``True`` gives a 0..1 average.  When you switch this, ``SIGMA`` must
            be divided by ``N`` in any downstream reweighting -- ``BARRIER`` is an energy
            and does not change.  ``normalize=False`` is the count that the PLUMED deck's
            ``SIGMA=0.1*N`` assumes.
            / ``True`` 给 0..1 平均。切换时下游重加权的 ``SIGMA`` 必须除以 ``N``；
            ``BARRIER`` 是能量不变。``normalize=False`` 才是 PLUMED deck 的计数口径。
        internal_dtype: ``None`` (caller dtype), ``"float32"`` or ``"float64"``.
            Forcing a narrower dtype changes the result silently.
            / ``None``（跟随调用方）、``"float32"`` 或 ``"float64"``。收窄会静默改变结果。
    """

    def __init__(
        self,
        n_atoms: int,
        bond_switch: torch.nn.Module,
        lower: float = 0.8,
        upper: float = 1.2,
        smear: float = 0.2,
        normalize: bool = False,
        internal_dtype: Optional[str] = None,
    ) -> None:
        super().__init__()
        from pydyn.bias.base.colvar import CoordNum

        self.n_atoms = int(n_atoms)
        self.normalize = bool(normalize)
        self.vectors = CartesianPCVectorLB(internal_dtype=internal_dtype)
        self.coord = CoordNum(self.n_atoms, bond_switch, internal_dtype=internal_dtype)
        self.bead = GaussianBead(lower, upper, smear)

    def cv_configuration(self) -> dict:
        """Describe the molecular-count settings. / 描述分子计数 CV 的设置。"""
        return {
            "type": type(self).__name__,
            "n_atoms": self.n_atoms,
            "normalize": self.normalize,
            "lower": self.bead.lower,
            "upper": self.bead.upper,
            "smear": self.bead.smear,
            "switch": type(getattr(self.coord, "switch", None)).__name__,
            "switch_parameters": _switch_parameters(self.coord),
        }

    def forward(
        self,
        pos: torch.Tensor,
        cell: torch.Tensor,
        side_array: torch.Tensor,
        pbc: tuple[bool, bool, bool] | None = None,
    ) -> torch.Tensor:
        """Return a length-1 tensor.

        Args:
            pos: ``(N, 3)`` positions in Angstrom. / ``(N,3)`` 坐标，单位 Å。
            cell: ``(3, 3)`` cell in Angstrom. / ``(3,3)`` 盒子，单位 Å。
            side_array: ``(M, 2)`` integer indices for unique directed minimum-image
                pairs between distinct atoms. / ``(M,2)`` 最小像有向对表，无重复或自边。
            pbc: Optional periodic flags for the three cell axes. / 逐轴周期性标志。

        Returns:
            ``(1,)`` CV value. / ``(1,)`` CV 值。
        """
        if pos.shape != (self.n_atoms, 3):
            raise ValueError(
                f"MolecularCount expects positions of shape ({self.n_atoms}, 3), got {tuple(pos.shape)}"
            )
        _check_directed(side_array, pos.shape[0])
        side_array = side_array.to(dtype=torch.long)
        args = (pos, cell, side_array)
        if pbc is None:
            vectors = self.vectors(*args)
        else:
            vectors = _call_with_pbc(
                self.vectors, args, _normalize_pbc(pbc), signature_of=self.vectors.forward
            )
        n = self.coord(vectors, side_array)
        weight = self.bead(n)
        value = weight.mean() if self.normalize else weight.sum()
        return value.reshape(1)


def _tensor_key(tensor):
    data = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return (str(tensor.dtype), tuple(tensor.shape), str(tensor.device),
            sha256(data).hexdigest())


def _hook_key(owner, prefix):
    return tuple(
        (name, tuple((key, id(fn)) for key, fn in getattr(owner, prefix + name, {}).items()))
        for name in _CALL_HOOKS if getattr(owner, prefix + name, None)
    )


def _cv_value_key(value):
    from ..forces.cache import copy_key

    if isinstance(value, torch.Tensor):
        try:
            return _tensor_key(value), True
        except (TypeError, ValueError, RuntimeError):
            # An unmaterialized or unsupported tensor layout cannot certify
            # reuse. A CV that can evaluate with it may still report a frame.
            return ("opaque_tensor", id(value)), False
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value), True
    if isinstance(value, slice):
        value = (slice, value.start, value.stop, value.step)
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        return ("opaque_array", id(value)), False
    try:
        return copy_key(value), True
    except (TypeError, RecursionError):
        return ("opaque", id(value)), False


def _declared_cv_settings(cv):
    describe = getattr(cv, "cv_configuration", None)
    if callable(describe):
        return describe()
    # Legacy custom CVs can still declare settings through their own dictionary method.
    parameters = getattr(cv, "parameters", None)
    if callable(parameters) and (
        getattr(parameters, "__func__", None) is not torch.nn.Module.parameters
    ):
        declared = parameters()
        if isinstance(declared, dict):
            return declared
    return None


def _cv_configuration(cv):
    """Snapshot declared CV settings, ordinary module settings and registered tensors."""
    key = getattr(cv, "cache_parameter_key", None)
    declared_key = key() if callable(key) else None
    settings, supported = _cv_value_key(declared_key)
    complete_key = declared_key is not None and supported
    if not complete_key:
        settings, supported = _cv_value_key(_declared_cv_settings(cv))
        if not supported:
            settings = None

    # An arbitrary Python module can read a closure or use a custom VJP.
    # Only an explicit complete key opts it into force reuse. Hooks always
    # execute afresh, including hooks whose closure changes between calls.
    global_hooks = _hook_key(torch.nn.modules.module, "_global_")
    reusable = complete_key and not global_hooks
    modules = {}
    for name, module in cv.named_modules():
        hooks = _hook_key(module, "_")
        if hooks or isinstance(module, torch.jit.ScriptModule):
            reusable = False
        forward = module.forward
        attrs = {}
        if not complete_key:
            for field, value in vars(module).items():
                if field in _MODULE_FIELDS:
                    continue
                attrs[field], supported = _cv_value_key(value)
                reusable = reusable and supported
        tensors = {}
        for field, value in (*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)):
            tensors[field], supported = _cv_value_key(value)
            reusable = reusable and supported
        modules[name] = (
            type(module).__module__, type(module).__qualname__, id(module),
            id(getattr(forward, "__func__", forward)), module.training, attrs, tensors, hooks,
        )
    return settings, modules, global_hooks, reusable


class CoordinationRestraint:
    """``V = 0.5 * kappa * (CV - target)^2`` on the ring-polymer centroid.

    Implements the bias protocol of
    :class:`~pydyn.bias.centroid.CentroidBiasBeadEvaluator`: it returns energy, forces
    and the virial for one configuration, and the caller evaluates it once at the
    centroid (route B).

    实现 :class:`~pydyn.bias.centroid.CentroidBiasBeadEvaluator` 的偏置协议：对一个构型返回
    能量、力与维里，调用方在质心上求值一次（路线 B）。

    CVs supply independent derivatives in Cartesian positions and the cell.
    A composed eager CV can inherit the evaluation's periodic axes through
    :class:`CartesianPCVectorLB`. A scripted CV receives them when its forward
    method declares a ``pbc`` keyword and can pass them to its geometric modules.
    The vendored ``PCVectorLB`` cell derivative already includes the affine
    coordinate motion through its fixed-fractional convention.

    Getting ``kappa`` wrong is not subtle in the code but is destructive in a run: a
    spring stiff enough on a small system drives the bias to tens of keV and the geometry
    check fails far from where the mistake was made.  :meth:`from_sigma` exists so the
    caller states a width in CV units instead of a raw constant.

    ``kappa`` 填错在代码里不显眼，在运行里却是灾难性的：小体系上过硬的弹簧会把偏置推到几十
    keV，然后在离错误很远的地方报几何检查失败。:meth:`from_sigma` 让调用方用 CV 单位下的
    宽度来表达，而不是手填一个常数。
    """

    def __init__(
        self,
        cv: torch.nn.Module,
        target: float,
        kappa: float,
        *,
        temperature: Optional[float] = None,
        energy_limit: float = 10.0,
    ) -> None:
        """
        Args:
            cv: Module with ``forward(pos, cell, side_array) -> (1,)``.
                / 具有该签名的模块。
            target: Restraint centre in CV units. / 约束中心（CV 单位）。
            kappa: Spring constant in energy per CV-unit squared.
                / 弹簧常数，单位 能量/CV²。
            temperature: Optional.  When given, the bias energy at one sigma is reported
                and a spring that would exceed ``energy_limit`` at the *current* CV is
                flagged, because that is the failure mode seen in practice.
                / 可选。给出时会报告一个 sigma 处的偏置能，并在当前 CV 下超过
                ``energy_limit`` 时报警——那是实践中真正出现的失败模式。
            energy_limit: Energy in eV above which a warning is issued.
                / 超过该能量（eV）时报警。
        """
        if kappa <= 0.0:
            raise ValueError("kappa must be positive")
        self.cv = cv
        self.target = float(target)
        self.kappa = float(kappa)
        self.temperature = None if temperature is None else float(temperature)
        self.energy_limit = float(energy_limit)
        self.sigma: Optional[float] = None
        self._last_warning: Optional[str] = None

    @classmethod
    def from_sigma(
        cls,
        cv: torch.nn.Module,
        target: float,
        sigma: float,
        temperature: float,
        **kwargs: Any,
    ) -> "CoordinationRestraint":
        """Build from a desired width in CV units: ``kappa = kT / sigma^2``.

        Stating a width is how umbrella windows are actually planned; stating a raw
        spring constant is how the 47 keV accident happens.

        用期望宽度构造：``kappa = kT/sigma^2``。窗口是按宽度规划的；直接给弹簧常数才会
        造成 47 keV 那种事故。

        Args:
            cv: CV module. / CV 模块。
            target: Restraint centre. / 约束中心。
            sigma: Desired CV fluctuation width. / 期望的 CV 涨落宽度。
            temperature: Temperature in kelvin. / 温度（K）。

        Returns:
            A configured restraint. / 配置好的约束。
        """
        if sigma <= 0.0:
            raise ValueError("sigma must be positive")
        kT = 8.617333262e-5 * float(temperature)  # eV
        restraint = cls(
            cv, target, kT / (sigma * sigma), temperature=temperature, **kwargs
        )
        restraint.sigma = float(sigma)
        return restraint

    def parameters(self) -> dict:
        """Restraint settings, CV configuration and the contents of its registered tensors."""
        return self.evaluation_configuration()[0]

    def evaluation_configuration(self):
        """Observable identity and whether a static force/CV may be reused."""
        settings, modules, global_hooks, reusable = _cv_configuration(self.cv)
        parameters = {
            "target": self.target,
            "kappa": self.kappa,
            "type": type(self).__name__,
            "cv": modules if settings is None else settings,
        }
        if settings is not None:
            parameters["cv_modules"] = modules
        if global_hooks:
            parameters["global_hooks"] = global_hooks
        return parameters, reusable

    def evaluate(
        self,
        positions: Any,
        cell: Any = None,
        side_array: Any = None,
        *,
        pbc: tuple[bool, bool, bool] | None = None,
    ) -> dict:
        """Return ``V``, Cartesian forces and the negative affine strain derivative.

        Args:
            positions: ``(N, 3)`` in Angstrom; any array exposing ``__array__``.
                / ``(N,3)``，单位 Å。
            cell: ``(3, 3)`` in Angstrom, or ``None`` for a non-periodic evaluation.
                / ``(3,3)``，单位 Å；``None`` 表示不做周期性。
            side_array: ``(M, 2)`` directed pairs.  Required by CVs that need neighbours;
                a plain coordinate CV ignores it.
                / ``(M,2)`` 有向对表。需要邻居的 CV 必须给；纯坐标 CV 会忽略。
            pbc: Optional periodic flags for the three cell axes. With no flags,
                geometric CVs treat a nonzero cell as fully periodic and a
                missing or zero cell as nonperiodic. / 逐轴周期性标志。

        Returns:
            ``{"energy": float, "forces": (N,3), "virial": (3,3), "cv": float}``.
            Force and virial arrays use the positions' backend and device.
        """
        host = _to_host(positions)
        host_cell = None if cell is None else _to_host(cell)
        host_pairs = None if side_array is None else _to_host_int(side_array)
        pbc = _normalize_pbc(pbc)
        # Force evaluation owns its gradient scope and creates regular tensors
        # for autograd even when the surrounding trajectory runs in inference mode.
        with torch.inference_mode(False), torch.enable_grad():
            pos = torch.as_tensor(host, dtype=torch.float64).clone().requires_grad_(True)
            if host_cell is None:
                cell_t = torch.zeros((3, 3), dtype=torch.float64)
            else:
                cell_t = torch.as_tensor(host_cell, dtype=torch.float64).clone()
            cell_t.requires_grad_(True)
            pairs = None if host_pairs is None else torch.as_tensor(host_pairs, dtype=torch.long)

            # Scope the flags to this evaluation so a legacy composed CV can call
            # CartesianPCVectorLB through its existing three-argument interface.
            token = _active_pbc.set(pbc)
            try:
                cv_value = _call_with_pbc(
                    self.cv, (pos, cell_t, pairs), pbc, signature_of=getattr(self.cv, "forward", None)
                )
                if cv_value.shape not in ((), (1,)):
                    raise ValueError(f"centroid CV must give one scalar, got shape {tuple(cv_value.shape)}")
                delta = cv_value - self.target
                bias = 0.5 * self.kappa * (delta * delta).sum()
                # Keep zero gradients available when the CV ignores either tensor.
                bias = bias + 0.0 * (pos.sum() + cell_t.sum())
                pos_grad, cell_grad = torch.autograd.grad(bias, (pos, cell_t))
            finally:
                _active_pbc.reset(token)
            forces = (-pos_grad).detach().to(torch.float64)
            # The affine deformation right-multiplies both row-vector inputs.
            virial = pos.detach().T @ forces - cell_t.detach().T @ cell_grad
            force_array = forces.numpy()
            virial_array = virial.detach().to(torch.float64).numpy()
            energy, cv = float(bias.detach()), float(cv_value.detach())

        if energy > self.energy_limit:
            # Report what is actually wrong.  If the call came through from_sigma the
            # spring is by construction kT/sigma^2, so blaming a raw kappa would send the
            # reader to fix something that is already right -- the real cause is then a
            # target far outside the sampled CV range.
            # 报告真正的问题。若构造来自 from_sigma，弹簧按定义就是 kT/sigma^2，再指责"手填
            # kappa"会把人引去修一个本来就对的量——真正的原因通常是 target 远离 CV 的采样范围。
            if self.sigma is not None:
                self._last_warning = (
                    f"bias energy {energy:.3g} eV exceeds {self.energy_limit:.3g} eV. "
                    f"The spring came from from_sigma({self.sigma:.3g}), so kappa="
                    f"{self.kappa:.3g} matches the requested width; a bias this large "
                    "means the target sits far outside the sampled CV range. Check the "
                    "target, not the spring."
                )
            else:
                self._last_warning = (
                    f"bias energy {energy:.3g} eV exceeds {self.energy_limit:.3g} eV; "
                    f"kappa={self.kappa:.3g} is likely far too stiff for this system. "
                    "Build the restraint with from_sigma(sigma, temperature) instead of "
                    "a raw kappa."
                )

        xp = _array_module(positions)
        if xp is not np:
            with positions.device:
                force_array = xp.asarray(force_array)
                virial_array = xp.asarray(virial_array)
        return {
            "energy": energy,
            "forces": force_array,
            "virial": virial_array,
            "cv": cv,
        }

    def warning(self) -> Optional[str]:
        """The most recent energy-scale warning, if any. / 最近一次能量量级警告。"""
        return self._last_warning
