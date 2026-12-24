"""Simulation state representation.
模拟状态表示。

This module defines the State class and extension classes for storing
atomic positions, momenta, masses, and auxiliary properties like spins
and thermostat/barostat variables.
"""

from contextlib import nullcontext
import math
from typing import Optional, Dict, Any, Literal, Union, overload
import cupy as cp
import numpy as np
from ._state_fields import CORE_FIELDS, CORE_FIELD_NAMESPACES, PERSISTENT_FIELDS
from .constants import Constants
from ase import Atoms, units


_RETIRED_FIELDS = {
    field.name: f"state.{field.path}" for field in CORE_FIELDS if field.owner == "state.local"
}
_RETIRED_FIELDS["N"] = "state.local.n_owned for owned rows or state.n_global for the total"


class LocalAtoms:
    """Owned atom rows for one State layout, excluding model input buffers.

    Reacquire this view after driving, rebinding or restoring the State.
    Replacing a field in the same layout does not resize the system.
    """

    __slots__ = ("r", "p", "m", "atomic_number", "_n_owned")

    def __init__(self, *, r, p, m, atomic_number):
        self._n_owned = len(r) if r is not None else 0
        self.r: Optional[cp.ndarray] = r
        self.p: Optional[cp.ndarray] = p
        self.m: Optional[cp.ndarray] = m
        self.atomic_number: Optional[cp.ndarray] = atomic_number

    @property
    def n_owned(self) -> int:
        """Number of rows in this layout, fixed until the next binding."""
        return self._n_owned


class State:
    """Physical state of one molecular system. / 单个体系的物理状态。

    The handle owns a local atom view, the shared cell and periodicity,
    and extensions such as spins and thermostat variables. Atom arrays
    live on the GPU. Periodic flags may be host metadata.
    通过 local 访问本地原子，晶胞、周期性和扩展保留在 State 上。

    Attributes:
        local: Owned positions, momenta, masses and atomic numbers.
        n_global: Total number of atoms in the system.
        box: Cell vectors in Angstroms, shape (3, 3).
        pbc: Periodic flags, shape (3,).
    """

    def __init__(
        self,
        r: Optional[cp.ndarray] = None,
        p: Optional[cp.ndarray] = None,
        m: Optional[cp.ndarray] = None,
        box: Optional[cp.ndarray] = None,
        atomic_number: Optional[cp.ndarray] = None,
        pbc: Optional[cp.ndarray] = None,
        extensions: Optional[list] = None,
    ) -> None:
        """Initialize a simulation state.
        初始化模拟状态。

        Args:
            r: Atomic positions in Angstroms. / 原子位置（埃）。
            p: Atomic momenta in amu*Ang/ps. / 原子动量（amu*Ang/ps）。
            m: Atomic masses in amu. / 原子质量（amu）。
            box: Simulation cell vectors (3x3 matrix). / 模拟盒矢量（3x3矩阵）。
            atomic_number: Atomic numbers. / 原子序数。
            pbc: Periodic boundary conditions. / 周期性边界条件。
            extensions: Optional list of Extension objects.
                / 扩展对象的可选列表。
        """
        self._bind_core(r=r, p=p, m=m, atomic_number=atomic_number, box=box, pbc=pbc)
        self._extensions: Dict[str, Any] = {}
        if extensions is not None:
            for ext in extensions:
                self.register_extension(ext)

    def _bind_core(self, *, r, p, m, atomic_number, box, pbc) -> None:
        """Install a complete layout without copying its arrays.

        A checkpoint preflight may be working on a shallow State copy.
        Never assign through its previous local owner.
        """
        self._local = LocalAtoms(r=r, p=p, m=m, atomic_number=atomic_number)
        self.box = box
        self.pbc = pbc

    @property
    def local(self) -> LocalAtoms:
        """Borrow the atom fields for the current layout."""
        return self._local

    @property
    def n_global(self) -> int:
        """On one GPU all atoms belong to this layout."""
        return self._local.n_owned

    def __setattr__(self, name: str, value: Any) -> None:
        # An assignment to a retired name would otherwise create a detached
        # attribute and silently leave the live simulation arrays unchanged.
        if name in _RETIRED_FIELDS:
            raise AttributeError(f"State.{name} was removed. Use {_RETIRED_FIELDS[name]}.")
        super().__setattr__(name, value)

    def register_extension(self, extension: Any, name: Optional[str] = None) -> None:
        """Register an extension with validation.
        通过验证注册扩展。

        The extension name defaults to extension.descriptor. Registered
        extensions are also exposed as attributes for concise physics code.
        / 验证扩展并将其存储在扩展注册表中。
        扩展名称默认为 extension.descriptor，并同时作为属性暴露，
        方便物理代码简洁访问。

        Args:
            extension: Extension object to register. / 要注册的扩展对象。
            name: Optional custom extension name. / 可选的自定义扩展名称。

        Raises:
            ValueError: If extension is None, the name is invalid, or the name
                conflicts with a core attribute or field namespace. Existing
                extensions may be replaced.
                / 扩展为空、名称无效或与核心属性或字段命名空间冲突时抛出。
                允许替换已注册扩展。
        """
        if extension is None:
            raise ValueError("Extension cannot be None")
        if name is None:
            name = getattr(extension, "descriptor", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Extension descriptor cannot be empty; expected a nonempty string name"
            )
        if name.startswith("_"):
            raise ValueError("Extension name cannot use a reserved private name")
        namespace = name.partition(".")[0]
        if namespace in CORE_FIELD_NAMESPACES:
            raise ValueError(
                f"Extension name {name!r} uses reserved State field namespace {namespace!r}. "
                "Rename the descriptor or pass a different name to register_extension()."
            )
        if name not in self._extensions and (
            name in _RETIRED_FIELDS
            or name in vars(self)
            or any(name in cls.__dict__ for cls in type(self).__mro__)
        ):
            raise ValueError(f"Extension name '{name}' conflicts with a State attribute")
        setattr(self, name, extension)
        self._extensions[name] = extension

    def get_extension(self, name: str, required: bool = False) -> Any:
        """Get a registered extension by name.
        按名称获取已注册的扩展。

        Args:
            name: Identifier of the extension. / 扩展的标识符。
            required: Raise ValueError if missing instead of returning None.
                / 如果缺失则引发 ValueError，而不是返回 None。

        Returns:
            The registered extension object, or None if missing and optional.
            / 已注册的扩展对象；如果缺失且非必需，则返回 None。

        Raises:
            ValueError: If required is True and extension is not found.
                / 如果 required 为 True 且未找到扩展，则引发 ValueError。
        """
        if name not in self._extensions:
            if not required:
                return None
            raise ValueError(
                f"State requires extension '{name}'. "
                f"Available extensions: {list(self._extensions.keys())}"
            )
        return self._extensions[name]

    def has_extension(self, name: str) -> bool:
        """Check if an extension is registered.
        检查是否已注册扩展。

        Args:
            name: Identifier of the extension. / 扩展的标识符。

        Returns:
            True if extension is registered, False otherwise.
            / 如果已注册扩展则返回 True，否则返回 False。
        """
        return name in self._extensions

    def iter_extensions(self):
        """Iterate over registered extensions as (name, extension) pairs.
        以 (名称, extension) 对遍历已注册扩展。
        """
        return iter(self._extensions.items())

    def remove_extension(self, name: str) -> None:
        """Remove an extension from the state.
        从状态移除扩展。

        Args:
            name: Extension identifier. / 扩展标识符。
        """
        if name not in self._extensions:
            return
        del self._extensions[name]
        if name in vars(self):
            delattr(self, name)

    @property
    def kinetic_energy(self) -> float:
        """Compute total kinetic energy in eV.
        计算总动能（eV）。

        Returns:
            Kinetic energy: sum(0.5 * p_i^2 / m_i) in eV.
            / 动能：sum(0.5 * p_i^2 / m_i) 以 eV 为单位。
        """
        atoms = self.local
        if atoms.p is None or atoms.m is None:
            return 0.0
        return 0.5 * cp.sum(atoms.p**2 / atoms.m[:, None]) * Constants.mv2_to_e

    @property
    def kinetic_virial(self) -> cp.ndarray:
        """Compute kinetic contribution to virial tensor in eV.
        计算动能对维里张量的贡献（eV）。

        Returns:
            3x3 kinetic virial tensor. / 3x3 动能维里张量。
        """
        atoms = self.local
        if atoms.p is None or atoms.m is None:
            return cp.zeros((3, 3))
        return atoms.p.T @ (atoms.p / atoms.m[:, None]) * Constants.mv2_to_e

    @property
    def volume(self) -> Union[float, cp.ndarray]:
        """Compute simulation cell volume in Angstroms^3.
        计算模拟盒体积（立方埃）。

        Returns:
            Nonnegative cell volume as a zero-dimensional CuPy array, or 0.0
            when no cell is set. Backend cell restrictions still apply.
            / 非负盒体积（零维 CuPy 数组）；未设置盒时为 0.0。后端仍可限制盒类型。
        """
        if self.box is None:
            return 0.0
        return cp.abs(cp.linalg.det(self.box))

    @overload
    def from_atoms(
        self, atoms: Atoms, *, reduce_cell: bool = False, right_handed: bool = False,
        return_transform: Literal[False] = False, momentum_units: Literal["ase", "pydyn"] = "ase",
    ) -> "State": ...

    @overload
    def from_atoms(
        self, atoms: Atoms, *, reduce_cell: bool = False, right_handed: bool = False,
        return_transform: Literal[True], momentum_units: Literal["ase", "pydyn"] = "ase",
    ) -> tuple["State", np.ndarray]: ...

    @overload
    def from_atoms(
        self, atoms: Atoms, *, reduce_cell: bool = False, right_handed: bool = False,
        return_transform: bool, momentum_units: Literal["ase", "pydyn"] = "ase",
    ) -> Union["State", tuple["State", np.ndarray]]: ...

    def from_atoms(
        self, atoms: Atoms, *, reduce_cell: bool = False, right_handed: bool = False,
        return_transform: bool = False, momentum_units: Literal["ase", "pydyn"] = "ase",
    ) -> Union["State", tuple["State", np.ndarray]]:
        """Import an ASE structure, preserving Cartesian positions and momenta.

        By default, convert ASE momenta to amu·Å/ps. Pass `momentum_units="pydyn"`
        for inputs whose momenta already contain PyDyn values in amu·Å/ps.
        默认将 ASE 动量换算为 amu·Å/ps。输入已使用 PyDyn 单位时，指定
        `momentum_units="pydyn"` 直接读取数值。

        By default the input cell is copied as supplied. `reduce_cell` selects
        Niggli reduction for three periodic vectors or in-plane Gauss reduction
        for two. `right_handed` independently requests a positive determinant
        and requires a full-rank cell. Neither option wraps the atoms.

        Return self, or (self, U) when `return_transform=True`. U is a NumPy
        integer matrix satisfying H_new = U @ H_input for row cell vectors.
        仅在显式导入时换基；分数坐标和周期映像均按 s_input = s_new @ U 映射。
        """
        if momentum_units not in ("ase", "pydyn"):
            raise ValueError("momentum_units must be 'ase' or 'pydyn'")
        cell = atoms.get_cell()
        pbc = atoms.get_pbc()
        if reduce_cell or right_handed or return_transform:
            from ._cell_basis import transform_cell_basis

            cell, transform = transform_cell_basis(
                cell, pbc, reduce_cell=reduce_cell, right_handed=right_handed,
            )

        momenta = atoms.get_momenta()
        if momentum_units == "ase":
            momenta = momenta * (1000.0 * units.fs)
        self._bind_core(
            r=cp.array(atoms.get_positions()), p=cp.array(momenta),
            m=cp.array(atoms.get_masses()), atomic_number=cp.array(atoms.get_atomic_numbers()),
            box=cp.array(cell), pbc=pbc,
        )
        for _, ext in self.iter_extensions():
            ext.from_atoms(atoms)
        return (self, transform) if return_transform else self

    def to_atoms(self) -> Atoms:
        """Convert state to an ASE Atoms object.
        将状态转换为 ASE Atoms 对象。

        Returns:
            ASE Atoms object. / ASE Atoms 对象。
        """
        atoms = Atoms(
            numbers=cp.asnumpy(self.local.atomic_number),
            positions=cp.asnumpy(self.local.r),
            masses=cp.asnumpy(self.local.m),
            cell=cp.asnumpy(self.box),
            pbc=cp.asnumpy(self.pbc) if self.pbc is not None else None,
        )
        for _, ext in self.iter_extensions():
            ext.to_atoms(atoms)
        return atoms

    def configure_same_as(self, state2: Optional["State"]) -> bool:
        """Check if this state has the same configuration as another state.
        检查此状态是否与另一状态具有相同的配置。

        Verifies atom count, positions, cell parameters, and all extensions
        match within numerical tolerance.
        / 验证原子数、位置、盒参数和所有扩展在数值容差范围内匹配。

        Args:
            state2: State to compare with. / 要比较的状态。

        Returns:
            True if configurations match. / 如果配置匹配则为真。
        """
        if state2 is None:
            return False
        if self.n_global != state2.n_global:
            return False
        if not self._array_equal(self.local.atomic_number, state2.local.atomic_number):
            return False
        if not self._array_equal(self.pbc, state2.pbc):
            return False
        if not cp.allclose(self.local.r, state2.local.r, atol=1e-7):
            return False
        if not cp.allclose(self.box, state2.box, atol=1e-7):
            return False
        if set(self._extensions) != set(state2._extensions):
            return False
        for ext_name, ext in self.iter_extensions():
            other = state2.get_extension(ext_name)
            if other is None:
                return False
            if not ext.configure_same_as(other):
                return False
        return True

    @staticmethod
    def _array_equal(left: Optional[Any], right: Optional[Any]) -> bool:
        """Compare optional array-like values exactly."""
        if left is None or right is None:
            return left is right
        return bool(cp.array_equal(cp.asarray(left), cp.asarray(right)))

    def copy(self) -> "State":
        """Copy the state, preserving shared extension slots within the copy.
        深复制状态，并在副本内保留扩展注册名之间的共享关系。

        Returns:
            New State object with copied arrays. / 包含已复制数组的新 State 对象。
        """
        core = {}
        for field in PERSISTENT_FIELDS:
            value = field.read(self)
            core[field.name] = None if value is None else value.copy()
        new_state = self.__class__(**core)
        # Register in slot order even when names for one owner are interleaved.
        copies = {}
        for ext_name, ext in self.iter_extensions():
            key = id(ext)
            if key not in copies:
                copies[key] = ext.copy()
            new_state.register_extension(copies[key], name=ext_name)
        return new_state


class Extension:
    """Base class for state extensions.
    状态扩展的基类。

    Extensions add auxiliary data to the simulation state, such as spin
    moments, thermostat variables, or barostat variables.
    / 扩展向模拟状态添加辅助数据，例如自旋矩、恒温器变量或恒压器变量。
    """

    descriptor: Optional[str] = None

    def from_atoms(self, atoms: Atoms) -> None:
        """Load extension data from ASE Atoms object.
        从 ASE Atoms 对象加载扩展数据。

        Args:
            atoms: ASE Atoms object. / ASE Atoms 对象。
        """
        ...

    def to_atoms(self, atoms: Atoms) -> None:
        """Store extension data in ASE Atoms object.
        在 ASE Atoms 对象中存储扩展数据。

        Args:
            atoms: ASE Atoms object to modify. / 要修改的 ASE Atoms 对象。
        """
        ...

    def copy(self) -> "Extension":
        """Create a copy of this extension.
        创建此扩展的副本。

        Returns:
            New Extension object. / 新扩展对象。
        """
        ...

    def configure_same_as(self, other: "Extension") -> bool:
        """Check if this extension has same configuration as another.
        检查此扩展是否与另一个扩展具有相同的配置。

        Args:
            other: Extension to compare with. / 要比较的扩展。

        Returns:
            True if configurations match. / 如果配置匹配则为真。
        """
        ...


class SpinExtension(Extension):
    """Extension for storing atomic spin moments.
    用于存储原子自旋矩的扩展。

    Stores spin moments as magnitude and direction vectors. Magnitude
    is stored separately to efficiently compute magnetic properties.
    / 将自旋矩存储为大小和方向向量。单独存储大小以有效计算磁性质。

    Attributes:
        magnitude: Spin magnitude for each atom, shape (N,).
            / 每个原子的自旋大小，形状 (N,)。
        vector: Spin direction (unit vectors), shape (N, 3).
            / 自旋方向（单位向量），形状 (N, 3)。
        inv_magnitude: Inverse magnitude for efficient calculations.
            / 用于有效计算的倒数大小。
    """

    descriptor: str = "spin"

    def __init__(self, spins: Optional[cp.ndarray] = None) -> None:
        """Initialize spin extension.
        初始化自旋扩展。

        Args:
            spins: Spin moment vectors in Bohr magnetons, shape (N, 3).
                / 自旋矩向量（Bohr 磁子），形状 (N, 3)。
        """
        self.magnitude: Optional[cp.ndarray] = None
        self.vector: Optional[cp.ndarray] = None
        self.inv_magnitude: Optional[cp.ndarray] = None
        self.spins = spins

    @property
    def spins(self) -> Optional[cp.ndarray]:
        """Get spin moment vectors.
        获取自旋矩向量。

        Returns:
            Spin moments in Bohr magnetons. / 自旋矩（Bohr 磁子）。
        """
        if self.vector is None or self.magnitude is None:
            return None
        return self.vector * self.magnitude[:, None]

    @spins.setter
    def spins(self, spins: Optional[cp.ndarray]) -> None:
        """Set spin moment vectors and decompose into magnitude and direction.
        设置自旋矩向量并分解为大小和方向。

        Args:
            spins: Spin moment vectors. / 自旋矩向量。

        Moments at or below 0.01 Bohr magnetons have zero direction and inverse
        magnitude; their input magnitudes are retained.
        / 不超过 0.01 Bohr 磁子的磁矩，其方向与倒数置零，保留输入大小。
        """
        if spins is not None:
            self.magnitude = cp.linalg.norm(spins, axis=1)
            self.inv_magnitude = cp.where(
                self.magnitude > 0.01, 1.0 / self.magnitude, 0.0
            )
            self.vector = spins * self.inv_magnitude[:, None]

    @property
    def magnetic_moment(self) -> Optional[cp.ndarray]:
        """Compute the dimensionless normalized magnetization vector.
        计算无量纲的归一化磁化矢量。

        Returns:
            sum(spins) / sum(magnitude), or a zero vector if total magnitude
            is zero. This is not a unit direction or a total moment in Bohr
            magnetons. Returns None for an unpopulated extension.
            / sum(spins) / sum(magnitude)，总大小为零时返回零矢量；
            不是单位方向，也不是以 Bohr 磁子为单位的总磁矩。未填充时返回 None。
        """
        if self.spins is None:
            return None
        total_magnitude = cp.sum(self.magnitude)
        return cp.sum(self.spins, axis=0) / cp.where(
            total_magnitude > 0, total_magnitude, 1.0
        )

    def from_atoms(self, atoms: Atoms) -> None:
        """Load spins from ASE Atoms.info['spin'].
        从 ASE Atoms.info['spin'] 加载自旋。

        Args:
            atoms: ASE Atoms object. / ASE Atoms 对象。
        """
        if "spin" not in atoms.info:
            raise ValueError("SpinExtension requires spin moments in atoms.info['spin']")
        self.spins = cp.array(atoms.info["spin"])

    def to_atoms(self, atoms: Atoms) -> None:
        """Store spins in ASE Atoms.info['spin'].
        在 ASE Atoms.info['spin'] 中存储自旋。

        Args:
            atoms: ASE Atoms object to modify. / 要修改的 ASE Atoms 对象。
        """
        atoms.info["spin"] = cp.asnumpy(self.spins)

    def configure_same_as(self, other: "SpinExtension") -> bool:
        """Check if spin configuration matches another extension.
        检查自旋配置是否与另一个扩展匹配。

        Args:
            other: Extension to compare with. / 要比较的扩展。

        Returns:
            True if spins are close. / 如果自旋接近则为真。
        """
        return cp.allclose(self.spins, other.spins, atol=1e-7)

    def state_dict(self, state, conditions):
        return _extension_state_dict(self)

    def load_state_dict(self, payload, state, conditions):
        _load_extension_state(self, payload, ())

    def copy(self) -> "SpinExtension":
        """Create a copy of this extension.
        创建此扩展的副本。

        Returns:
            New SpinExtension object. / 新 SpinExtension 对象。
        """
        if type(self) is SpinExtension:
            new = SpinExtension()
        else:
            # Preserve the constructor input used by existing subclasses.
            new = type(self)(spins=self.spins)
        # The stored arrays retain the exact nominal moments and midpoints.
        for name in ("magnitude", "vector", "inv_magnitude"):
            value = getattr(self, name)
            setattr(new, name, None if value is None else value.copy())
        return new

    def get_spin_temperature(
        self, state: State, context: Any, force_evaluator: Any
    ) -> float:
        """Compute effective spin temperature from torques.
        从扭矩计算有效自旋温度。

        Uses the relationship between magnetic torque and thermal energy.
        Includes safety check for zero denominator.
        / 使用磁扭矩和热能之间的关系。
        包括零分母的安全检查。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            force_evaluator: ForceEvaluator with spin_torques provider.
                / 具有 spin_torques provider 的 ForceEvaluator。

        Returns:
            Effective spin temperature in Kelvin. / 有效自旋温度（开尔文）。
        """
        from .forces.properties import SPIN_TORQUES

        results = force_evaluator.compute(
            state, context, properties=[SPIN_TORQUES]
        )
        B_eff = results[SPIN_TORQUES]
        numerator = cp.sum(cp.linalg.norm(cp.cross(self.vector, B_eff), axis=1) ** 2)
        denominator = cp.sum(self.vector * B_eff)

        # Safe threshold to prevent division by zero
        # 安全阈值以防止除以零
        safe_threshold = 1e-12
        if cp.abs(denominator) < safe_threshold:
            return 0.0

        spin_temp = numerator / denominator / (2 * Constants.kB)
        return float(spin_temp)


class CanonicalSpinExtension(Extension):
    """Canonical Cartesian phase-space storage for atomic spins.

    Unlike :class:`SpinExtension`, this extension keeps the Cartesian spin
    coordinates directly and pairs them with canonical momenta and positive
    inertias.  It deliberately shares the ``spin`` descriptor so callers can
    opt into the new representation without changing State registration.
    """

    descriptor: str = "spin"

    def __init__(
        self,
        spins: Optional[cp.ndarray] = None,
        momenta: Optional[cp.ndarray] = None,
        inertias: Optional[cp.ndarray] = None,
        active_mask: Optional[cp.ndarray] = None,
    ) -> None:
        self.spins = None
        self.momenta = None
        self.inertias = None
        self.active_mask = None
        self._spin_dof = 0
        if spins is not None:
            self._set_phase_space(spins, momenta, inertias, active_mask)
        elif momenta is not None or inertias is not None or active_mask is not None:
            raise ValueError(
                "spins are required when momenta, inertias, or active_mask are set"
            )

    def _set_phase_space(
        self,
        spins: cp.ndarray,
        momenta: Optional[cp.ndarray],
        inertias: Optional[cp.ndarray],
        active_mask: Optional[cp.ndarray] = None,
    ) -> None:
        spin_array = cp.asarray(spins)
        if spin_array.ndim != 2 or spin_array.shape[1] != 3:
            raise ValueError("spins must have shape (N, 3)")
        if inertias is None:
            raise ValueError("inertias are required when spins are set")

        n_atoms = spin_array.shape[0]
        momentum_array = None if momenta is None else cp.asarray(momenta)
        inertia_array = cp.asarray(inertias)
        if active_mask is None:
            mask_array = cp.ones(n_atoms, dtype=bool)
        else:
            mask_array = cp.asarray(active_mask)
            if mask_array.dtype != cp.dtype(bool):
                raise TypeError("active_mask must have Boolean dtype")
            if mask_array.shape != (n_atoms,):
                raise ValueError("active_mask must have shape (N,)")
        input_arrays = [spin_array, inertia_array]
        if momentum_array is not None:
            input_arrays.append(momentum_array)
        if any(
            cp.issubdtype(array.dtype, cp.complexfloating)
            for array in input_arrays
        ):
            raise ValueError("canonical spin phase space must contain real values")
        real_dtype = cp.result_type(
            *(array.dtype for array in input_arrays),
            cp.float32,
        )

        self.spins = spin_array.astype(real_dtype, copy=True)
        self.momenta = (
            cp.zeros_like(self.spins)
            if momentum_array is None
            else momentum_array.astype(real_dtype, copy=True)
        )
        if inertia_array.ndim == 0:
            inertia_array = cp.full(n_atoms, inertia_array.item(), dtype=real_dtype)
        self.inertias = inertia_array.astype(real_dtype, copy=True)
        self.active_mask = mask_array.copy()
        self._validate_arrays(n_atoms)

    def _validate_arrays(self, n_atoms: int) -> None:
        """Validate shapes and numeric domains of canonical phase space."""
        if (
            self.spins is None
            or self.momenta is None
            or self.inertias is None
            or self.active_mask is None
        ):
            raise ValueError("Canonical spin phase space is not populated")
        if self.spins.shape != (n_atoms, 3):
            raise ValueError("spins must have shape (N, 3)")
        if self.momenta.shape != (n_atoms, 3):
            raise ValueError("momenta must have shape (N, 3)")
        if self.inertias.shape != (n_atoms,):
            raise ValueError("inertias must have shape (N,)")
        if self.active_mask.dtype != cp.dtype(bool):
            raise TypeError("active_mask must have Boolean dtype")
        if self.active_mask.shape != (n_atoms,):
            raise ValueError("active_mask must have shape (N,)")
        if not bool(cp.all(cp.isfinite(self.spins))):
            raise ValueError("spins must contain only finite values")
        if not bool(cp.all(cp.isfinite(self.momenta))):
            raise ValueError("momenta must contain only finite values")
        if not bool(cp.all(cp.isfinite(self.inertias))) or not bool(
            cp.all(self.inertias > 0)
        ):
            raise ValueError("inertias must be finite and strictly positive")
        inactive = ~self.active_mask
        if bool(cp.any(self.spins[inactive] != 0)) or bool(
            cp.any(self.momenta[inactive] != 0)
        ):
            raise ValueError(
                "Inactive spin sites must have exactly zero spins and momenta"
            )
        self._spin_dof = 3 * int(cp.count_nonzero(self.active_mask))

    @property
    def magnitude(self) -> Optional[cp.ndarray]:
        """Return the magnitude of each directly stored Cartesian spin."""
        if self.spins is None:
            return None
        return cp.linalg.norm(self.spins, axis=1)

    @property
    def vector(self) -> Optional[cp.ndarray]:
        """Return spin directions without modifying the stored coordinates."""
        if self.spins is None:
            return None
        direction = cp.zeros_like(self.spins)
        magnitude = self.magnitude
        nonzero = magnitude > 0
        direction[nonzero] = self.spins[nonzero] / magnitude[nonzero, None]
        return direction

    @property
    def kinetic_energy(self):
        """Return canonical spin kinetic energy without unit conversion."""
        if self.momenta is None or self.inertias is None:
            return 0.0
        active_momenta = self.momenta[self.active_mask]
        active_inertias = self.inertias[self.active_mask]
        return 0.5 * cp.sum(active_momenta**2 / active_inertias[:, None])

    @property
    def degrees_of_freedom(self) -> int:
        """Return the number of Cartesian canonical spin coordinates."""
        return self._spin_dof

    def scale_momenta(self, factor: float) -> None:
        """Scale the canonical spin momenta in place."""
        if self.momenta is not None:
            self.momenta[self.active_mask] *= factor

    def validate_atom_count(self, n_atoms: int) -> None:
        """Ensure populated phase space corresponds to ``n_atoms`` atoms."""
        if (
            self.spins is not None
            and self.spins.ndim > 0
            and self.spins.shape[0] != n_atoms
        ):
            raise ValueError(
                f"Canonical spin phase space expected {n_atoms} atoms, "
                f"got {self.spins.shape[0]}"
            )
        self._validate_arrays(n_atoms)

    def from_atoms(self, atoms: Atoms) -> None:
        """Load canonical spin phase space from ASE ``Atoms.info``."""
        keys = ("spin", "spin_momenta", "spin_inertias")
        if any(key not in atoms.info for key in keys):
            raise ValueError(
                "ASE Atoms.info requires canonical spin keys: " + ", ".join(keys)
            )
        self._set_phase_space(
            atoms.info["spin"],
            atoms.info["spin_momenta"],
            atoms.info["spin_inertias"],
            atoms.info.get("spin_active_mask"),
        )
        self.validate_atom_count(len(atoms))

    def to_atoms(self, atoms: Atoms) -> None:
        """Store canonical spin phase space in ASE ``Atoms.info``."""
        if self.spins is None:
            return
        atoms.info["spin"] = cp.asnumpy(self.spins)
        atoms.info["spin_momenta"] = cp.asnumpy(self.momenta)
        atoms.info["spin_inertias"] = cp.asnumpy(self.inertias)
        atoms.info["spin_active_mask"] = cp.asnumpy(self.active_mask)

    def state_dict(self, state, conditions):
        return _extension_state_dict(self)

    def load_state_dict(self, payload, state, conditions):
        _load_extension_state(self, payload, ('inertias', 'active_mask', '_spin_dof'))

    def copy(self) -> "CanonicalSpinExtension":
        """Return an independent canonical spin phase-space copy."""
        if self.spins is None:
            return self.__class__()
        return self.__class__(
            self.spins,
            self.momenta,
            self.inertias,
            self.active_mask,
        )

    def configure_same_as(self, other: "Extension") -> bool:
        """Check equality of Cartesian coordinates, momenta, and inertias."""
        return (
            isinstance(other, CanonicalSpinExtension)
            and self._same_array(self.spins, other.spins)
            and self._same_array(self.momenta, other.momenta)
            and self._same_array(self.inertias, other.inertias)
            and self._same_array(self.active_mask, other.active_mask)
        )

    @staticmethod
    def _same_array(left: Optional[cp.ndarray], right: Optional[cp.ndarray]) -> bool:
        if left is None or right is None:
            return left is right
        return bool(cp.array_equal(left, right))


class MTTKBarostatExtension(Extension):
    """Extension for MTTK (Martyna-Tobias-Tobias-Klein) barostat variables.
    MTTK（Martyna-Tobias-Tobias-Klein）恒压器变量的扩展。

    Stores variables needed for NPT ensemble dynamics including the
    cell strain rate (xi), cell momentum (p_xi), and related parameters.
    / 存储 NPT 系综动力学所需的变量，包括盒应变速率 (xi)、
    盒动量 (p_xi) 和相关参数。

    Attributes:
        W: Barostat mass parameter. / 恒压器质量参数。
        box_p: Box momentum conjugate to cell deformation.
            / 与盒变形共轭的盒动量。
        R: Current cell deformation matrix. / 当前盒变形矩阵。
        xi: Cell strain rate. / 盒应变速率。
        p_xi: Momentum conjugate to xi. / 与 xi 共轭的动量。
    """

    descriptor: str = "mttk_barostat"

    def __init__(
        self,
        W: Optional[cp.ndarray] = None,
        box_p: Optional[cp.ndarray] = None,
        R: Optional[cp.ndarray] = None,
        xi: Optional[cp.ndarray] = None,
        p_xi: Optional[cp.ndarray] = None,
        components=(),
        component_taus=(),
        pressure_dof: int = 0,
        reference_box: Optional[cp.ndarray] = None,
        reference_volume: Optional[cp.ndarray] = None,
        reference_target_stress: Optional[cp.ndarray] = None,
        reference_hydrostatic_pressure: Optional[float] = None,
        reference_deviatoric_sigma: Optional[cp.ndarray] = None,
        couple: Optional[str] = None,
        ring_inertia: Optional[tuple[int, int, float]] = None,
        chain_reference_temp: Optional[float] = None,
    ) -> None:
        """Initialize MTTK barostat extension.
        初始化 MTTK 恒压器扩展。

        Args:
            W: Barostat mass. / 恒压器质量。
            box_p: Box momentum. / 盒动量。
            R: Cell deformation matrix. / 盒变形矩阵。
            xi: Cell strain rate. / 盒应变速率。
            p_xi: Momentum conjugate to xi. / 与 xi 共轭的动量。
        """
        self.W: Optional[cp.ndarray] = W
        self.box_p: Optional[cp.ndarray] = box_p
        self.R: Optional[cp.ndarray] = R
        self.xi: Optional[cp.ndarray] = xi
        self.p_xi: Optional[cp.ndarray] = p_xi
        self.components = tuple(components)
        self.component_taus = tuple(float(value) for value in component_taus)
        self.pressure_dof = int(pressure_dof)
        self.couple = couple
        # (beads, atoms, reference kelvin) for a ring-polymer piston.
        self.ring_inertia = ring_inertia
        # The original piston bath sets R and the classical W. A ring
        # piston can have a separate mass temperature in ring_inertia.
        self.chain_reference_temp = (None if chain_reference_temp is None
                                     else float(chain_reference_temp))
        self.reference_box = reference_box
        self.reference_volume = reference_volume
        self.reference_target_stress = reference_target_stress
        self.reference_hydrostatic_pressure = reference_hydrostatic_pressure
        self.reference_deviatoric_sigma = reference_deviatoric_sigma

    def state_dict(self, state, conditions):
        """Own every chain/barostat variable and its reference metadata."""
        return _extension_state_dict(self)

    def load_state_dict(self, payload, state, conditions):
        """Validate configured layout before replacing dynamic variables."""
        legacy = isinstance(payload, dict) and payload.get("couple") is None
        if legacy:
            # Older NPT frames did not record which normals were coupled.
            # Accept their existing layout, retaining that uncertainty on reuse.
            payload = dict(payload, couple=self.couple)
        if isinstance(payload, dict) and "ring_inertia" not in payload:
            # Previous classical checkpoint writers had only the classical mass law.
            payload = dict(payload, ring_inertia=None)
        _load_extension_state(
            self, payload, ('components', 'component_taus', 'pressure_dof', 'couple',
                            'ring_inertia', 'chain_reference_temp')
        )
        if legacy:
            self.couple = None

    def copy(self) -> "MTTKBarostatExtension":
        """Create a copy of this extension.
        创建此扩展的副本。

        Returns:
            New MTTKBarostatExtension object. / 新 MTTKBarostatExtension 对象。
        """
        new = self.__class__(
            W=self.W.copy() if hasattr(self.W, "copy") else self.W,
            box_p=self.box_p.copy() if self.box_p is not None else None,
            R=self.R.copy() if self.R is not None else None,
            xi=self.xi.copy() if self.xi is not None else None,
            p_xi=self.p_xi.copy() if self.p_xi is not None else None,
            components=self.components,
            component_taus=self.component_taus,
            pressure_dof=self.pressure_dof,
            couple=self.couple,
            ring_inertia=self.ring_inertia,
            chain_reference_temp=self.chain_reference_temp,
            reference_box=(
                self.reference_box.copy()
                if self.reference_box is not None
                else None
            ),
            reference_volume=(
                self.reference_volume.copy()
                if hasattr(self.reference_volume, "copy")
                else self.reference_volume
            ),
            reference_target_stress=(
                self.reference_target_stress.copy()
                if self.reference_target_stress is not None
                else None
            ),
            reference_hydrostatic_pressure=self.reference_hydrostatic_pressure,
            reference_deviatoric_sigma=(
                self.reference_deviatoric_sigma.copy()
                if self.reference_deviatoric_sigma is not None
                else None
            ),
        )
        return new

    def bind_static_external_work(self, work):
        """Replace only the external-work reference at a pressure-stage boundary."""
        self.reference_box = work.reference_box if work is not None else None
        self.reference_volume = work.reference_volume if work is not None else None
        self.reference_target_stress = work.target_stress if work is not None else None
        self.reference_hydrostatic_pressure = work.hydrostatic_pressure if work is not None else None
        self.reference_deviatoric_sigma = work.deviatoric_sigma if work is not None else None

    def static_external_work(self):
        """Return static external-work data, or None for scheduled targets."""
        if self.reference_box is None:
            return None
        from .dynamics.ensembles.barostat_work import StaticExternalWork

        return StaticExternalWork(
            reference_box=self.reference_box,
            reference_volume=self.reference_volume,
            target_stress=self.reference_target_stress,
            hydrostatic_pressure=self.reference_hydrostatic_pressure,
            deviatoric_sigma=self.reference_deviatoric_sigma,
        )

    def configure_same_as(self, other: "MTTKBarostatExtension") -> bool:
        """Check if barostat configuration matches another extension.
        检查恒压器配置是否与另一个扩展匹配。

        For barostats, exact matching is not required as they equilibrate.
        / 对于恒压器，不需要精确匹配，因为它们会平衡。

        Args:
            other: Extension to compare with. / 要比较的扩展。

        Returns:
            Always True for barostat compatibility. / 对于恒压器兼容性始终为真。
        """
        return (
            self.components == other.components
            and self.component_taus == other.component_taus
            and self.pressure_dof == other.pressure_dof
            and self.couple == other.couple
            and self.ring_inertia == other.ring_inertia
            and self.chain_reference_temp == other.chain_reference_temp
            and self._optional_allclose(self.reference_box, other.reference_box)
            and self._optional_allclose(
                self.reference_volume,
                other.reference_volume,
            )
            and self._optional_allclose(
                self.reference_target_stress,
                other.reference_target_stress,
            )
            and self.reference_hydrostatic_pressure
            == other.reference_hydrostatic_pressure
            and self._optional_allclose(
                self.reference_deviatoric_sigma,
                other.reference_deviatoric_sigma,
            )
        )

    @staticmethod
    def _optional_allclose(left, right) -> bool:
        """Compare optional numeric arrays or scalars."""
        if left is None or right is None:
            return left is right
        return bool(cp.allclose(cp.asarray(left), cp.asarray(right)))


_UNRESOLVED = object()


class NHThermostatExtension(Extension):
    """Extension for Nose-Hoover thermostat variables.
    Nose-Hoover 恒温器变量的扩展。

    Stores variables for the Nose-Hoover thermostat chain that maintains
    constant temperature in NVT simulations.
    / 存储 Nose-Hoover 恒温器链的变量，用于在 NVT 模拟中保持恒定温度。

    Attributes:
        Q: Thermostat mass parameters for chain, shape (M,).
            / 链的恒温器质量参数，形状 (M,)。
        eta: Thermostat position variables for chain, shape (M,).
            / 链的恒温器位置变量，形状 (M,)。
        p_eta: Thermostat momentum variables for chain, shape (M,).
            / 链的恒温器动量变量，形状 (M,)。
    """

    descriptor: str = "nh_thermostat"

    def __init__(
        self,
        Q: Optional[cp.ndarray] = None,
        eta: Optional[cp.ndarray] = None,
        p_eta: Optional[cp.ndarray] = None,
        t_tau: Optional[float] = None,
        tchain: Optional[int] = None,
        reference_target_temp: Optional[float] = None,
        particle_dof: Optional[int] = None,
    ) -> None:
        """Initialize Nose-Hoover thermostat extension.
        初始化 Nose-Hoover 恒温器扩展。

        Args:
            Q: Thermostat mass parameters. / 恒温器质量参数。
            eta: Thermostat position variables. / 恒温器位置变量。
            p_eta: Thermostat momentum variables. / 恒温器动量变量。
        """
        self.Q: Optional[cp.ndarray] = Q
        self.eta: Optional[cp.ndarray] = eta
        self.p_eta: Optional[cp.ndarray] = p_eta
        self.t_tau: Optional[float] = None if t_tau is None else float(t_tau)
        self.tchain: Optional[int] = None if tchain is None else int(tchain)
        self.reference_target_temp: Optional[float] = (
            None if reference_target_temp is None else float(reference_target_temp)
        )
        self.particle_dof: Optional[int] = (
            None if particle_dof is None else int(particle_dof)
        )

    def state_dict(self, state, conditions):
        """Own every chain/barostat variable and its reference metadata."""
        return _extension_state_dict(self)

    def load_state_dict(self, payload, state, conditions):
        """Validate configured layout before replacing dynamic variables."""
        _load_extension_state(self, payload, ('t_tau', 'tchain', 'reference_target_temp', 'particle_dof'))

    def copy(self) -> "NHThermostatExtension":
        """Create a copy of this extension.
        创建此扩展的副本。

        Returns:
            New NHThermostatExtension object. / 新 NHThermostatExtension 对象。
        """
        new = self.__class__(
            Q=self.Q.copy() if self.Q is not None else None,
            eta=self.eta.copy() if self.eta is not None else None,
            p_eta=self.p_eta.copy() if self.p_eta is not None else None,
            t_tau=self.t_tau,
            tchain=self.tchain,
            reference_target_temp=self.reference_target_temp,
            particle_dof=self.particle_dof,
        )
        return new

    def configure_same_as(self, other: "NHThermostatExtension") -> bool:
        """Check if thermostat configuration matches another extension.
        检查恒温器配置是否与另一个扩展匹配。

        Thermostat masses depend on target temperature, particle degrees of
        freedom, chain length, and coupling time, so these parameters must
        match before an existing extension can be reused.

        Args:
            other: Extension to compare with. / 要比较的扩展。

        Returns:
            True if the thermostat configuration metadata matches.
        """
        return self._configuration_mismatch(
            other.t_tau, other.tchain, other.reference_target_temp, other.particle_dof
        ) is None

    def _configuration_mismatch(self, t_tau, tchain, reference_target_temp, particle_dof):
        """Device preflight may defer a runtime input. Missing metadata is never a wildcard."""
        if self.t_tau != t_tau:
            return "t_tau"
        if self.tchain != tchain:
            return "tchain"
        if reference_target_temp is not _UNRESOLVED and self.reference_target_temp != reference_target_temp:
            return "reference_target_temp"
        if particle_dof is not _UNRESOLVED and self.particle_dof != particle_dof:
            return "particle_dof"
        return None

    def get_thermostat_energy(self, state: State, context: Any) -> float:
        """Compute thermostat chain energy contribution.
        计算恒温器链能量贡献。

        Returns the energy-like contribution from thermostat variables
        according to Martyna, Tuckerman, Tobias, Klein (Mol Phys, 87, 1117).
        Thermostat chain energy = Sum(0.5*p_eta_k^2/Q_k) + L*k*T*eta_1
        + Sum(k*T*eta_k), where L = tdof (total degrees of freedom).
        / 根据 Martyna、Tuckerman、Tobias、Klein（Mol Phys、87、1117）
        返回恒温器变量的类能量贡献。恒温器链能量 = Sum(0.5*p_eta_k^2/Q_k)
        + L*k*T*eta_1 + Sum(k*T*eta_k)，其中 L = tdof（总自由度）。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context with target_temp.
                / 带有 target_temp 的模拟环境。

        Returns:
            Thermostat energy contribution in eV.
            / 恒温器能量贡献（eV）。
        """
        kT = Constants.kB * context.target_temp
        tdof = context.particle_dof(state)
        energy = (
            tdof * kT * self.eta[0]
            + kT * cp.sum(self.eta[1:])
            + cp.sum(0.5 * self.p_eta**2 / self.Q)
        )
        return float(energy)


class TSPINNHThermostatExtension(Extension):
    """Nosé--Hoover chain state coupled to canonical spin momenta."""

    descriptor: str = "tspin_nh_thermostat"

    def __init__(
        self,
        Q: Optional[cp.ndarray] = None,
        eta: Optional[cp.ndarray] = None,
        p_eta: Optional[cp.ndarray] = None,
        t_tau: Optional[float] = None,
        tchain: Optional[int] = None,
        reference_target_temp: Optional[float] = None,
        spin_dof: Optional[int] = None,
    ) -> None:
        self.Q = Q
        self.eta = eta
        self.p_eta = p_eta
        self.t_tau = None if t_tau is None else float(t_tau)
        self.tchain = None if tchain is None else int(tchain)
        self.reference_target_temp = (
            None if reference_target_temp is None else float(reference_target_temp)
        )
        self.spin_dof = None if spin_dof is None else int(spin_dof)

    def state_dict(self, state, conditions):
        return _extension_state_dict(self)

    def load_state_dict(self, payload, state, conditions):
        _load_extension_state(self, payload, ('t_tau', 'tchain', 'reference_target_temp', 'spin_dof'))

    def copy(self) -> "TSPINNHThermostatExtension":
        """Return an independent copy of chain state and configuration."""
        return self.__class__(
            Q=self.Q.copy() if self.Q is not None else None,
            eta=self.eta.copy() if self.eta is not None else None,
            p_eta=self.p_eta.copy() if self.p_eta is not None else None,
            t_tau=self.t_tau,
            tchain=self.tchain,
            reference_target_temp=self.reference_target_temp,
            spin_dof=self.spin_dof,
        )

    def configure_same_as(self, other: "Extension") -> bool:
        """Return whether another spin thermostat has compatible masses."""
        return (
            isinstance(other, TSPINNHThermostatExtension)
            and self.t_tau == other.t_tau
            and self.tchain == other.tchain
            and self.reference_target_temp == other.reference_target_temp
            and self.spin_dof == other.spin_dof
        )

    def get_thermostat_energy(self, state: State, context: Any) -> float:
        """Return the real-chain extended-energy contribution in eV."""
        kT = Constants.kB * context.target_temp
        real_chain = slice(0, self.tchain)
        energy = (
            self.spin_dof * kT * self.eta[0]
            + kT * cp.sum(self.eta[1:self.tchain])
            + cp.sum(
                0.5
                * self.p_eta[real_chain] ** 2
                / self.Q[real_chain]
            )
        )
        return float(energy)


class RingPolymerExtension(Extension):
    """Bead-resolved coordinates and momenta for path-integral MD.
    路径积分分子动力学的 bead 坐标与动量扩展。

    The bead arrays are the primary storage; ``State.local.r`` and ``State.local.p`` hold
    their arithmetic mean, i.e. the physical centroid.  Every operator that
    touches bead data must leave the state restored through
    :meth:`sync_from_beads`, and every external write to ``State.local.r``/``State.local.p``
    must go through :meth:`broadcast_centroid`.

    bead 数组是主存储；``State.local.r`` 与 ``State.local.p`` 保存它们的算术平均，也就是物理质心。
    凡是改动 bead 数据的算子，退出前都必须通过 :meth:`sync_from_beads` 恢复状态；凡是
    外部对 ``State.local.r``/``State.local.p`` 的写入，都必经 :meth:`broadcast_centroid`。

    Attributes:
        bead_r: Bead coordinates, shape ``(P, N, 3)``, in Angstrom.
            / bead 坐标，形状 ``(P, N, 3)``，单位 Å。
        bead_p: Bead momenta, shape ``(P, N, 3)``, in ``amu*Angstrom/ps``.
            / bead 动量，形状 ``(P, N, 3)``，单位 ``amu·Å/ps``。
        P: Number of beads, ``>= 1``.
            / bead 数，``>= 1``。
        T_ref: Temperature the spring constants and thermostat targets were
            built from, in kelvin.  Frozen at initialisation so that mass and
            chain parameters do not drift under a temperature ramp.
            / 构建弹簧常数与恒温目标所用的温度（K）。在初始化时冻结，避免在温度斜坡下
            质量与链参数漂移。
        nm_factor: Per-mode virtual-mass factor, shape ``(P,)``.  All ones for
            RPMD; other couplings (TRPMD, CMD) are not implemented.
            / 逐模虚拟质量因子，形状 ``(P,)``。RPMD 下全为 1；其他耦合（TRPMD、CMD）
            尚未实现。
        coupling: Coupling scheme identifier.
            / 耦合方案标识。
    """

    descriptor: str = "ring_polymer"

    #: Coupling schemes this extension currently supports.
    #: 本扩展当前支持的耦合方案。
    SUPPORTED_COUPLINGS = ("rpmd",)

    def _xp(self):
        """Array module of the stored bead arrays, defaulting to CuPy.
        返回已存 bead 数组所属的数组模块，默认 CuPy。

        Production always holds CuPy arrays here; NumPy is what the CPU-only
        verification path uses.  The two modules are interchangeable for every
        operation this extension performs.
        生产中这里总是 CuPy 数组；NumPy 只用于无 GPU 的验证路径。本扩展用到的每个运算
        在两个模块中语义一致。
        """
        for array in (self.bead_r, self.bead_p, self.nm_factor):
            if array is not None and isinstance(array, np.ndarray):
                return np
        return cp

    def __init__(
        self,
        bead_r: Optional[cp.ndarray] = None,
        bead_p: Optional[cp.ndarray] = None,
        P: Optional[int] = None,
        T_ref: Optional[float] = None,
        nm_factor: Optional[cp.ndarray] = None,
        coupling: str = "rpmd",
    ) -> None:
        """Initialize the ring-polymer extension.
        初始化环聚合物扩展。

        Args:
            bead_r: Bead coordinates ``(P, N, 3)`` in Angstrom.
                / bead 坐标 ``(P, N, 3)``，单位 Å。
            bead_p: Bead momenta ``(P, N, 3)`` in ``amu*Angstrom/ps``.
                / bead 动量 ``(P, N, 3)``，单位 ``amu·Å/ps``。
            P: Number of beads; inferred from the arrays when omitted.
                / bead 数；省略时从数组推断。
            T_ref: Reference temperature in kelvin.
                / 参考温度（K）。
            nm_factor: Per-mode virtual-mass factor ``(P,)``; defaults to ones.
                / 逐模虚拟质量因子 ``(P,)``；默认全 1。
            coupling: Coupling scheme; only ``"rpmd"`` is implemented.
                / 耦合方案；目前只实现 ``"rpmd"``。

        Raises:
            ValueError: If the described layout is inconsistent.
            TypeError: If ``P`` is not an integer.
        """
        xp = np if any(
            a is not None and isinstance(a, np.ndarray)
            for a in (bead_r, bead_p, nm_factor)
        ) else cp
        if bead_r is not None:
            if bead_r.ndim != 3:
                raise ValueError(
                    f"bead_r must be rank 3 (P, N, 3), got rank {bead_r.ndim}"
                )
            if int(bead_r.shape[-1]) != 3:
                raise ValueError(
                    f"bead_r last axis is {int(bead_r.shape[-1])}, expected 3"
                )
            if P is None:
                P = int(bead_r.shape[0])
            elif int(bead_r.shape[0]) != int(P):
                raise ValueError(
                    f"bead_r leading axis is {int(bead_r.shape[0])}, "
                    f"expected P={int(P)}"
                )
        if bead_p is not None:
            if bead_p.ndim != 3:
                raise ValueError(
                    f"bead_p must be rank 3 (P, N, 3), got rank {bead_p.ndim}"
                )
            if int(bead_p.shape[-1]) != 3:
                raise ValueError(
                    f"bead_p last axis is {int(bead_p.shape[-1])}, expected 3"
                )
            if P is None:
                P = int(bead_p.shape[0])
            elif int(bead_p.shape[0]) != int(P):
                raise ValueError(
                    f"bead_p leading axis is {int(bead_p.shape[0])}, "
                    f"expected P={int(P)}"
                )
        if bead_r is not None and bead_p is not None:
            if bead_r.shape != bead_p.shape:
                raise ValueError(
                    f"bead_r shape {tuple(bead_r.shape)} differs from "
                    f"bead_p shape {tuple(bead_p.shape)}"
                )
        if P is not None:
            if isinstance(P, bool) or not isinstance(P, (int, np.integer)):
                raise TypeError(f"P must be an integer, got {type(P).__name__}")
            P = int(P)
            if P < 1:
                raise ValueError(f"P must be >= 1, got {P}")
        if T_ref is not None:
            T_ref = float(T_ref)
            if not math.isfinite(T_ref) or T_ref <= 0.0:
                raise ValueError(f"T_ref must be finite and > 0, got {T_ref}")

        if nm_factor is not None:
            nm_factor = xp.asarray(nm_factor)
            if nm_factor.ndim != 1:
                raise ValueError(
                    f"nm_factor must be rank 1 (P,), got rank {nm_factor.ndim}"
                )
            if P is not None and int(nm_factor.shape[0]) != P:
                raise ValueError(
                    f"nm_factor length is {int(nm_factor.shape[0])}, expected P={P}"
                )
            if P is None:
                P = int(nm_factor.shape[0])
        elif P is not None:
            nm_factor = xp.ones(P, dtype=xp.float64)

        self.bead_r: Optional[cp.ndarray] = bead_r
        self.bead_p: Optional[cp.ndarray] = bead_p
        self.P: Optional[int] = P
        self.T_ref: Optional[float] = T_ref
        self.nm_factor: Optional[cp.ndarray] = nm_factor
        self.coupling: str = coupling
        self.validate_physical_parameters(xp)

    def validate_physical_parameters(self, xp=None) -> None:
        """Re-check the physical metadata, including after public mutation.
        重新校验物理元数据，也覆盖公开字段被外部修改之后的情况。

        Args:
            xp: Array module; inferred from the stored arrays when omitted.
                / 数组模块；省略时从已存数组推断。

        Raises:
            ValueError: If ``nm_factor`` is non-finite, non-positive or not all
                ones under the rpmd coupling.
        """
        if self.T_ref is not None and (not math.isfinite(self.T_ref) or self.T_ref <= 0.0):
            raise ValueError("T_ref must be finite and > 0")
        if self.coupling not in self.SUPPORTED_COUPLINGS:
            raise ValueError(f"coupling={self.coupling!r} is not implemented; supported: "
                             f"{self.SUPPORTED_COUPLINGS}")
        if self.P is None and self.nm_factor is None:
            return  # Unconfigured extension, before ring initialization.
        if self.nm_factor is None:
            raise ValueError("nm_factor must contain one factor per bead")
        xp = xp if xp is not None else self._xp()
        nm_factor = xp.asarray(self.nm_factor)
        if nm_factor.shape != (self.P,) or nm_factor.size == 0:
            raise ValueError(f"nm_factor must have shape (P,) for P={self.P}")
        if not bool(xp.all(nm_factor == 1)):
            if not bool(xp.all(xp.isfinite(nm_factor) & (nm_factor > 0))):
                raise ValueError("nm_factor must be finite and strictly positive")
            raise ValueError(
                "coupling='rpmd' requires nm_factor all ones; virtual-mass "
                "couplings (TRPMD/CMD) are not implemented"
            )

    # ------------------------------------------------------------------
    # Centroid <-> bead coupling
    # ------------------------------------------------------------------
    def centroid_r(self) -> cp.ndarray:
        """Arithmetic mean of the bead coordinates, shape ``(N, 3)``.
        bead 坐标的算术平均，形状 ``(N, 3)``。

        Returns:
            Centroid coordinates in Angstrom.
        """
        return self.bead_r.mean(axis=0)

    def centroid_p(self) -> cp.ndarray:
        """Arithmetic mean of the bead momenta, shape ``(N, 3)``.
        bead 动量的算术平均，形状 ``(N, 3)``。

        Returns:
            Centroid momentum in ``amu*Angstrom/ps``.
        """
        return self.bead_p.mean(axis=0)

    def sync_from_beads(self, state: "State") -> None:
        """Refresh ``State.local.r``/``State.local.p`` from the bead arrays.
        用 bead 数组刷新 ``State.local.r``/``State.local.p``。

        Call this at the end of every operator that touches bead coordinates or
        momenta.  The centroid is the arithmetic mean, so the two
        representations never drift apart by more than rounding.

        每个改动 bead 坐标或动量的算子在出口处都要调用。质心就是算术平均，因此两种表示
        之间只会差浮点舍入。

        Args:
            state: State to refresh.
                / 要刷新的状态。
        """
        self._check_state_layout(state)
        state.local.r, state.local.p = self.centroid_r(), self.centroid_p()

    def _check_state_layout(self, state: "State") -> None:
        """Refuse to write bead arrays that do not fit the attached state.
        拒绝把与所附加状态不匹配的 bead 数组写回去。

        ``sync_from_beads`` assigns into ``State.local.r``/``State.local.p``, so a bead array
        whose atom count or last axis disagrees with the state would silently
        rewrite the core layout of the simulation.  Checking here keeps the
        failure at the write boundary instead of the next force call.

        ``sync_from_beads`` 会写入 ``State.local.r``/``State.local.p``，因此原子数或末轴与状态不一致的
        bead 数组会静默改写模拟的核心布局。在这里检查可以把失败留在写入边界，而不是拖到下一次
        力评估。

        Args:
            state: State that is about to be written.

        Raises:
            ValueError: If the bead and state layouts disagree.
        """
        if self.bead_r is None or self.bead_p is None:
            raise ValueError("bead arrays are not populated")
        if (not isinstance(self.P, (int, np.integer)) or isinstance(self.P, bool)
                or self.P < 1):
            raise ValueError("P must be a positive integer")
        state_n = state.local.n_owned
        expected = (self.P, state_n, 3)
        for name in ("bead_r", "bead_p"):
            shape = getattr(getattr(self, name), "shape", None)
            if shape != expected:
                raise ValueError(f"{name} has shape {shape}, expected {expected} "
                                 f"for P={self.P} and bead atom count {state_n}")
        for name in ("r", "p"):
            value = getattr(state.local, name)
            if value is not None and value.shape != expected[1:]:
                raise ValueError(f"state.local.{name} has shape {value.shape}, expected {expected[1:]}")
        # A staged centroid comparison can carry just positions and momenta.
        if hasattr(state.local, "m") and getattr(state.local.m, "shape", None) != (state_n,):
            raise ValueError(f"state.local.m has shape {getattr(state.local.m, 'shape', None)}, "
                             f"expected ({state_n},)")

    def broadcast_centroid(
        self,
        state: "State",
        *,
        r: Optional[cp.ndarray] = None,
        p: Optional[cp.ndarray] = None,
    ) -> None:
        """Write a new centroid and propagate it to every bead.
        写入新质心并把它传播到所有 bead。

        Shifting every bead by the same vector leaves the internal modes
        untouched, which is exactly what a centroid move should do.  This is the
        only supported way to move ``State.local.r``/``State.local.p`` while a ring polymer
        is registered: assigning those attributes directly would desynchronise
        the two representations.

        把每个 bead 平移同一个矢量不会改变内部模，这正是质心移动应有的效果。这是注册了
        环聚合物时移动 ``State.local.r``/``State.local.p`` 的唯一受支持方式：直接给这两个属性赋值会让
        两种表示失同步。

        Args:
            state: State to update.
                / 要更新的状态。
            r: New centroid coordinates ``(N, 3)`` in Angstrom, or ``None``.
                / 新质心坐标 ``(N, 3)``，单位 Å，或 ``None``。
            p: New centroid momentum ``(N, 3)`` in ``amu*Angstrom/ps``, or ``None``.
                / 新质心动量 ``(N, 3)``，单位 ``amu·Å/ps``，或 ``None``。
        """
        self._check_state_layout(state)
        xp = self._xp()
        expected = self.bead_r.shape[1:]
        if r is not None:
            r = xp.asarray(r)
            if r.shape != expected:
                raise ValueError(f"centroid r has shape {r.shape}, expected {expected}")
            new_bead_r = self.bead_r + (r - self.centroid_r())[None, :, :]
        if p is not None:
            p = xp.asarray(p)
            if p.shape != expected:
                raise ValueError(f"centroid p has shape {p.shape}, expected {expected}")
            new_bead_p = self.bead_p + (p - self.centroid_p())[None, :, :]

        if r is not None:
            self.bead_r = new_bead_r
            state.local.r = self.centroid_r()
        if p is not None:
            self.bead_p = new_bead_p
            state.local.p = self.centroid_p()

    def centroid_mismatch(self, state: "State") -> tuple:
        """Largest gap between the state and the bead means.
        状态与 bead 均值之间的最大差距。

        Intended for debug invariant checks: two values near zero mean the two
        representations agree.

        供 debug 不变量检查使用：两个值都接近零表示两种表示一致。

        Args:
            state: State to compare against.
                / 用于比较的状态。

        Returns:
            ``(max|state.local.r - mean(bead_r)|, max|state.local.p - mean(bead_p)|)``.
        """
        self._check_state_layout(state)
        xp = self._xp()
        return (
            float(xp.abs(state.local.r - self.centroid_r()).max()),
            float(xp.abs(state.local.p - self.centroid_p()).max()),
        )

    # ------------------------------------------------------------------
    # Extension protocol
    # ------------------------------------------------------------------
    def state_dict(self, state, conditions):
        """Own the bead arrays and their physical metadata."""
        return _extension_state_dict(self)

    def load_state_dict(self, payload, state, conditions):
        from copy import copy

        staged = copy(self)
        if staged.T_ref is None:
            staged.T_ref = payload.get("T_ref")
        if staged.bead_r is None and state.local.r is not None:
            xp = np if isinstance(state.local.r, np.ndarray) else cp
            staged.bead_r = xp.broadcast_to(state.local.r, (staged.P, *state.local.r.shape))
        if staged.bead_p is None and state.local.p is not None:
            xp = np if isinstance(state.local.p, np.ndarray) else cp
            staged.bead_p = xp.broadcast_to(state.local.p, (staged.P, *state.local.p.shape))
        _load_extension_state(staged, payload, ("P", "T_ref", "nm_factor", "coupling"))
        staged.validate_physical_parameters()
        vars(self).update(vars(staged))

    def copy(self) -> "RingPolymerExtension":
        """Create a copy of this extension.
        创建此扩展的副本。

        The arrays are copied, not aliased: bead data is scientific state and
        must not be shared between two Simulation objects.

        数组是复制而非别名：bead 数据属于科学状态，不能在两个 Simulation 之间共享。

        Returns:
            New RingPolymerExtension object.
        """
        return self.__class__(
            bead_r=self.bead_r.copy() if self.bead_r is not None else None,
            bead_p=self.bead_p.copy() if self.bead_p is not None else None,
            P=self.P,
            T_ref=self.T_ref,
            nm_factor=(
                self.nm_factor.copy() if self.nm_factor is not None else None
            ),
            coupling=self.coupling,
        )

    def configure_same_as(self, other: "RingPolymerExtension") -> bool:
        """Check whether another extension describes the same ring polymer.
        检查另一个扩展是否描述同一个环聚合物。

        ``P``, ``T_ref``, ``nm_factor`` and the coupling scheme are part of the
        system identity: changing the bead count or the mass scaling changes the
        physics, so an existing extension must not be silently reused.

        ``P``、``T_ref``、``nm_factor`` 与耦合方案属于体系身份：改变 bead 数或质量标度
        就改变了物理，因此不能静默复用已有扩展。

        Args:
            other: Extension to compare with.
                / 要比较的扩展。

        Returns:
            True when the configuration metadata matches.
        """
        if not isinstance(other, RingPolymerExtension):
            return False
        if (self.P, self.T_ref, self.coupling) != (
            other.P,
            other.T_ref,
            other.coupling,
        ):
            return False
        if (self.nm_factor is None) != (other.nm_factor is None):
            return False
        if self.nm_factor is not None:
            if self.nm_factor.shape != other.nm_factor.shape:
                return False
            if not bool(self._xp().array_equal(self.nm_factor, other.nm_factor)):
                return False
        return True


def _extension_state_dict(extension):
    from .checkpoint import copy_payload
    return copy_payload(vars(extension))


def _load_extension_state(extension, payload, configuration):
    from .checkpoint import copy_payload
    from ._driver_checkpoint import require_match
    if not isinstance(payload, dict) or set(payload) != set(vars(extension)):
        raise ValueError("Extension checkpoint fields differ")
    owned = copy_payload(payload)
    for name in configuration:
        try:
            require_match(owned[name], copy_payload(getattr(extension, name)), f"extension.{name}")
        except ValueError as error:
            raise ValueError(f"Extension checkpoint configuration differs: {name}") from error
    for name, current in vars(extension).items():
        incoming = owned[name]
        if isinstance(current, (cp.ndarray, np.ndarray)):
            if not isinstance(incoming, np.ndarray) or (
                    incoming.shape != current.shape or incoming.dtype != current.dtype):
                raise ValueError(f"Extension checkpoint array layout differs: {name}")
            xp = np if isinstance(current, np.ndarray) else cp
            device = nullcontext() if xp is np else current.device
            with device:
                candidate = xp.asarray(incoming)
                if not bool(xp.isfinite(candidate).all()) or (name in ("Q", "W")
                        and not bool((candidate > 0).all())):
                    raise ValueError(f"Invalid extension checkpoint values: {name}")
                owned[name] = candidate
        elif (current is None) != (incoming is None):
            raise ValueError(f"Extension checkpoint optional field differs: {name}")
    vars(extension).update(owned)
