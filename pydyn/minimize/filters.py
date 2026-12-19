"""DOF adapters for exposing minimization coordinates and generalized forces.
用于暴露最小化坐标和广义力的自由度适配器。

Each DOFAdapter wraps a State and projects a subset of its degrees of freedom
into a unified (x, force) interface. Optimizers operate only on these flat
arrays; drivers own force evaluation and run-loop coordination.
/ 每个 DOFAdapter 封装一个 State，将其部分自由度投影到统一的
(x, force) 接口。优化器只操作这些平坦数组；驱动器负责力评估和运行循环。

Reference for cell DOF: Knuth et al., J. Chem. Phys. 143, 102601 (2015)
Reference for spin tangent-space projection: same convention as SIBSpinOp
"""

import cupy as cp
from typing import List
from ..forces.properties import FORCES, SPIN_TORQUES, VIRIAL


class DOFAdapter:
    """Base class exposing a subset of state DOF to an optimizer.
    向优化器暴露状态部分自由度的基类。

    Subclasses must implement get_x, set_x, project_forces,
    and n_dof. The state attribute must be set by the subclass.
    / 子类必须实现 get_x、set_x、project_forces 和 n_dof。
    子类必须设置 state 属性。
    """

    required_properties: List[str] = []

    def get_x(self) -> cp.ndarray:
        """Return current DOF values as a flat array.
        将当前自由度值作为平坦数组返回。

        Returns:
            1D array of DOF values. / 自由度值的一维数组。
        """
        raise NotImplementedError

    def set_x(self, x: cp.ndarray) -> None:
        """Write a flat array back into the state's DOF.
        将平坦数组写回状态的自由度。

        Args:
            x: 1D array of DOF values. / 自由度值的一维数组。
        """
        raise NotImplementedError

    def project_forces(self, results: dict) -> cp.ndarray:
        """Extract and transform the relevant forces from computed results.
        从计算结果中提取并变换相关力。

        Called by ForceEvaluator after force_model.compute().
        / 在 force_model.compute() 之后由 ForceEvaluator 调用。

        Args:
            results: force_model.results dict. / 力场模型结果字典。

        Returns:
            1D force array matching the DOF layout of get_x.
            / 与 get_x 自由度布局匹配的一维力数组。
        """
        raise NotImplementedError

    def n_dof(self) -> int:
        """Number of degrees of freedom exposed by this adapter.
        此适配器暴露的自由度数量。
        """
        raise NotImplementedError


class AtomDOF(DOFAdapter):
    """Exposes Cartesian atomic positions as DOF.
    将笛卡尔原子位置作为自由度暴露。

    Positions: r.ravel() in Angstroms, shape (3N,).
    Forces   : force_model.results["forces"].ravel() in eV/Ang, shape (3N,).
    / 位置：r.ravel()（埃），形状 (3N,)。
    / 力：force_model.results["forces"].ravel()（eV/Å），形状 (3N,)。
    """

    required_properties = [FORCES]

    def __init__(self, state):
        self.state = state

    def get_x(self) -> cp.ndarray:
        return self.state.local.r.ravel()

    def set_x(self, x: cp.ndarray) -> None:
        self.state.local.r = x.reshape(self.state.local.n_owned, 3)

    def project_forces(self, results: dict) -> cp.ndarray:
        return results[FORCES].ravel()

    def n_dof(self) -> int:
        return self.state.local.n_owned * 3


class CellDOF(DOFAdapter):
    """Exposes cell vectors as DOF with forces derived from the virial tensor.
    将晶胞矢量作为自由度暴露，力由维里张量推导。

    Positions: box.ravel() in Angstroms, shape (9,).
    Forces   : virial @ inv(box).T, shape (9,), units eV/Ang.

    The derivation follows dE/dh = -virial @ h^{-T} for zero target pressure,
    so the force (negative gradient) is virial @ inv(box).T.
    / 位置：box.ravel()（埃），形状 (9,)。
    / 力：virial @ inv(box).T，形状 (9,)，单位 eV/Å。
    / 推导遵循零目标压力下 dE/dh = -virial @ h^{-T}，
    / 因此力（负梯度）为 virial @ inv(box).T。

    Note: atomic positions are kept fixed in Cartesian space. Pair this with
    AtomDOF in a CompositeDOF to relax both simultaneously.
    / 注意：原子位置保持笛卡尔坐标不变。与 CompositeDOF 中的
    AtomDOF 配合使用可同时弛豫两者。
    """

    required_properties = [VIRIAL]

    def __init__(self, state):
        self.state = state

    def get_x(self) -> cp.ndarray:
        return self.state.box.ravel()

    def set_x(self, x: cp.ndarray) -> None:
        self.state.box = x.reshape(3, 3)

    def project_forces(self, results: dict) -> cp.ndarray:
        virial = results[VIRIAL]               # (3,3) eV
        inv_box = cp.linalg.inv(self.state.box)  # (3,3) Ang^{-1}
        # Force = virial @ inv(box).T  →  units: eV/Ang, matching atomic forces
        return (virial @ inv_box.T).ravel()

    def n_dof(self) -> int:
        return 9


class SpinDOF(DOFAdapter):
    """Exposes spin orientations as DOF with tangent-space projected forces.
    将自旋取向作为自由度暴露，力经切空间投影。

    Positions: spin.vector.ravel() (unit vectors), shape (3N,).
    Forces   : tangent projection of B_eff onto the sphere: B - (S·B)S,
               scaled by mu, shape (3N,).

    The spin magnitude is preserved: set_x renormalises vectors
    so |S| stays constant throughout optimisation.
    / 位置：spin.vector.ravel()（单位向量），形状 (3N,)。
    / 力：B_eff 在球面切空间的投影：B - (S·B)S，乘以 mu，形状 (3N,)。
    / 自旋大小保持不变：set_x 重新归一化向量，
    / 使 |S| 在整个优化过程中保持恒定。
    """

    required_properties = [SPIN_TORQUES]

    def __init__(self, state, mu: float = 1.0):
        """
        Args:
            state: Simulation state with SpinExtension. / 带有 SpinExtension 的模拟状态。
            mu: Scale factor for spin forces relative to atomic forces.
                Tune this to balance convergence rates between DOF types.
                / 自旋力相对于原子力的缩放因子。
                / 调整此参数以平衡不同自由度类型之间的收敛速率。
        """
        self.state = state
        state.get_extension("spin", required=True)
        self.mu = mu

    @property
    def spin(self):
        """Resolve the live extension even when the State handle is unchanged."""
        return self.state.get_extension("spin", required=True)

    def get_x(self) -> cp.ndarray:
        return self.spin.vector.ravel()

    def set_x(self, x: cp.ndarray) -> None:
        vecs = x.reshape(self.state.local.n_owned, 3)
        norms = cp.linalg.norm(vecs, axis=1, keepdims=True)
        self.spin.vector = vecs / cp.maximum(norms, 1e-10)

    def project_forces(self, results: dict) -> cp.ndarray:
        B_eff = results[SPIN_TORQUES]      # (N,3) eV
        s = self.spin.vector               # (N,3) unit vectors
        # Tangent-space projection: remove the component along s
        s_dot_B = cp.sum(s * B_eff, axis=1, keepdims=True)
        return ((B_eff - s_dot_B * s) * self.mu).ravel()

    def n_dof(self) -> int:
        return self.state.local.n_owned * 3


class CompositeDOF(DOFAdapter):
    """Combines multiple adapters into a single unified DOF space.
    将多个适配器合并为单一统一的自由度空间。

    ForceEvaluator calls force_model.compute once and then asks the composite
    adapter to project each required force chunk.
    / ForceEvaluator 调用一次 force_model.compute，然后让组合适配器投影
    每个需要的力块。

    Example:
        # Relax atoms + cell + spins simultaneously
        # 同时弛豫原子、晶胞和自旋
        dof = CompositeDOF(state, [
            AtomDOF(state),
            CellDOF(state),
            SpinDOF(state),
        ])
        opt = FIRE()
        driver = Minimization(dof, opt, force_evaluator, context)
    """

    def __init__(self, state, adapters: List[DOFAdapter]):
        """
        Args:
            state: Simulation state shared by all adapters.
                / 所有适配器共享的模拟状态。
            adapters: List of DOFAdapter instances. Each must reference the same state.
                / DOFAdapter 实例列表。每个实例必须引用相同的状态。
        """
        if not adapters:
            raise ValueError("CompositeDOF requires at least one adapter")
        for f in adapters:
            if f.state is not state:
                raise ValueError(
                    "All adapters in CompositeDOF must reference the same state"
                )
        self.state = state
        self.adapters = adapters

    def _scope_components(self):
        return self.adapters

    @property
    def required_properties(self) -> List[str]:
        """Ordered union of required_properties from all child adapters.
        所有子适配器的 required_properties 的有序并集。
        """
        properties = []
        seen = set()
        for adapter in self.adapters:
            for prop in adapter.required_properties:
                if prop not in seen:
                    seen.add(prop)
                    properties.append(prop)
        return properties

    def get_x(self) -> cp.ndarray:
        """Concatenate coordinates from all adapters.
        连接所有适配器的坐标。
        """
        return cp.concatenate([f.get_x() for f in self.adapters])

    def set_x(self, x: cp.ndarray) -> None:
        """Dispatch coordinate chunks to each adapter.
        将坐标块分发给每个适配器。
        """
        offset = 0
        for f in self.adapters:
            n = f.n_dof()
            f.set_x(x[offset:offset + n])
            offset += n

    def project_forces(self, results: dict) -> cp.ndarray:
        """Concatenate force chunks from all child adapters.
        连接所有子适配器的力块。
        """
        return cp.concatenate([f.project_forces(results) for f in self.adapters])

    def n_dof(self) -> int:
        """Total number of degrees of freedom across all adapters.
        所有适配器的自由度总数。
        """
        return sum(f.n_dof() for f in self.adapters)
