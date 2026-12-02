"""Kinetic-energy, pressure and stress estimators for ring polymers."""

import math
from typing import Any, Optional

from ...constants import Constants
from ...context import pressure_from_eVA3
from .ringpolymer import (
    _validate_temperature,
    bead_to_mode,
    build_mode_matrix,
    spring_energy,
    validate_bead_count,
)

__all__ = ["kinetic_cv", "kinetic_primitive", "kinetic_virial", "stress_cv"]


def kinetic_primitive(
    P: int, temperature: float, n_atoms: int, spring: float
) -> float:
    """Primitive kinetic-energy estimator, in eV.
    原始（primitive）动能估计量，单位 eV。

    ``K_prim = 1.5*N*P*k_B*T - V_spring/P``.  The ``N*P`` factor is deliberate:
    this estimator is built from the bead momenta, of which there are ``N*P``
    components, and the spring term is subtracted with the ``1/P`` that the
    design fixes.

    ``K_prim = 1.5*N*P*k_B*T - V_spring/P``。``N*P`` 是刻意的：该估计量由 bead 动量构成，
    共 ``N*P`` 个分量；弹簧项按设计以 ``1/P`` 扣除。

    Args:
        P: Number of beads. / bead 数。
        temperature: Physical temperature in kelvin. / 物理温度（K）。
        n_atoms: Number of atoms. / 原子数。
        spring: Spring energy ``V_spring`` in eV. / 弹簧能（eV）。

    Returns:
        The estimator in eV. / 估计量，单位 eV。
    """
    P = validate_bead_count(P)
    temperature = _validate_temperature(temperature)
    return 1.5 * n_atoms * P * Constants.kB * temperature - spring / P


def kinetic_virial(P: int, virial_sum: float) -> float:
    """Raw origin-reference kinetic virial, in eV, for spatially confined systems.
    以坐标原点为参考的原始动能维里，单位 eV，适用于空间受限的体系。

    This evaluates ``-sum_b r_b . f_b / (2P)``. The ensemble's ``K_vir``
    uses a bead reference so it also applies to free translations.

    Args:
        P: Number of beads. / bead 数。
        virial_sum: ``sum_b r_b . f_b`` in eV. / ``sum_b r_b·f_b``，单位 eV。

    Returns:
        The estimator in eV. / 估计量，单位 eV。
    """
    P = validate_bead_count(P)
    return -0.5 * virial_sum / P


def _kinetic_from_reference(
    P: int, temperature: float, n_atoms: int, displacement_virial: float
) -> float:
    """Kinetic estimator for a bead or centroid reference (Yamamoto, Eq. 10)."""
    P = validate_bead_count(P)
    temperature = _validate_temperature(temperature)
    return 1.5 * n_atoms * Constants.kB * temperature - 0.5 * displacement_virial / P


def kinetic_cv(P: int, temperature: float, n_atoms: int, centroid_virial: float) -> float:
    """Centroid-virial kinetic-energy estimator, in eV.
    质心-维里动能估计量，单位 eV。

    ``K_cv = 1.5*N*k_B*T - (1/(2P)) * sum_b (r_b - r_c) . f_b``.  This is the
    physical kinetic energy: the ``N`` (not ``N*P``) prefactor is what makes it
    the estimator recommended for production, and it has the smallest variance
    of the three.

    ``K_cv = 1.5*N*k_B*T - (1/(2P)) * Σ_b (r_b - r_c)·f_b``。这是物理动能：前缀是 ``N``
    （不是 ``N*P``），也是三个里方差最小、推荐用于生产的估计量。

    Args:
        P: Number of beads. / bead 数。
        temperature: Physical temperature in kelvin. / 物理温度（K）。
        n_atoms: Number of atoms. / 原子数。
        centroid_virial: ``sum_b (r_b - r_c) . f_b`` in eV.
            / ``Σ_b (r_b − r_c)·f_b``，单位 eV。

    Returns:
        The estimator in eV. / 估计量，单位 eV。
    """
    return _kinetic_from_reference(P, temperature, n_atoms, centroid_virial)


def stress_cv(
    volume: Any,
    kinetic_tensor: Any,
    centroid_virial_tensor: Any,
    bead_virial_sum: Any,
    P: int,
) -> Any:
    """Centroid-virial stress tensor in eV/Angstrom^3.
    质心-维里应力张量，单位 eV/Å³。

    ``sigma_cv = (K_tensor - G/P + W/P) / V`` where ``K_tensor = sum_i p_i (x)
    p_i / m_i`` **is already the kinetic virial** (its trace is ``2*K_c``), ``G =
    sum_b (r_b - r_c)(x)f_b`` and ``W = sum_b vir_b``.  The trace gives ``3*P_cv``,
    the form the design records as ``3*V*P_cv = 2*K_c - (1/P) sum (r-r_c).f +
    (1/P) sum vir_b``.

    ``sigma_cv = (K_tensor - G/P + W/P)/V``，其中 ``K_tensor = Σ_i p_i⊗p_i/m_i``
    **本身就是动能维里**（迹为 ``2*K_c``），``G``、``W`` 如上。其迹给出 ``3*P_cv``，与设计
    记录的 ``3*V*P_cv = 2*K_c - (1/P)Σ(r-r_c)·f + (1/P)Σvir_b`` 一致。

    .. warning::
       ``kinetic_tensor`` must be the kinetic virial, not half of it.  Passing
       ``0.5*sum p (x) p / m`` and multiplying by two here would look equivalent
       but doubles the kinetic contribution as soon as the two conventions drift
       apart.

       ``kinetic_tensor`` 必须传动能维里而不是它的一半。传 ``0.5·Σp⊗p/m`` 再在这里乘 2
       看似等价，但两处约定一旦漂移就会把动能项翻倍。

    At ``P = 1`` the ``G`` term vanishes and the expression reduces exactly to
    ``(vir + kinetic_virial)/V``, which is what the existing classical path
    computes; that identity is the strongest available check on the
    normalisation and on the sign of ``vir_b``.

    ``P = 1`` 时 ``G`` 项为零，表达式精确退化为 ``(vir + kinetic_virial)/V``，正是现有经典路径
    所算的量；这条恒等式是检验归一化与 ``vir_b`` 符号的最强手段。

    Args:
        volume: Cell volume in Angstrom^3. / 盒子体积（Å³）。
        kinetic_tensor: Centroid kinetic tensor in eV. / 质心动能张量（eV）。
        centroid_virial_tensor: ``G`` in eV. / ``G``，单位 eV。
        bead_virial_sum: ``W`` in eV. / ``W``，单位 eV。
        P: Number of beads. / bead 数。

    Returns:
        A ``(3, 3)`` tensor in eV/Angstrom^3.

    Raises:
        ValueError: If the cell has no finite, positive volume.
    """
    if not _has_positive_volume(volume):
        raise ValueError("centroid-virial stress requires a finite, positive volume")
    return _stress_numerator(kinetic_tensor, centroid_virial_tensor, bead_virial_sum, P) / volume


def _stress_numerator(kinetic_tensor, centroid_virial_tensor, bead_virial_sum, P):
    P = validate_bead_count(P)
    return kinetic_tensor - centroid_virial_tensor / P + bead_virial_sum / P


def _has_positive_volume(volume: Any) -> bool:
    value = float(volume)
    return math.isfinite(value) and value > 0.0


def _centroid_virial_tensor(extension: Any, forces: Any, xp: Any) -> Any:
    """Contract bead displacements from the centroid with bead forces."""
    centroid = extension.centroid_r()
    deviation = extension.bead_r - centroid[None, :, :]
    return xp.einsum("bna,bnc->ac", deviation, forces)


def _stress_virials(state: Any, extension: Any, xp: Any, packet: Any) -> tuple[Any, Any, Any]:
    """Compute the three virial tensors in eV for the stress estimator."""
    centroid_virial_tensor = _centroid_virial_tensor(extension, packet.forces, xp)
    bead_virial_sum = xp.sum(packet.virial, axis=0)
    kinetic_tensor = extension.centroid_p().T @ (
        extension.centroid_p() / state.m[:, None]
    ) * Constants.mv2_to_e
    return kinetic_tensor, centroid_virial_tensor, bead_virial_sum


def _stress_in_gpa(
    volume: Any, kinetic_tensor: Any, centroid_virial_tensor: Any, bead_virial_sum: Any, P: int
) -> tuple[Any, float]:
    conversion = pressure_from_eVA3(1.0, "GPa")
    # A molecule can have well-defined forces and energies in an open,
    # zero-volume cell. Only the volume-normalised quantities are unavailable.
    volume = float(volume)
    if not _has_positive_volume(volume):
        return None, conversion
    tensor = stress_cv(volume, kinetic_tensor, centroid_virial_tensor, bead_virial_sum, P)
    return tensor * conversion, conversion


def _pressure_from_stress(stress: Any, xp: Any) -> Optional[float]:
    return None if stress is None else float(xp.trace(stress) / 3)


def _estimate_pressure_stress(state: Any, extension: Any, xp: Any, packet: Any) -> dict[str, Any]:
    """Compute the centroid-virial pressure and stress from bead forces and virials."""
    kinetic_tensor, centroid_virial_tensor, bead_virial_sum = _stress_virials(
        state, extension, xp, packet
    )
    stress_gpa, _ = _stress_in_gpa(
        state.volume, kinetic_tensor, centroid_virial_tensor, bead_virial_sum, int(extension.P)
    )
    return {"stress_cv": stress_gpa, "p_cv": _pressure_from_stress(stress_gpa, xp)}


def _estimate_observables(
    state: Any, extension: Any, P: int, temperature: float, xp: Any, packet: Any
) -> dict[str, Any]:
    """Compute observables from the current bead force packet."""
    forces = packet.forces
    kinetic_tensor, centroid_virial_tensor, bead_virial_sum = _stress_virials(
        state, extension, xp, packet
    )

    modes_q = bead_to_mode(
        extension.bead_r, build_mode_matrix(P, xp=xp)
    )
    springs = spring_energy(modes_q, P, temperature, state.m, xp=xp)

    centroid_virial = float(xp.trace(centroid_virial_tensor))
    # The unwrapped ring is stored in a common image for each atom. Differences
    # from bead zero survive a lattice translation of that atom's whole ring.
    bead_displacement = extension.bead_r - extension.bead_r[0]
    bead_virial = float(xp.einsum("bna,bna->", bead_displacement, forces))
    n_atoms = int(state.m.shape[0])
    volume = state.volume

    stress_gpa, conversion = _stress_in_gpa(
        volume, kinetic_tensor, centroid_virial_tensor, bead_virial_sum, P
    )

    # Primitive pressure, in eV/Angstrom^3.  Both the spring term and the
    # potential virial carry the 1/P that turns the bead sums into physical
    # quantities; the kinetic term keeps the N*P prefactor of the primitive
    # estimator.  A literal transcription of the LAMMPS expression omits the
    # virial entirely and leaves the spring at its bead-normalised value,
    # which is wrong for this parametrisation.
    #
    # 原始压强，单位 eV/Å³。弹簧项与势维里都带 1/P（把 bead 求和化为物理量），动能项
    # 保留原始估计量的 N·P 前缀。逐字照抄 LAMMPS 表达式会完全漏掉维里，并让弹簧项停在
    # bead 归一上，对本参数化是错的。
    p_prim = None
    if stress_gpa is not None:
        pressure = (
            int(state.m.shape[0]) * P * Constants.kB * temperature
            - (2.0 / 3.0) * springs / P
            + float(xp.trace(bead_virial_sum)) / (3.0 * P)
        ) / volume
        p_prim = float(pressure) * conversion

    observations = {
        "K_prim": kinetic_primitive(P, temperature, n_atoms, springs),
        "K_vir": _kinetic_from_reference(P, temperature, n_atoms, bead_virial),
        "K_cv": kinetic_cv(P, temperature, n_atoms, centroid_virial),
        "V_spring": float(springs),
        "PE": float(getattr(packet, "physical_energy", packet.energy).sum()) / P,
        "stress_cv": stress_gpa,
        "p_prim": p_prim,
        "p_cv": _pressure_from_stress(stress_gpa, xp),
    }
    if getattr(packet, "bias_energy", None) is not None:
        observations.update(U_bias=packet.bias_energy, CV=packet.cv)
    return observations
