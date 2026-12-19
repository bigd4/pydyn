"""NPT (isotherm-isobaric) ensemble implementations.
NPT（等温等压）系综实现。
"""

from .base import Ensemble, Operator, _compiler_originals
from . import _linear_kernels, _drive_kernels
import cupy as cp
from ...constants import Constants
from ...context import pressure_from_eVA3
from ...forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from .barostat import COMPONENT_INDICES, active_stress_is_static, validate_target_components
from .barostat_work import (
    build_static_external_work, external_work_energy, external_work_gradient_tensor,
    matches_pressure_binding, static_pressure_target, validate_pressure_binding,
)
from .nhc import (
    NoseHooverChainThermostatOp,
    MTTKNPTBarostatOp,
)


def exprel(x):
    """Compute (exp(x) - 1) / x with a stable zero limit on CuPy arrays."""
    return cp.where(cp.abs(x) < 1e-12, 1 + x / 2 + x**2 / 6, cp.expm1(x) / x)


def solve_linear_evolution(A, X, dt, b=None):
    """
    dX/dt = A X + b
    X(t+dt) = exp(A*dt) * X(t) + (I-exp(A*dt)) / A * b
            = exp(A*dt) * X(t) + exprel(A*dt) * b * dt
    """
    # Symmetrize to handle numerical asymmetry
    A = 0.5 * (A + A.T)
    eigvals, U = cp.linalg.eigh(A)
    sol = (X @ U) * cp.exp(eigvals * dt)[None, :]
    if b is not None:
        sol += dt * (b @ U) * exprel(eigvals * dt)[None, :]
    return sol @ U.T


def _configured_evolution(config, A, X, dt, b=None):
    if _linear_kernels.compatible(config, A, X, b):
        return _linear_kernels.evolve(A, X, dt, b)
    return solve_linear_evolution(A, X, dt, b)


class BoxOp(Operator):
    """Box (cell) update operator for NPT ensemble.
    用于NPT系综的晶胞更新算子。
    """
    planning_mode = "read_then_write"
    required_extensions = ("mttk_barostat",)
    reads = ("system.cell", "mttk_barostat", "system.atom_count")
    modifies = ("system.cell",)

    def __init__(self, config):
        self.config = config

    def apply(self, state, context, dt):
        """Update cell vectors according to box momentum.
        根据晶胞动量更新晶胞矢量。
        d_box/dt = box_p / W · box
        """
        barostat = state.get_extension("mttk_barostat", required=True)
        updated = _linear_kernels.direct_evolve(self.config, barostat, state.box,
            dt, state.box, n_owned=state.local.n_owned, n_global=state.n_global, mode='box')
        if updated is not None:
            state.box = updated
            return
        rate_tensor = self.config.rate_tensor(
            barostat.box_p / barostat.W
        )
        state.box = _configured_evolution(
            self.config,
            rate_tensor,
            state.box,
            dt,
        )


class PositionOp(Operator):
    """Position update with box deformation in NPT ensemble.
    NPT系综中带有晶胞变形的位置更新算子。
    """
    planning_mode = "read_then_write"
    required_extensions = ("mttk_barostat",)
    reads = ("atom.position", "atom.momentum", "atom.mass", "system.cell",
             "mttk_barostat", "system.atom_count")
    modifies = ("atom.position",)

    def __init__(self, config):
        self.config = config

    def apply(self, state, context, dt):
        """Update positions with box scaling effects.
        更新位置并考虑晶胞缩放效应。
        dr/dt = p/m + box_p / W · r
        """
        barostat = state.get_extension("mttk_barostat", required=True)
        updated = _linear_kernels.direct_evolve(self.config, barostat, state.local.r,
            dt, state.box, n_owned=state.local.n_owned, n_global=state.n_global,
            mode='position', source=state.local.p, masses=state.local.m)
        if updated is not None:
            state.local.r = updated
            return
        rate_tensor = self.config.rate_tensor(
            barostat.box_p / barostat.W
        )
        state.local.r = _configured_evolution(
            self.config,
            rate_tensor,
            state.local.r,
            dt,
            state.local.p / state.local.m[:, None],
        )


class BoxMomentumOp(Operator):
    """Box momentum update operator for barostat.
    气压调节器的晶胞动量更新算子。
    """
    planning_mode = "read_then_write"
    # The provider supplies the whole virial at this occurrence.
    _substep_reductions = (VIRIAL, "kinetic_virial")
    required_properties = (VIRIAL,)
    required_extensions = ("mttk_barostat",)
    reads = ("atom.momentum", "atom.mass", "system.cell", "mttk_barostat", "system.atom_count")
    modifies = ("mttk_barostat.box_p",)

    def __init__(self, force_evaluator, config):
        self.force_evaluator = force_evaluator
        self.config = config

    def apply(self, state, context, dt):
        """Update box momentum from stress and kinetic contributions.
        从应力和动能贡献更新晶胞动量。
        d_box_p/dt = G_stress + G_kin
        """
        results = self.force_evaluator.compute(state, context, properties=[VIRIAL])
        kinetic_virial = state.kinetic_virial
        physical_input = _drive_kernels.builtin_components(self.config)
        if physical_input:
            drive_input = results[VIRIAL]
        else:
            # Preserve custom component callbacks and their original ordering.
            drive_input = results[VIRIAL] + kinetic_virial
            drives = self.config.component_values(drive_input)
        barostat = state.get_extension("mttk_barostat", required=True)
        work = barostat.static_external_work()
        if work is not None and active_stress_is_static(context, self.config.components):
            gradient_tensor = external_work_gradient_tensor(work, state.box)
            if _drive_kernels.update(self.config, drive_input, kinetic_virial,
                    barostat.box_p, state.n_global, dt, gradient=gradient_tensor,
                    physical=physical_input):
                return
            if physical_input:
                drives = self.config.component_values(drive_input + kinetic_virial)
            external_gradient = self.config.component_values(gradient_tensor)
            for component in self.config.components:
                drives[component] -= external_gradient[component]
        else:
            volume = state.volume
            if _drive_kernels.update(self.config, drive_input, kinetic_virial,
                    barostat.box_p, state.n_global, dt, volume=volume,
                    target=context.target_stress, physical=physical_input):
                return
            if physical_input:
                drives = self.config.component_values(drive_input + kinetic_virial)
            for component in self.config.components:
                drives[component] -= volume * context.target_stress[component]

        active_normals = self.config.active_normal_components
        if active_normals:
            normal_kinetic = self.config.component_values(kinetic_virial)
            correction = (
                sum(normal_kinetic[name] for name in active_normals)
                / (len(active_normals) * state.n_global)
            )
            for component in active_normals:
                drives[component] += correction

        drives = self.config.coupled_values(drives)
        drive_vector = cp.asarray(
            [drives[name] for name in self.config.components]
        )
        barostat.box_p += dt * drive_vector


class MomentumOp(Operator):
    """Atomic momentum update operator for NPT ensemble.
    NPT系综的原子动量更新算子。
    """
    planning_mode = "read_then_write"
    required_properties = (FORCES,)
    required_extensions = ("mttk_barostat",)
    reads = ("atom.momentum", "system.cell", "mttk_barostat", "system.atom_count")
    modifies = ("atom.momentum",)

    def __init__(self, force_evaluator, config):
        self.force_evaluator = force_evaluator
        self.config = config

    def apply(self, state, context, dt):
        """Update atomic momenta with box deformation coupling.
        更新原子动量并考虑晶胞变形耦合。
        The MTK trace correction acts on the controlled normal directions.
        """
        results = self.force_evaluator.compute(state, context, properties=[FORCES])
        self._apply_forces(state, context, dt, results[FORCES])

    def _apply_forces(self, state, context, dt, forces):
        """Apply a previously requested force packet without evaluating it again."""
        barostat = state.get_extension("mttk_barostat", required=True)
        updated = _linear_kernels.direct_evolve(self.config, barostat, state.local.p,
            dt, state.box, n_owned=state.local.n_owned, n_global=state.n_global,
            mode='momentum', source=forces, force_scale=Constants.e_to_mv2)
        if updated is not None:
            state.local.p = updated
            return
        rates = barostat.box_p / barostat.W
        rate_tensor = self.config.rate_tensor(rates)
        active_normals = self.config.active_normal_components
        if active_normals:
            mtk_rate = sum(rates[self.config.components.index(name)] for name in active_normals) / (
                len(active_normals) * state.n_global
            )
            if len(active_normals) == 3:
                rate_tensor = rate_tensor + mtk_rate * cp.eye(3)
            else:
                # Match the kinetic contribution used by BoxMomentumOp.
                # A custom rate_tensor may return borrowed storage.
                rate_tensor = rate_tensor.copy()
                for name in active_normals:
                    axis = COMPONENT_INDICES[name][0]
                    rate_tensor[axis, axis] += mtk_rate

        state.local.p = _configured_evolution(
            self.config,
            -rate_tensor,
            state.local.p,
            dt,
            Constants.e_to_mv2 * forces,
        )


class _MTTKPressureEnsemble(Ensemble):
    """Classical virial pressure and stress-target validation."""

    def validate_context(self, context):
        """Validate schedule-level barostat requirements."""
        self.barostat.validate_specification(context, defer_custom=True)

    def validate_resolved_targets(self, conditions):
        """Check the pressures used by this step before anyone can write state."""
        self.barostat.validate_coupled_targets(conditions.target_stress)

    def check_initial_entry(self, state, context):
        validate_target_components(context.target_stress, self.barostat.components)
        piston = state.get_extension("mttk_barostat")
        if piston is not None:
            validate_pressure_binding(piston, context, self.barostat.components)

    def check_step_entry(self, state, context, *, previous=None):
        piston = state.get_extension("mttk_barostat", required=True)
        validate_pressure_binding(piston, context if previous is None else previous,
                                  self.barostat.components)

    def prepare_pressure_step(self, state, previous, context, before_rebind):
        """Change the external load at the step boundary, retaining the evolved piston."""
        components = self.barostat.components
        # Two scheduled stages can both have no static work, even if a replacement
        # dropped a controlled axis. Check the new targets before accepting it.
        spec = getattr(context, "target_stress_spec", None)
        if spec is None or spec is not getattr(previous, "target_stress_spec", None):
            validate_target_components(context.target_stress, components)
        target = static_pressure_target(context, components)
        if target == static_pressure_target(previous, components):
            self.check_step_entry(state, context)
            return

        # Check the old binding and the incoming conditions before replacing work.
        self.check_step_entry(state, context, previous=previous)
        piston = state.get_extension("mttk_barostat", required=True)
        # Compare to the bound load so successive small edits cannot drift away.
        if matches_pressure_binding(piston, target, components):
            return
        self.barostat.validate(state, context)
        work = (build_static_external_work(state.box, context.target_stress, components)
                if target is not None else None)
        before_rebind()
        piston.bind_static_external_work(work)

    def get_pressure(self, state, context):
        """Calculate instantaneous pressure from virial.
        从维里定理计算瞬时压力。

        Returns pressure in GPa for reporting.
        / 返回 GPa 单位的压力用于输出。
        """
        stress = self.get_stress(state, context, unit="GPa")
        return float(cp.trace(stress) / 3)

    def get_stress(self, state, context, unit="GPa"):
        """Return the full pressure tensor, positive in compression."""
        results = self.force_evaluator.compute(state, context, properties=[VIRIAL])
        total_virial = results[VIRIAL] + state.kinetic_virial
        conversion = pressure_from_eVA3(1.0, unit)
        return total_virial / state.volume * conversion


class MTTKNPT(_MTTKPressureEnsemble):
    """NPT ensemble using MTTK (Martyna-Tobias-Tuckerman-Klein) algorithm.
    使用MTTK算法的NPT系综。
    """

    def __init__(self, t_tau, barostat, force_evaluator):
        self.force_evaluator = force_evaluator
        self.t_tau = t_tau
        self.barostat = barostat
        self.op_list = [
            (MTTKNPTBarostatOp(barostat), 0.5),
            (NoseHooverChainThermostatOp(t_tau), 0.5),
            (BoxMomentumOp(force_evaluator, barostat), 0.5),
            (MomentumOp(force_evaluator, barostat), 0.5),
            (PositionOp(barostat), 1.0),
            (BoxOp(barostat), 1.0),
            (MomentumOp(force_evaluator, barostat), 0.5),
            (BoxMomentumOp(force_evaluator, barostat), 0.5),
            (NoseHooverChainThermostatOp(t_tau), 0.5),
            (MTTKNPTBarostatOp(barostat), 0.5),
        ]

    def get_conserved_energy(self, state, context):
        """Calculate conserved quantity for MTTK NPT ensemble.
        计算MTTK NPT系综的守恒量。
        """

        kT = Constants.kB * context.target_temp  # eV
        results = self.force_evaluator.compute(
            state, context, properties=[POTENTIAL_ENERGY]
        )
        potential_energy = results[POTENTIAL_ENERGY]
        barostat = state.get_extension("mttk_barostat", required=True)
        thermostat = state.get_extension("nh_thermostat", required=True)
        tdof = context.particle_dof(state)
        work = barostat.static_external_work()
        if work is None or not active_stress_is_static(context, self.barostat.components):
            return None
        validate_pressure_binding(barostat, context, self.barostat.components)
        external_energy = external_work_energy(work, state.box)
        barostat_energy = (
            cp.sum(barostat.p_xi**2 / barostat.R) / 2
            + barostat.pressure_dof * kT * barostat.xi[0]
            + kT * cp.sum(barostat.xi[1:])
        )
        thermostat_energy = (
            tdof * kT * thermostat.eta[0]
            + kT * cp.sum(thermostat.eta[1:])
            + cp.sum(0.5 * thermostat.p_eta**2 / thermostat.Q)
        )
        conserved_energy = (
            potential_energy
            + state.kinetic_energy
            + barostat_energy
            + thermostat_energy
            + cp.sum(barostat.box_p**2 / barostat.W) / 2
            + external_energy
        )
        return float(conserved_energy)


# Definition-time identities for effect-aware preparation; later overrides remain opaque.
_COMPILER_ORIGINALS = _compiler_originals(BoxMomentumOp, MomentumOp, PositionOp, BoxOp)
_COMPILER_MOMENTUM_FORCES = MomentumOp._apply_forces
