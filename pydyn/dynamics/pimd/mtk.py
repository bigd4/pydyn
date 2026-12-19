"""Centroid-coupled MTK constant-pressure dynamics for ring polymers."""

from dataclasses import dataclass

from ...bias.centroid import CentroidBiasBeadEvaluator
from ...constants import Constants
from ...forces.ownership import component_evaluators
from ...forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from ..ensembles.barostat import (
    BarostatConfig, COMPONENT_AXES, COMPONENT_INDICES, NORMAL_COMPONENTS,
    _COMPILER_METHODS, active_stress_is_static,
)
from ..ensembles.barostat_work import (
    external_work_energy, external_work_gradient_tensor, validate_pressure_binding,
)
from ..ensembles.base import Operator
from ..ensembles.npt import _MTTKPressureEnsemble
from .ensembles import PIMDBase, _free_ring_steps
from .estimators import _stress_numerator, _stress_virials
from .operators import PILELangevinOp, _extension, _extension_geometry
from .piston import PIMDMTKBarostatOp
from .ringpolymer import _array_module

__all__ = ["PIMDMTKNPH", "PIMDMTKNPT"]


@dataclass(frozen=True, eq=False, init=False)
class _PIMDBarostatConfig(BarostatConfig):
    """Keep the MTK operator sequence bound to one immutable configuration."""

    components: tuple[str, ...]
    couple: str
    component_taus: tuple[float, ...]

    rate_tensor = _COMPILER_METHODS["rate_tensor"]
    component_values = _COMPILER_METHODS["component_values"]
    coupled_values = _COMPILER_METHODS["coupled_values"]
    validate = BarostatConfig.validate
    validate_specification = BarostatConfig.validate_specification
    validate_coupled_targets = BarostatConfig.validate_coupled_targets
    active_normal_components = BarostatConfig.active_normal_components
    pressure_dof = BarostatConfig.pressure_dof

    def __init__(self, config):
        if type(config) not in (BarostatConfig, _PIMDBarostatConfig):
            raise TypeError("PIMD-MTK requires a built-in BarostatConfig")
        methods = ("rate_tensor", "component_values", "coupled_values", "validate",
                   "validate_specification", "validate_coupled_targets",
                   "active_normal_components", "pressure_dof")
        if any(name in vars(config) or getattr(type(config), name) is not getattr(type(self), name)
               for name in methods):
            raise TypeError("PIMD-MTK does not support custom BarostatConfig methods")
        taus = dict(zip(config.components, config.component_taus, strict=True))
        validated = BarostatConfig(config.components, config.couple, taus)
        for name in ("components", "couple", "component_taus"):
            object.__setattr__(self, name, getattr(validated, name))


def _exprel(x, xp):
    """Evaluate (exp(x) - 1) / x at small or zero strain rate."""
    small = xp.abs(x) < 1e-12
    return xp.where(small, 1.0 + x / 2.0 + x * x / 6.0,
                    xp.expm1(x) / xp.where(small, 1.0, x))


def _affine_flow(config, rate, values, dt, source=None):
    """Integrate dX/dt = X @ rate + source in the Cartesian frame."""
    xp = _array_module(values)
    if all(name in NORMAL_COMPONENTS for name in config.components):
        z = xp.diagonal(rate) * dt
        result = values * xp.exp(z)
        if source is not None:
            result += dt * source * _exprel(z, xp)
        return result

    eigvals, basis = xp.linalg.eigh(rate)
    z = eigvals * dt
    evolved = (values @ basis) * xp.exp(z)
    if source is not None:
        evolved += dt * (source @ basis) * _exprel(z, xp)
    result = evolved @ basis.T
    # Components are lab-frame strains. Preserve unaffected columns, including
    # a film's vacuum axis, independently of the eigensolver's null-space basis.
    active = {axis for name in config.components for axis in COMPONENT_AXES[name]}
    inactive = [axis for axis in range(3) if axis not in active]
    if inactive:
        result[:, inactive] = values[:, inactive]
        if source is not None:
            result[:, inactive] += dt * source[:, inactive]
    return result


class _MTKCentroidCellOp(Operator):
    required_extensions = ("ring_polymer", "mttk_barostat")
    reads = ("ring_polymer", "mttk_barostat", "atom.mass", "system.cell")
    modifies = ("atom.position", "system.cell", "ring_polymer")

    def __init__(self, config):
        self.config = config

    def apply(self, state, context, dt):
        piston = state.get_extension("mttk_barostat", required=True)
        ring = _extension(state)
        rate = self.config.rate_tensor(piston.box_p / piston.W)
        centroid = ring.centroid_r()
        moved = _affine_flow(self.config, rate, centroid, dt, ring.centroid_p() / state.local.m[:, None])
        state.box = _affine_flow(self.config, rate, state.box, dt)
        # A common translation changes only mode zero.
        ring.bead_r = ring.bead_r + (moved - centroid)[None, :, :]
        ring.sync_from_beads(state)


class _MTKBeadKickOp(Operator):
    required_properties = (FORCES,)
    required_extensions = ("ring_polymer", "mttk_barostat")
    reads = ("ring_polymer", "mttk_barostat", "system.atom_count")
    modifies = ("atom.momentum", "ring_polymer")

    def __init__(self, force_evaluator, config):
        self.force_evaluator = force_evaluator
        self.config = config

    def apply(self, state, context, dt):
        ring = _extension(state)
        piston = state.get_extension("mttk_barostat", required=True)
        forces = self.force_evaluator.compute(state, context, properties=(FORCES,)).forces
        rates = piston.box_p / piston.W
        rate = self.config.rate_tensor(rates)
        normals = self.config.active_normal_components
        if normals:
            correction = sum(rates[self.config.components.index(name)] for name in normals)
            correction /= len(normals) * state.n_global
            for name in normals:
                rate[COMPONENT_INDICES[name]] += correction

        centroid_p = ring.centroid_p()
        centroid_f = forces.mean(axis=0)
        internal_p = ring.bead_p - centroid_p
        internal_p += dt * (forces - centroid_f) * Constants.e_to_mv2
        new_centroid = _affine_flow(self.config, -rate, centroid_p, dt,
                                    Constants.e_to_mv2 * centroid_f)
        ring.bead_p = new_centroid + internal_p
        ring.sync_from_beads(state)


class _MTKBoxMomentumOp(Operator):
    required_properties = (FORCES, VIRIAL)
    required_extensions = ("ring_polymer", "mttk_barostat")
    reads = ("ring_polymer", "atom.mass", "mttk_barostat", "system.cell", "system.atom_count")
    modifies = ("mttk_barostat.box_p",)

    def __init__(self, force_evaluator, config):
        self.force_evaluator = force_evaluator
        self.config = config

    def apply(self, state, context, dt):
        ring = _extension(state)
        xp = _array_module(ring.bead_r)
        packet = self.force_evaluator.compute(state, context, properties=self.required_properties)
        kinetic, displacement_virial, bead_virial = _stress_virials(state, ring, xp, packet)
        # Use precisely the numerator of the public centroid-virial stress in eV.
        internal = _stress_numerator(kinetic, displacement_virial, bead_virial, ring.P)
        piston = state.get_extension("mttk_barostat", required=True)
        components = self.config.components
        work = piston.static_external_work()
        if work is not None and active_stress_is_static(context, components):
            external = self.config.component_values(external_work_gradient_tensor(work, state.box))
        else:
            volume = state.volume
            external = {name: volume * context.target_stress[name] for name in components}
        drives = self.config.component_values(internal)
        for name in components:
            drives[name] = drives[name] - external[name]
        normals = self.config.active_normal_components
        if normals:
            correction = sum(kinetic[COMPONENT_INDICES[name]] for name in normals)
            correction /= len(normals) * state.n_global
            for name in normals:
                drives[name] += correction
        coupled = self.config.coupled_values(drives)
        piston.box_p += dt * xp.stack([coupled[name] for name in components])


class _PIMDMTKPressureEnsemble(PIMDBase, _MTTKPressureEnsemble):
    """Shared MTK pressure integration and piston binding for ring polymers."""

    @property
    def config(self):
        """Read-only snapshot shared by the MTK operators."""
        return self._config

    barostat = config  # The shared pressure-stage protocol uses this name.

    def __init__(self, force_evaluator, barostat):
        super().__init__(force_evaluator)
        if FORCES not in force_evaluator.properties or VIRIAL not in force_evaluator.properties:
            raise ValueError("PIMD-MTK pressure control requires bead forces and virials")
        self._config = _PIMDBarostatConfig(barostat)
        self.barostat_op = PIMDMTKBarostatOp(self.config)
        self.box_momentum = _MTKBoxMomentumOp(force_evaluator, self.config)

    def _build_op_list(self, kind, thermostat=None):
        particle_bath = [] if thermostat is None else [(thermostat, 0.5)]
        kick = _MTKBeadKickOp(self.force_evaluator, self.config)
        affine = _MTKCentroidCellOp(self.config)
        return [
            (self.barostat_op, 0.5),
            (self.box_momentum, 0.5),
            *particle_bath,
            (kick, 0.5),
            *_free_ring_steps(kind, affine, affine),
            (kick, 0.5),
            *particle_bath,
            (self.box_momentum, 0.5),
            (self.barostat_op, 0.5),
        ]

    def check_constraints(self, constraints):
        if constraints:
            raise ValueError("PIMD-MTK does not support momentum constraints; "
                             "its centroid MTK correction assumes unconstrained momenta")

    def validate_context(self, context):
        super().validate_context(context)
        self.check_constraints(context.constraints)
        self.force_evaluator.validate_properties((FORCES, POTENTIAL_ENERGY, VIRIAL))

    def _check_pressure_frame(self, state, context):
        if any(isinstance(evaluator, CentroidBiasBeadEvaluator)
               for owner in (self, *(op for op, _ in self.op_list))
               for evaluator in component_evaluators(owner)):
            raise ValueError(f"Centroid umbrella sampling requires a fixed cell. "
                             f"{type(self).__name__} changes the cell. Use PIMDNVT.")
        super().check_initial_entry(state, context)
        operators = (PIMDMTKBarostatOp, _MTKCentroidCellOp, _MTKBeadKickOp, _MTKBoxMomentumOp)
        if any(op.config is not self.config for op, _ in self.op_list if isinstance(op, operators)):
            raise ValueError("PIMD-MTK operators must share the ensemble's barostat config")
        self.config.validate_specification(context, defer_custom=True)
        self.config.validate_coupled_targets(context.target_stress)
        self.config.validate(state, context)
        self.barostat_op.check_mass_binding(state, context)

    def check_initializers(self, state, initializers):
        """An empty initializer list requires beads before any piston setup."""
        if not initializers:
            ring = _extension_geometry(state)
            if ring.bead_r is None or ring.bead_p is None:
                raise ValueError(
                    "PIMD-MTK bead arrays are not populated. Append RingPolymerInitializer() "
                    "to sim.initializer or supply both bead_r and bead_p."
                )
            ring._check_state_layout(state)

    def check_initial_entry(self, state, context):
        """Validate ring and pressure bindings before initializers can write momenta."""
        self._check_pressure_frame(state, context)
        piston = state.get_extension("mttk_barostat")
        if piston is not None:
            validate_pressure_binding(piston, context, self.config.components)

    def check_step_entry(self, state, context, *, previous=None):
        self._check_pressure_frame(state, context)
        self._require_consistent_entry(state)
        piston = state.get_extension("mttk_barostat", required=True)
        validate_pressure_binding(piston, context if previous is None else previous,
                                  self.config.components)


class PIMDMTKNPT(_PIMDMTKPressureEnsemble):
    """MTK constant-pressure PIMD with PILE-L and a Nosé–Hoover piston chain.

    The bead evaluator supplies forces, potential energies and virials. A
    built-in BarostatConfig selects normal and shear strains on periodic axes.
    Only the centroids follow the cell deformation. The piston masses are
    W_i = P N k_B T_ref tau_i² in eV ps².
    """

    def __init__(self, force_evaluator, barostat, *, tau_t=0.1, seed=None, kind="exact"):
        super().__init__(force_evaluator, barostat)
        self.thermostat = PILELangevinOp(tau=tau_t, seed=seed)
        self.op_list = self._build_op_list(kind, self.thermostat)

    def get_conserved_energy(self, state, context):
        """PILE exchanges heat without tracking accumulated bath energy."""
        return None


class PIMDMTKNPH(_PIMDMTKPressureEnsemble):
    """MTK pressure control with a Nosé–Hoover piston chain and freely evolving beads.

    Supply forces, potential energies and virials through a bead evaluator.
    The target temperature sets the ring spring frequencies and piston bath.
    Select the free-ring propagator with kind="exact" or kind="cayley".
    """

    def __init__(self, force_evaluator, barostat, *, kind="exact"):
        super().__init__(force_evaluator, barostat)
        self.op_list = self._build_op_list(kind)

    def get_conserved_energy(self, state, context):
        """Return the extended enthalpy in eV for static temperature and controlled stress."""
        if (not context.target_temp_is_static
                or not active_stress_is_static(context, self.barostat.components)):
            return None
        self.check_step_entry(state, context)
        return float(sum(self._enthalpy_terms(state, context)))

    def _enthalpy_terms(self, state, context):
        """Return ring, piston kinetic, chain and reference-work terms in eV."""
        ring = _extension(state)
        piston = state.get_extension("mttk_barostat", required=True)
        kT = Constants.kB * context.target_temp
        xp = _array_module(piston.box_p)
        ring_energy = self.get_ring_polymer_hamiltonian(state, context) / ring.P
        piston_kinetic = xp.sum(piston.box_p**2 / piston.W) / 2
        chain_energy = (
            xp.sum(piston.p_xi**2 / piston.R) / 2
            + piston.pressure_dof * kT * piston.xi[0]
            + kT * xp.sum(piston.xi[1:])
        )
        external_work = external_work_energy(piston.static_external_work(), state.box)
        return ring_energy, piston_kinetic, chain_energy, external_work
