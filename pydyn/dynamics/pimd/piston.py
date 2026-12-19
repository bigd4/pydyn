"""Reference-temperature inertia for an MTK ring-polymer piston."""

import cupy as cp

from ..._validation import _validate_positive_real
from ...constants import Constants
from ..ensembles.barostat import validate_mtk_cell
from ..ensembles.nhc import MTTKNPTBarostatOp
from .estimators import _has_positive_volume
from .operators import _extension_geometry
from .ringpolymer import validate_bead_count


class PIMDMTKBarostatOp(MTTKNPTBarostatOp):
    """Thermostat the cell momenta with bead-expanded piston inertia."""

    ring_piston = True

    def extend_state(self, state, context):
        # Initializers have finished; a P-only placeholder must now be a populated ring.
        _extension_geometry(state)._check_state_layout(state)
        self.check_mass_binding(state, context)
        if not state.has_extension("mttk_barostat"):
            validate_mtk_cell(state.box)
        super().extend_state(state, context)

    def _piston_mass(self, state, reference_temp, component_taus):
        ring = _extension_geometry(state)
        temperature = reference_temp if ring.T_ref is None else ring.T_ref
        binding = (validate_bead_count(ring.P), state.n_global, float(temperature))
        return self._masses(binding, component_taus), binding

    @staticmethod
    def _masses(binding, component_taus):
        beads, atoms, temperature = binding
        return (beads * atoms) * (Constants.kB * temperature) * component_taus**2

    def check_piston_layout(self, piston):
        super().check_piston_layout(piston)
        if piston.reference_target_stress is not None and (
            piston.reference_volume is None or not _has_positive_volume(piston.reference_volume)
        ):
            raise ValueError("PIMD-MTK requires a finite positive reference cell volume")
        expected = self._masses(piston.ring_inertia, cp.asarray(self.config.component_taus))
        if not bool(cp.array_equal(piston.W, expected)):
            raise ValueError("PIMD piston mass differs from its bound reference inertia")

    def check_mass_binding(self, state, context):
        """Validate a fresh reference or the ring identity of an existing piston."""
        ring = _extension_geometry(state)
        beads = validate_bead_count(ring.P)
        piston = state.get_extension("mttk_barostat")
        if piston is None:
            reference = getattr(context, "reference_target_temp", None)
            _validate_positive_real(
                context.target_temp if reference is None else reference, "piston reference temperature"
            )
            return
        self._check_piston_metadata(piston)
        bound_beads, bound_atoms, bound_temperature = piston.ring_inertia
        if (beads != bound_beads or state.n_global != bound_atoms
                or (ring.T_ref is not None and ring.T_ref != bound_temperature)):
            raise ValueError("PIMD piston inertia differs from the ring; start with a fresh piston")
