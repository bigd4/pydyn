"""Static centroid bias composition for fixed-cell ring-polymer dynamics."""

import math
from collections.abc import Mapping
from functools import partial

import numpy as np

from ..dynamics.pimd.beadforce import BeadForceEvaluator, BeadForcePacket
from ..dynamics.pimd.ringpolymer import _array_module
from ..forces.cache import copy_key, exact_equal


def centroid_of(bead_r):
    """Average continuous (unwrapped) bead coordinates for each atom."""
    return _array_module(bead_r).mean(bead_r, axis=0)


class HarmonicUmbrella:
    """Cartesian harmonic well with a center in Å and k in eV/Å²."""

    def __init__(self, k, center=0.0):
        self._k = float(k)
        if not math.isfinite(self._k) or self._k < 0.0:
            raise ValueError("k must be finite and nonnegative")
        self._center = np.array(_to_host(center), dtype=np.float64, copy=True)
        if not np.isfinite(self._center).all():
            raise ValueError("the umbrella center must be finite")

    def checkpoint_identity(self):
        return {"k": self._k, "center": self._center.copy()}

    def evaluate(self, positions, cell=None, side_array=None, *, pbc=None):
        xp = _array_module(positions)
        displacement = positions - xp.asarray(self._center)
        forces = -self._k * displacement
        return {
            "energy": 0.5 * self._k * xp.sum(displacement**2),
            "forces": forces,
            "virial": positions.T @ forces,
        }


def _to_host(value):
    return value.get() if _array_module(value) is not np else value


def _periodic_axes(pbc):
    if pbc is None:
        return None
    flags = np.asarray(_to_host(pbc), dtype=bool)
    if flags.shape != (3,):
        raise ValueError("pbc must contain three periodic-axis flags")
    return tuple(map(bool, flags))


def _scalar(value, name, reference, check_finite):
    xp = _array_module(value)
    if xp is not np and (_array_module(reference) is not xp or value.device != reference.device):
        raise ValueError(f"bias {name} must be on the same device as the beads")
    array = xp.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in "fiu":
        raise ValueError(f"bias {name} must be a real scalar")
    result = float(array)
    if check_finite and not math.isfinite(result):
        raise ValueError(f"non-finite bias {name}")
    return result


def _checkpoint_identity(component):
    from .._driver_checkpoint import typename

    declared = ("checkpoint_identity" in vars(type(component))
                or "checkpoint_identity" in getattr(component, "__dict__", {}))
    if declared:
        describe = getattr(component, "checkpoint_identity")
        if callable(describe):
            return {"type": typename(component), "parameters": describe()}
    raise TypeError(f"{typename(component)} requires checkpoint_identity()")


def _pairs_identity(provider):
    if provider is None:
        return None
    if type(provider) is partial and getattr(provider.func, "__module__", None) == (
        __package__ + ".colvars"
    ):
        from .colvars import centroid_pairs

        if provider.func is centroid_pairs and not provider.args and set(provider.keywords) == {"cutoff"}:
            return {"type": f"{__package__}.colvars.centroid_pairs",
                    "cutoff": provider.keywords["cutoff"]}
    return _checkpoint_identity(provider)


class CentroidBiasBeadEvaluator:
    """Add one static bias to a physical bead evaluator.

    The bias is evaluated once per nonempty request. A bias implements
    ``evaluate(positions, cell, side_array, *, pbc)`` with read-only inputs and
    returns a mapping with scalar ``energy``, optional scalar ``cv``, and
    ``forces`` and ``virial`` for the requested bead properties. Array outputs
    use the bead backend and FP64. An optional ``pairs_provider(positions,
    cell, *, pbc)`` supplies neighbors of the centroid on every evaluation.

    The ring term P * V makes the bias force on each bead -grad(V). The merged
    packet owns its arrays. Observers can read the evaluated scalars without
    requesting any forces. Use a separate evaluator for each trajectory.
    """

    def __init__(self, evaluator: BeadForceEvaluator, bias, *, pairs_provider=None):
        if not isinstance(evaluator, BeadForceEvaluator):
            raise TypeError("centroid bias requires a physical BeadForceEvaluator")
        self._evaluator = evaluator
        self._bias = bias
        self._pairs_provider = pairs_provider
        self._last = None

    def _scope_components(self):
        return (self._evaluator, self._bias, self._pairs_provider)

    def checkpoint_identity(self):
        from ..forces.checkpoint import evaluator_identity

        return {
            "physical": evaluator_identity(self._evaluator),
            "bias": _checkpoint_identity(self._bias),
            "pairs": _pairs_identity(self._pairs_provider),
        }

    def state_dict(self, state, conditions):
        """Copy the evaluated observables at the completed geometrical frame."""
        return {"observables": self.last_evaluation(state)}

    def load_state_dict(self, payload, state, conditions):
        """Rebind saved observables after the owning ring polymer is restored."""
        values = payload["observables"]
        if set(values) != {"PE", "U_bias", "CV"} or values["U_bias"] is None:
            raise ValueError("Invalid centroid umbrella checkpoint observables")
        if any(value is not None and (type(value) is not float or not math.isfinite(value))
               for value in values.values()):
            raise ValueError("Invalid centroid umbrella checkpoint scalar")
        ring = state.get_extension("ring_polymer", required=True)
        self._last = (
            state, ring.bead_r.copy(), copy_key(state.box), _periodic_axes(state.pbc),
            values["PE"], values["U_bias"], values["CV"],
        )

    @property
    def properties(self):
        return self._evaluator.properties

    def validate_properties(self, properties=None):
        self._evaluator.validate_properties(properties)

    def validate_neighbor_binding(self, properties, *, state=None):
        self._evaluator.validate_neighbor_binding(properties, state=state)

    def invalidate(self, fields=None, *, state=None, context=None):
        self._last = None
        self._evaluator.invalidate(fields, state=state, context=context)

    def compute(self, state, context=None, properties=None):
        """Merge the physical evaluator's configured property superset."""
        self._last = None
        return self._merge(state, self._evaluator.compute(state, context, properties))

    def evaluate(self, state, context=None, properties=None):
        """Merge exactly the requested physical properties."""
        self._last = None
        return self._merge(state, self._evaluator.evaluate(state, context, properties))

    def _merge_array(self, physical, bias, shape, name, bead_r, xp):
        if _array_module(bias) is not xp:
            raise ValueError(f"bias {name} must use the bead array backend")
        array = xp.asarray(bias)
        BeadForceEvaluator._check_shape(array, shape, f"bias {name}", getattr(bead_r, "device", None))
        total = physical + array
        if self._evaluator.check_finite and not bool(xp.isfinite(total).all()):
            raise ValueError(f"non-finite merged {name}")
        return total

    def _merge(self, state, packet):
        if not packet.available:
            return packet

        bead_r = state.get_extension("ring_polymer", required=True).bead_r
        xp = _array_module(bead_r)
        pbc = _periodic_axes(state.pbc)
        centroid = centroid_of(bead_r)
        pairs = None
        if self._pairs_provider is not None:
            pairs = self._pairs_provider(centroid, state.box, pbc=pbc)
        result = self._bias.evaluate(centroid, state.box, pairs, pbc=pbc)
        if not isinstance(result, Mapping):
            raise TypeError("a centroid bias must return a mapping")
        check_finite = self._evaluator.check_finite
        bias_energy = _scalar(result["energy"], "energy", bead_r, check_finite)
        cv = result.get("cv")
        if cv is not None:
            cv = _scalar(cv, "CV", bead_r, check_finite)

        forces = virial = energy = physical = pe = None
        if packet.forces is not None:
            forces = self._merge_array(packet.forces, result["forces"], (packet.N, 3),
                                       "forces", bead_r, xp)
        if packet.virial is not None:
            virial = self._merge_array(packet.virial, result["virial"], (3, 3), "virial", bead_r, xp)
        if packet.energy is not None:
            physical = packet.energy.copy()
            pe = physical.mean()
            energy = physical + bias_energy
            if check_finite and not bool(xp.isfinite(energy).all()):
                raise ValueError("non-finite merged energy")

        merged = BeadForcePacket(
            forces, energy, virial, packet.available, packet.P, packet.N,
            physical_energy=physical, bias_energy=bias_energy, cv=cv,
        )
        self._last = state, bead_r.copy(), copy_key(state.box), pbc, pe, bias_energy, cv
        return merged

    def last_evaluation(self, state):
        """Return PE and U_bias in eV and the CV at the last evaluated frame."""
        if self._last is None:
            raise ValueError("no current centroid bias evaluation")
        owner, bead_r, cell, pbc, pe, energy, cv = self._last
        ring = state.get_extension("ring_polymer")
        if (state is not owner or ring is None or not exact_equal(bead_r, ring.bead_r)
                or not exact_equal(cell, state.box) or pbc != _periodic_axes(state.pbc)):
            raise ValueError("the centroid bias evaluation is stale for the current frame")
        return {"PE": None if pe is None else float(pe), "U_bias": energy, "CV": cv}
