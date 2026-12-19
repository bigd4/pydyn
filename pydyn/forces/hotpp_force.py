from __future__ import annotations

import hashlib
from io import BytesIO
import operator
from pathlib import Path
import sys

import cupy as cp
import numpy as np
import torch

from .._state_fields import model_atoms
from .ml import TorchMLForceModel
from .checkpoint import eager_model_fingerprint, neighbor_identity
from .cache import GEOMETRY_FIELDS, InputSnapshot, neighbor_parameter_key
from ._validation import validate_neighbor_coverage, validate_neighbor_packet
from .properties import (
    FORCES,
    MAGNETIC_ENERGY,
    MAGNETIC_FORCES,
    POTENTIAL_ENERGY,
    SPIN_TORQUES,
    VIRIAL,
)


def _hotpp_coverage(neighbors, cutoff, *, state=None):
    if neighbors is not None and getattr(neighbors, "list_type", None) != "full":
        raise ValueError("HotPP requires a full directed neighbor list")
    return validate_neighbor_coverage(neighbors, cutoff, consumer="HotPP", state=state)


def _hotpp_neighbors(provider, state):
    """Return directed edges at the physical radius, preserving order and images."""
    from ..neighbors import SmallCellNeighborList, VerletCudaNeighborList
    from ..neighbors.shared import NeighborView

    radius = provider.validate_neighbor_binding()
    neighbors = provider.neighbor_list
    cutoff = provider.cutoff
    if type(neighbors) is VerletCudaNeighborList and radius > cutoff:
        # Apply the model cutoff in the original FP64 candidate filtering pass.
        packet = neighbors.find_neighbor(state, cutoff=cutoff)
        radius = cutoff
    else:
        packet = neighbors.find_neighbor(state)
    # Check unknown packets before indexing or filtering, including each bead's
    # local indices before the batch adds inter-graph offsets.
    # The legacy CUDA wrapper already filters in FP32. A second FP64 pass at
    # the same radius could change that boundary. Don't load its optional .so.
    cuda_list = getattr(sys.modules.get("pydyn.neighbors.cuda_neighbor"), "CudaNeighborList", None)
    internal = type(neighbors) in (NeighborView, SmallCellNeighborList, VerletCudaNeighborList, cuda_list)
    packet = validate_neighbor_packet(
        packet, state, consumer="HotPP", checked_internal=internal, allow_fp32_offsets=True)
    if internal and radius == cutoff:
        return packet
    i, j, offsets = packet
    if not i.size:
        return packet
    atoms, _ = model_atoms(state)
    r = cp.asarray(atoms.r, dtype=cp.float64)
    displacement = r[j] - r[i] + offsets
    selected = cp.flatnonzero(cp.sum(displacement * displacement, axis=1) < cutoff * cutoff)
    return i[selected], j[selected], offsets[selected]


class MiaoForceModel(TorchMLForceModel):
    """Ordinary HotPP TorchScript adapter with optional multi-graph bead inference."""

    _bead_batch_size = 1
    _bead_batch_max_edges = None

    def neighbor_request(self):
        from pydyn.neighbors import NeighborRequest
        return NeighborRequest(self.cutoff, "full")

    def validate_neighbor_binding(self, properties=(), *, state=None):
        # A custom input builder may supply its own graph or need no neighbors.
        if (self.neighbor_list is None and
                getattr(self.build_input, "__func__", None) is not _MIAO_SCALAR_METHODS["build_input"]):
            return None
        return _hotpp_coverage(self.neighbor_list, self.cutoff, state=state)

    property_map = {
        POTENTIAL_ENERGY: "energy",
        FORCES: FORCES,
        VIRIAL: VIRIAL,
        SPIN_TORQUES: SPIN_TORQUES,
        MAGNETIC_FORCES: "magnetic_forces",
        MAGNETIC_ENERGY: "energy",
    }

    def __init__(
        self,
        neighbor_list,
        model_file: str = "model.pt",
        spin: bool = False,
        *,
        bead_batch_size: int = 1,
        bead_batch_max_edges: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self._bead_batch_size = self._positive_limit(bead_batch_size, "bead_batch_size")
        if bead_batch_max_edges is not None:
            self._bead_batch_max_edges = self._positive_limit(bead_batch_max_edges, "bead_batch_max_edges")
            if self.bead_batch_size == 1:
                raise ValueError("bead_batch_max_edges requires bead_batch_size > 1")
        if self.bead_batch_size > 1 and spin:
            raise ValueError("HotPP bead batching requires a non-spin model")
        if getattr(neighbor_list, "list_type", "full") != "full":
            raise ValueError("HotPP requires a full directed neighbor list")
        if type(self).load_torchscript_model is TorchMLForceModel.load_torchscript_model:
            artifact = Path(model_file).read_bytes()
            self._checkpoint_model_sha256 = hashlib.sha256(artifact).hexdigest()
            self.model = self.load_torchscript_model(BytesIO(artifact))
        else:
            self.model = self.load_torchscript_model(model_file)
        if self.bead_batch_size > 1:
            from ._hotpp_batch import check_hotpp_species_indexing
            check_hotpp_species_indexing(self.model)
        self.cutoff = float(self.model.cutoff.detach().cpu().numpy())
        self.spin = spin
        self.neighbor_list = neighbor_list
        self.implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
        if self.spin:
            self.implemented_properties.extend(
                [SPIN_TORQUES, MAGNETIC_FORCES, MAGNETIC_ENERGY]
            )

    def checkpoint_identity(self):
        return {"artifact_sha256": self._checkpoint_model_sha256, "spin": self.spin,
                "cutoff": self.cutoff, "bead_batch_size": self.bead_batch_size,
                "bead_batch_max_edges": self.bead_batch_max_edges,
                "neighbors": neighbor_identity(self.neighbor_list)}

    @staticmethod
    def _positive_limit(value, name):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a positive integer")
        try:
            value = operator.index(value)
        except TypeError as exc:
            raise ValueError(f"{name} must be a positive integer") from exc
        if value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return value

    @property
    def bead_batch_size(self):
        """Maximum number of independent beads per model forward."""
        return self._bead_batch_size

    @property
    def bead_batch_max_edges(self):
        """Optional maximum number of directed image edges per model forward."""
        return self._bead_batch_max_edges

    def _check_bead_edge_count(self, count, bead_index):
        limit = self.bead_batch_max_edges
        if limit is not None and count > limit:
            label = "graph" if bead_index is None else f"bead {bead_index}"
            raise ValueError(f"HotPP {label} has {count} edges, exceeding bead_batch_max_edges={limit}")

    def supports_bead_batch(self, bead_count, properties):
        """Select the native multi-graph path only for the ordinary non-spin adapter."""
        if getattr(self.compute_batch, "__func__", None) is not _MIAO_BATCH_METHOD:
            # An explicitly supplied batch implementation owns its own capability.
            return True
        return (bead_count > 1 and self.bead_batch_size > 1 and not self.spin
                and type(self) is MiaoForceModel
                and all(prop in (POTENTIAL_ENERGY, FORCES, VIRIAL) for prop in properties)
                and getattr(self, "compute_fresh", None) is None
                and all(getattr(getattr(self, name), "__func__", None) is original
                        for name, original in _MIAO_SCALAR_METHODS.items()))

    def compute_batch(self, states, context, *, properties):
        """Return fresh, input-ordered energy, forces and virial for ring-polymer beads."""
        if not states or self.bead_batch_size == 1 or self.spin:
            raise ValueError("HotPP compute_batch requires an enabled non-spin adapter and at least one bead")
        from ._hotpp_batch import evaluate_beads
        return evaluate_beads(self, states, properties)

    def map_properties(self, properties):
        model_properties = super().map_properties(properties)
        if any(
            prop in properties
            for prop in (FORCES, VIRIAL, SPIN_TORQUES, MAGNETIC_FORCES)
        ):
            if "energy" not in model_properties:
                model_properties.insert(0, "energy")
        return model_properties

    cache_context_fields = frozenset()

    @property
    def cache_state_fields(self):
        return GEOMETRY_FIELDS | ({"spin.spins"} if self.spin else set())

    def cache_parameter_key(self):
        key = (self.spin, self.cutoff, id(self.model), neighbor_parameter_key(self.neighbor_list))
        if self.bead_batch_size > 1:
            key += (self.bead_batch_size, self.bead_batch_max_edges)
        return key

    def build_input(self, state, context, properties):
        idx_i, idx_j, offset = _hotpp_neighbors(self, state)
        if self.bead_batch_max_edges is not None:
            self._check_bead_edge_count(idx_i.size, getattr(state, "bead_index", None))
        atoms, n = model_atoms(state)
        data = {
            "atomic_number": self.cupy_to_torch(atoms.atomic_number),
            "idx_i": self.cupy_to_torch(idx_i),
            "idx_j": self.cupy_to_torch(idx_j),
            "coordinate": self.cupy_to_model_tensor(atoms.r),
            "n_atoms": torch.tensor([n], dtype=torch.long, device="cuda"),
            "offset": self.cupy_to_model_tensor(offset),
            "cell": self.cupy_to_model_tensor(state.box).view(1, 3, 3),
            "scaling": torch.eye(3, dtype=torch.float32, device="cuda").view(1, 3, 3),
            "batch": torch.zeros(n, dtype=torch.long, device="cuda"),
            "volume": torch.tensor(
                [state.volume.item()], dtype=torch.float32, device="cuda"
            ),
        }
        if self.spin:
            spin = state.get_extension("spin", required=True)
            data["spin"] = self.cupy_to_model_tensor(spin.spins)
        return data

    def run_model(self, inputs, model_properties):
        if self.spin:
            # Directional and geometry derivatives can specialize shared spin
            # features without the radial gradient needed by magnetic_forces.
            # Use one unoptimized execution path for a spin model's requests.
            with torch.jit.optimized_execution(False):
                return self.model(inputs, model_properties, create_graph=False)
        return self.model(inputs, model_properties, create_graph=False)

    def update_results(self, outputs, properties, state, context):
        if "energy_p" in outputs:
            energy = self.torch_to_result_array(outputs["energy_p"][0])
            self.results[POTENTIAL_ENERGY] = energy
            if self.spin:
                self.results[MAGNETIC_ENERGY] = energy
        if FORCES in properties:
            self.results[FORCES] = self.torch_to_result_array(outputs["forces_p"])
        if VIRIAL in properties:
            # stress = self.torch_to_result_array(outputs["stress_p"][0])
            # self.results["virial"] = -state.volume * stress
            self.results[VIRIAL] = self.torch_to_result_array(outputs["virial_p"][0])
        if SPIN_TORQUES in properties:
            self.results[SPIN_TORQUES] = self.torch_to_result_array(
                outputs["spin_torques_p"]
            )
        if MAGNETIC_FORCES in properties:
            self.results[MAGNETIC_FORCES] = self.torch_to_result_array(
                outputs["magnetic_forces_p"]
            )


_MIAO_BATCH_METHOD = MiaoForceModel.compute_batch
_MIAO_SCALAR_METHODS = {name: getattr(MiaoForceModel, name) for name in
                        ("compute", "begin_compute", "need_compute", "resolve_properties",
                         "build_input", "update_results")}


class OptimizedMiaoForceModel(TorchMLForceModel):
    """PyDyn adapter for HotPP's opt-in compiled CUDA Graph runtime.

    The model must be an eager, frozen ordinary MiaoNet (or a trusted file
    produced by ``torch.save(model)``), not the legacy frozen TorchScript
    archive. Runtime properties are fixed at construction because CUDA Graph
    capture cannot change output/gradient structure between MD steps.
    """

    def neighbor_request(self):
        from pydyn.neighbors import NeighborRequest
        return NeighborRequest(self.cutoff, "full")

    def validate_neighbor_binding(self, properties=(), *, state=None):
        return _hotpp_coverage(self.neighbor_list, self.cutoff, state=state)

    property_map = MiaoForceModel.property_map
    geometry_only = True
    cache_state_fields = GEOMETRY_FIELDS
    cache_context_fields = frozenset()
    publish_fresh_cache = False

    def __init__(
        self,
        neighbor_list,
        model=None,
        *,
        model_file=None,
        runtime_properties=(POTENTIAL_ENERGY, FORCES),
        compile_model=True,
        flatten=True,
        capacity_multiple=256,
        capacity_factor=1.2,
        fuse_radial=False,
        publish_fresh_cache=False,
    ) -> None:
        super().__init__()
        if (model is None) == (model_file is None):
            raise ValueError("Provide exactly one of model or model_file")
        if getattr(neighbor_list, "list_type", "full") != "full":
            raise ValueError("HotPP requires a full directed neighbor list")
        self._checkpoint_model_sha256 = None
        if model_file is not None:
            artifact = Path(model_file).read_bytes()
            self._checkpoint_model_sha256 = hashlib.sha256(artifact).hexdigest()
            model = torch.load(BytesIO(artifact), map_location="cuda", weights_only=False)
        if isinstance(model, torch.jit.ScriptModule):
            raise TypeError(
                "OptimizedMiaoForceModel needs an eager HotPP model; use "
                "MiaoForceModel for a frozen TorchScript model.pt"
            )
        model = model.cuda().eval().requires_grad_(False)
        model_properties = [self.property_map.get(p, p) for p in runtime_properties]
        allowed = {POTENTIAL_ENERGY, FORCES, VIRIAL}
        if not runtime_properties or set(runtime_properties) - allowed:
            raise ValueError(
                "runtime_properties must be a nonempty subset of "
                "potential_energy, forces and virial"
            )
        if len(set(runtime_properties)) != len(runtime_properties):
            raise ValueError("runtime_properties must not contain duplicates")
        if any(p in runtime_properties for p in (FORCES, VIRIAL)):
            if POTENTIAL_ENERGY not in runtime_properties:
                runtime_properties = (POTENTIAL_ENERGY, *runtime_properties)
                model_properties = ["energy", *model_properties]

        self.publish_fresh_cache = bool(publish_fresh_cache)
        self.runtime_properties = tuple(runtime_properties)
        self.implemented_properties = list(self.runtime_properties)
        self.neighbor_list = neighbor_list
        self.cutoff = float(model.cutoff)
        if neighbor_list is not None:
            self.validate_neighbor_binding()
        self.runtime = self._prepare_inference(
            model,
            compile_model=compile_model,
            flatten=flatten,
            properties=model_properties,
            capacity_multiple=capacity_multiple,
            capacity_factor=capacity_factor,
            static_input_keys=("atomic_number", "n_atoms", "batch", "scaling"),
            staged_inputs=True,
            **({"fuse_radial": True} if fuse_radial else {}),
        )
        self.model = model
        self.state = None
        self._static_inputs = None
        self._static_numbers = None
        self.evaluation_count = 0
        self._checkpoint_inference_options = {
            "compile_model": bool(compile_model), "flatten": bool(flatten),
            "capacity_multiple": capacity_multiple, "capacity_factor": capacity_factor,
            "fuse_radial": bool(fuse_radial),
        }
        self.physical_id = (
            "hotpp:optimized-v1:"
            f"properties={','.join(model_properties)}:"
            f"compile={bool(compile_model)}:flatten={bool(flatten)}:"
            f"radial={bool(fuse_radial)}"
        )

    @staticmethod
    def _prepare_inference(model, **options):
        """Keep the default HotPP path independent of validation-only backends."""
        from hotpp.inference import PreparedInference

        return PreparedInference(model, **options)

    def checkpoint_identity(self):
        weights = (eager_model_fingerprint(self.model) if self._checkpoint_model_sha256 is None
                   else {"artifact_sha256": self._checkpoint_model_sha256})
        return {"weights": weights, "cutoff": self.cutoff,
                "runtime_properties": self.runtime_properties,
                "neighbors": neighbor_identity(self.neighbor_list),
                **self._checkpoint_inference_options}

    def _validate_state(self, state):
        atoms, n = model_atoms(state)
        if n < 1 or atoms.r.shape != (n, 3) or state.box.shape != (3, 3):
            raise ValueError("Expected nonempty (N,3) positions and row-vector (3,3) cell")
        current_device = torch.cuda.current_device()
        for value in (atoms.r, state.box, atoms.atomic_number):
            if not isinstance(value, cp.ndarray) or value.device.id != current_device:
                raise ValueError("PyDyn state and HotPP model must share one CUDA device")
        if atoms.atomic_number.shape != (n,):
            raise ValueError("Atomic numbers must have shape (N,)")
        if atoms.r.dtype != cp.float64 or state.box.dtype != cp.float64:
            raise ValueError("Optimized HotPP requires PyDyn FP64 geometry storage")
        if atoms.atomic_number.dtype.kind not in "iu":
            raise ValueError("Atomic numbers must have an integer dtype")
        invalid = (~cp.isfinite(atoms.r).all()) | (~cp.isfinite(state.box).all())
        if bool(invalid):
            raise ValueError("Geometry must be finite")

    def need_compute(self, state, context, properties):
        self._validate_properties(properties)
        return not (self.cache_matches(state, context)
                    and all(p in self.results for p in properties))

    def cache_parameter_key(self):
        return (id(self.model), id(self.runtime), self.cutoff,
                neighbor_parameter_key(self.neighbor_list), self.runtime_properties)

    def _validate_properties(self, properties):
        if set(properties) - set(self.runtime_properties):
            raise ValueError(
                "Requested properties were not captured; construct a provider with "
                f"runtime_properties including {properties}"
            )

    def _build_static_inputs(self, state):
        atoms, n = model_atoms(state)
        return {
            "atomic_number": self.cupy_to_torch(
                atoms.atomic_number, dtype=torch.int64
            ),
            "n_atoms": torch.tensor([n], dtype=torch.long, device="cuda"),
            "batch": torch.zeros(n, dtype=torch.long, device="cuda"),
            "scaling": torch.eye(
                3, dtype=self.model_dtype, device="cuda"
            ).view(1, 3, 3),
        }

    def _build_input(self, state):
        idx_i, idx_j, offset = _hotpp_neighbors(self, state)
        atoms, _ = model_atoms(state)
        types_changed = (
            self._static_numbers is None
            or not bool(cp.array_equal(atoms.atomic_number, self._static_numbers))
        )
        if self._static_inputs is None or types_changed:
            self._static_inputs = self._build_static_inputs(state)
            self._static_numbers = atoms.atomic_number.copy()
            if self.runtime.graph is not None:
                self.runtime.graph = None
                self.runtime.key = None
                self.runtime.capacity = 0
        return {
            **self._static_inputs,
            # Staged HotPP inputs cast directly into persistent graph buffers;
            # DLPack views avoid transient int64/float32 allocations here.
            "idx_i": self.cupy_to_torch(idx_i),
            "idx_j": self.cupy_to_torch(idx_j),
            "coordinate": self.cupy_to_torch(atoms.r),
            "offset": self.cupy_to_torch(offset),
        }

    def compute(self, state, context, properties=None):
        properties = self.resolve_properties(properties)
        if not self.need_compute(state, context, properties):
            return
        self._evaluate(state, publish_snapshot=True)

    def compute_fresh(self, state, context, properties=None):
        """Evaluate caller-updated geometry, optionally publishing an exact cache.

        With publish_fresh_cache=True, validated runtime outputs also become
        available to ordinary reads through an exact geometry snapshot.
        """
        self._validate_properties(self.resolve_properties(properties))
        self._evaluate(state, publish_snapshot=self.publish_fresh_cache)

    def _evaluate(self, state, *, publish_snapshot):
        self.state, self.results = None, {}
        self._validate_state(state)
        inputs = self._build_input(state)
        outputs = self.runtime(inputs)
        results = {}
        if POTENTIAL_ENERGY in self.runtime_properties:
            results[POTENTIAL_ENERGY] = self.torch_to_result_array(
                outputs["energy_p"][0]
            )
        if FORCES in self.runtime_properties:
            results[FORCES] = self.torch_to_result_array(outputs["forces_p"])
        if VIRIAL in self.runtime_properties:
            results[VIRIAL] = self.torch_to_result_array(outputs["virial_p"][0])
        if publish_snapshot:
            if any(not bool(cp.isfinite(value).all()) for value in results.values()):
                raise ValueError("HotPP returned nonfinite outputs")
            self.state = InputSnapshot(state, None, self.cache_state_fields,
                                       self.cache_context_fields, self.cache_parameter_key())
        self.results = results
        self.evaluation_count += 1
