from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cupy as cp
import torch

from .ml import TorchMLForceModel
from .properties import (
    FORCES,
    MAGNETIC_ENERGY,
    MAGNETIC_FORCES,
    POTENTIAL_ENERGY,
    SPIN_TORQUES,
    VIRIAL,
)


class MiaoForceModel(TorchMLForceModel):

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
        **kwargs,
    ) -> None:
        super().__init__()
        if getattr(neighbor_list, "list_type", "full") != "full":
            raise ValueError("HotPP requires a full directed neighbor list")
        self.model = self.load_torchscript_model(model_file)
        self.cutoff = float(self.model.cutoff.detach().cpu().numpy())
        self.spin = spin
        self.neighbor_list = neighbor_list
        self.implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
        if self.spin:
            self.implemented_properties.extend(
                [SPIN_TORQUES, MAGNETIC_FORCES, MAGNETIC_ENERGY]
            )

    def map_properties(self, properties):
        model_properties = super().map_properties(properties)
        if any(
            prop in properties
            for prop in (FORCES, VIRIAL, SPIN_TORQUES, MAGNETIC_FORCES)
        ):
            if "energy" not in model_properties:
                model_properties.insert(0, "energy")
        return model_properties

    def cache_inputs_same(self, state, cached_state):
        """Compare only state fields passed to the HOTPP model."""
        if cached_state is None or state.N != cached_state.N:
            return False
        if not self._optional_array_equal(
            state.atomic_number, cached_state.atomic_number
        ):
            return False
        if not self._optional_array_equal(state.pbc, cached_state.pbc):
            return False
        if not bool(cp.array_equal(state.r, cached_state.r)):
            return False
        if not bool(cp.array_equal(state.box, cached_state.box)):
            return False
        if not self.spin:
            return True

        spin = state.get_extension("spin", required=True)
        cached_spin = cached_state.get_extension("spin", required=True)
        return bool(cp.array_equal(spin.spins, cached_spin.spins))

    @staticmethod
    def _optional_array_equal(left, right):
        if left is None or right is None:
            return left is right
        return bool(cp.array_equal(left, right))

    def build_input(self, state, context, properties):
        if getattr(self.neighbor_list, "list_type", "full") != "full":
            raise ValueError("HotPP requires a full directed neighbor list")
        idx_i, idx_j, offset = self.neighbor_list.find_neighbor(state)
        data = {
            "atomic_number": self.cupy_to_torch(state.atomic_number),
            "idx_i": self.cupy_to_torch(idx_i),
            "idx_j": self.cupy_to_torch(idx_j),
            "coordinate": self.cupy_to_model_tensor(state.r),
            "n_atoms": torch.tensor([state.N], dtype=torch.long, device="cuda"),
            "offset": self.cupy_to_model_tensor(offset),
            "cell": self.cupy_to_model_tensor(state.box).view(1, 3, 3),
            "scaling": torch.eye(3, dtype=torch.float32, device="cuda").view(1, 3, 3),
            "batch": torch.zeros(state.N, dtype=torch.long, device="cuda"),
            "volume": torch.tensor(
                [state.volume.item()], dtype=torch.float32, device="cuda"
            ),
        }
        if self.spin:
            spin = state.get_extension("spin", required=True)
            data["spin"] = self.cupy_to_model_tensor(spin.spins)
        return data

    def run_model(self, inputs, model_properties):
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


@dataclass
class _HotPPGeometrySnapshot:
    r: cp.ndarray
    box: cp.ndarray
    atomic_number: cp.ndarray
    pbc: cp.ndarray


class OptimizedMiaoForceModel(TorchMLForceModel):
    """PyDyn adapter for HotPP's opt-in compiled CUDA Graph runtime.

    The model must be an eager, frozen ordinary MiaoNet (or a trusted file
    produced by ``torch.save(model)``), not the legacy frozen TorchScript
    archive. Runtime properties are fixed at construction because CUDA Graph
    capture cannot change output/gradient structure between MD steps.
    """

    property_map = MiaoForceModel.property_map
    geometry_only = True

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
    ) -> None:
        super().__init__()
        if (model is None) == (model_file is None):
            raise ValueError("Provide exactly one of model or model_file")
        if getattr(neighbor_list, "list_type", "full") != "full":
            raise ValueError("HotPP requires a full directed neighbor list")
        if model_file is not None:
            model = torch.load(
                str(Path(model_file)), map_location="cuda", weights_only=False
            )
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

        from hotpp.inference import PreparedInference

        self.runtime_properties = tuple(runtime_properties)
        self.implemented_properties = list(self.runtime_properties)
        self.neighbor_list = neighbor_list
        self.cutoff = float(model.cutoff)
        neighbor_cutoff = getattr(
            neighbor_list, "cutoff", getattr(neighbor_list, "rc", None)
        )
        if neighbor_cutoff is not None and abs(float(neighbor_cutoff) - self.cutoff) > 1e-7:
            raise ValueError(
                f"Neighbor physical cutoff {neighbor_cutoff} differs from model cutoff {self.cutoff}"
            )
        self.runtime = PreparedInference(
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
        self.physical_id = (
            "hotpp:optimized-v1:"
            f"properties={','.join(model_properties)}:"
            f"compile={bool(compile_model)}:flatten={bool(flatten)}:"
            f"radial={bool(fuse_radial)}"
        )

    def _validate_state(self, state):
        if state.N < 1 or state.r.shape != (state.N, 3) or state.box.shape != (3, 3):
            raise ValueError("Expected nonempty (N,3) positions and row-vector (3,3) cell")
        current_device = torch.cuda.current_device()
        for value in (state.r, state.box, state.atomic_number):
            if not isinstance(value, cp.ndarray) or value.device.id != current_device:
                raise ValueError("PyDyn state and HotPP model must share one CUDA device")
        if state.atomic_number.shape != (state.N,):
            raise ValueError("Atomic numbers must have shape (N,)")
        if state.r.dtype != cp.float64 or state.box.dtype != cp.float64:
            raise ValueError("Optimized HotPP requires PyDyn FP64 geometry storage")
        if state.atomic_number.dtype.kind not in "iu":
            raise ValueError("Atomic numbers must have an integer dtype")
        invalid = (~cp.isfinite(state.r).all()) | (~cp.isfinite(state.box).all())
        if bool(invalid):
            raise ValueError("Geometry must be finite")

    def need_compute(self, state, context, properties):
        self._validate_properties(properties)
        old = self.state
        if old is None or not all(p in self.results for p in properties):
            return True
        same = (
            cp.array_equal(state.r, old.r)
            & cp.array_equal(state.box, old.box)
            & cp.array_equal(state.atomic_number, old.atomic_number)
            & cp.array_equal(cp.asarray(state.pbc), old.pbc)
        )
        return not bool(same)

    def _validate_properties(self, properties):
        if set(properties) - set(self.runtime_properties):
            raise ValueError(
                "Requested properties were not captured; construct a provider with "
                f"runtime_properties including {properties}"
            )

    def _build_static_inputs(self, state):
        return {
            "atomic_number": self.cupy_to_torch(
                state.atomic_number, dtype=torch.int64
            ),
            "n_atoms": torch.tensor([state.N], dtype=torch.long, device="cuda"),
            "batch": torch.zeros(state.N, dtype=torch.long, device="cuda"),
            "scaling": torch.eye(
                3, dtype=self.model_dtype, device="cuda"
            ).view(1, 3, 3),
        }

    def _build_input(self, state):
        if getattr(self.neighbor_list, "list_type", "full") != "full":
            raise ValueError("HotPP requires a full directed neighbor list")
        types_changed = (
            self._static_numbers is None
            or not bool(cp.array_equal(state.atomic_number, self._static_numbers))
        )
        if self._static_inputs is None or types_changed:
            self._static_inputs = self._build_static_inputs(state)
            self._static_numbers = state.atomic_number.copy()
            if self.runtime.graph is not None:
                self.runtime.graph = None
                self.runtime.key = None
                self.runtime.capacity = 0
        idx_i, idx_j, offset = self.neighbor_list.find_neighbor(state)
        return {
            **self._static_inputs,
            # Staged HotPP inputs cast directly into persistent graph buffers;
            # DLPack views avoid transient int64/float32 allocations here.
            "idx_i": self.cupy_to_torch(idx_i),
            "idx_j": self.cupy_to_torch(idx_j),
            "coordinate": self.cupy_to_torch(state.r),
            "offset": self.cupy_to_torch(offset),
        }

    def compute(self, state, context, properties=None):
        properties = self.resolve_properties(properties)
        if not self.need_compute(state, context, properties):
            return
        self._evaluate(state, publish_snapshot=True)

    def compute_fresh(self, state, context, properties=None):
        """Evaluate caller-updated geometry without comparing/copying a cache.

        Geometry, species and neighbor invalidation are still checked. A later
        general ``compute`` performs a new evaluation and restores its cache,
        so switching back to standard ensembles cannot reuse a stale snapshot.
        """
        self._validate_properties(self.resolve_properties(properties))
        self._evaluate(state, publish_snapshot=False)

    def _evaluate(self, state, *, publish_snapshot):
        self._validate_state(state)
        self.state, self.results = None, {}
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
            self.state = _HotPPGeometrySnapshot(
                r=state.r.copy(),
                box=state.box.copy(),
                atomic_number=state.atomic_number.copy(),
                pbc=cp.asarray(state.pbc).copy(),
            )
        self.results = results
        self.evaluation_count += 1
