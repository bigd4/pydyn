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
