import torch

from .ml import TorchMLForceModel
from .properties import FORCES, POTENTIAL_ENERGY, SPIN_TORQUES, VIRIAL


class MiaoForceModel(TorchMLForceModel):

    property_map = {
        POTENTIAL_ENERGY: "energy",
        FORCES: FORCES,
        VIRIAL: VIRIAL,
        SPIN_TORQUES: SPIN_TORQUES,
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
            self.implemented_properties.append(SPIN_TORQUES)

    def map_properties(self, properties):
        model_properties = super().map_properties(properties)
        if any(prop in properties for prop in (FORCES, VIRIAL, SPIN_TORQUES)):
            if "energy" not in model_properties:
                model_properties.insert(0, "energy")
        return model_properties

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
        if POTENTIAL_ENERGY in properties:
            self.results[POTENTIAL_ENERGY] = self.torch_to_result_array(
                outputs["energy_p"][0]
            )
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
