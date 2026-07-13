from ase.calculators.emt import EMT
from .base import ForceModel
from .properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from ase import Atoms
import cupy as cp


class EMTForceModel(ForceModel):
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]

    def __init__(self):
        super().__init__()
        self.calculator = EMT()

    def compute(self, state, context, properties=None):
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return
        atoms = state.to_atoms()
        atoms.calc = self.calculator
        if POTENTIAL_ENERGY in properties:
            self.results[POTENTIAL_ENERGY] = cp.array(atoms.get_potential_energy())
        if FORCES in properties:
            self.results[FORCES] = cp.array(atoms.get_forces())
        if VIRIAL in properties:
            self.results[VIRIAL] = (
                atoms.get_volume() * cp.array(atoms.get_stress(voigt=False)) * -1.0
            )
