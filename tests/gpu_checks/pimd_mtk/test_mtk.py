"""Stage 1: the MTK path, split by what a CPU node can actually test.

The classical MTK barostat operator is CuPy-only (``cp.asarray``/``cp.zeros`` inside
``MTTKNPTBarostatOp.extend_state`` and its integrator), so anything that touches the
piston cannot run without a GPU.  Rather than unbind the whole classical NPT path from
CuPy -- 42 call sites across four modules, with the CPU regression unavailable to guard
them -- the split is explicit:

* configuration and validation errors are CPU-testable, because they are raised before
  any array is created;
* everything that runs a step is device-only and lives in the smoke script.

阶段 1 的测试按"CPU 节点上确实能测什么"来划分。经典 MTK 活塞算子只支持 CuPy，因此任何触碰
活塞的代码都无法在无 GPU 的节点上运行。与其把整条经典 NPT 路径从 CuPy 解绑（四个模块 42 处，
而 CPU 回归又不可用），这里明确分层：

* 配置与校验错误可在 CPU 上测——它们在创建任何数组之前就抛出；
* 一切真正跑步进的内容只在设备上测，放在冒烟脚本里。
"""

import numpy as np
import pytest
import torch

from pydyn import SimulationContext, state as pydyn_state
from pydyn.context import TargetStress
from pydyn.dynamics import (
    BeadForceEvaluator,
    PIMDNPT,
    PIMDMTKNPH,
    PIMDMTKNPT,
    RingPolymerInitializer,
    Simulation,
)
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension
from tests.test_pimd_ops import HarmonicProvider


def _atoms():
    from ase import Atoms

    return Atoms(
        "H4",
        positions=[[0.0, 0.0, 0.0], [1.6, 0.0, 0.0],
                   [0.0, 1.6, 0.0], [0.0, 0.0, 1.6]],
        cell=np.eye(3) * 8.0, pbc=True,
    )


def _build(ensemble_factory, steps, pressure=0.0):
    with pydyn_state.use_backend("numpy"):
        state = pydyn_state.State().from_atoms(_atoms())
        extension = RingPolymerExtension(P=4, T_ref=300.0, nm_factor=np.ones(4))
        state.register_extension(extension)
        context = SimulationContext(
            target_temp=300.0,
            constraints=[],
            target_stress=TargetStress.constant(
                {"x": pressure, "y": pressure, "z": pressure}, unit="GPa"
            ),
        )
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = ensemble_factory(evaluator)
        simulation = Simulation(
            state, context, 5e-4,
            [RingPolymerInitializer(rng=np.random.default_rng(7))],
            ensemble,
        )
        simulation.initialize()
        simulation.run(steps)
        return state, extension, ensemble, simulation


class TestAllBarostatModesAreAccepted:
    """Full directional and shear BarostatConfig modes are supported.

    支持全部方向与剪切 BarostatConfig 模式。
    """

    @staticmethod
    def _evaluator():
        return BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )

    @pytest.mark.parametrize(
        "config",
        [
            BarostatConfig.tri(0.5),
            BarostatConfig(("xy",), "none", 0.5),
            BarostatConfig(("x", "y", "z", "xy"), "none", 0.5),
            BarostatConfig(("x", "y"), "xy", 0.5),
            BarostatConfig(("x", "z"), "xz", 0.5),
            BarostatConfig(("y", "z"), "yz", 0.5),
        ],
    )
    def test_shear_and_coupled_configs_construct(self, config):
        npt = PIMDMTKNPT(self._evaluator(), config)
        nph = PIMDMTKNPH(self._evaluator(), config)
        assert npt.config == config
        assert nph.config == config

    def test_mismatched_coupled_schedules_are_rejected(self):
        from pydyn.schedules import LinearRamp

        npt = PIMDMTKNPT(self._evaluator(), BarostatConfig(("x", "y"), "xy", 0.5))
        ctx = SimulationContext(
            target_temp=300.0,
            constraints=[],
            target_stress=TargetStress(
                {"x": 1.0, "y": LinearRamp(0.0, 5.0, 0.0, 0.1)}, unit="GPa"
            ),
        )
        with pytest.raises(ValueError, match="identical target schedules"):
            npt.validate_context(ctx)


class TestPIMDNPHRemovesOnlyTheParticleThermostat:
    """NPH keeps the barostat chain and drops the particle thermostat.

    保留恒压器链，去掉粒子恒温器。
    """

    @staticmethod
    def _ensemble():
        from pydyn.dynamics import PIMDMTKNPH

        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        return PIMDMTKNPH(evaluator, BarostatConfig.aniso(0.5), tau_t=0.1, seed=7)

    def test_no_particle_thermostat_object_remains(self):
        ensemble = self._ensemble()
        assert ensemble.thermostat is None

    def test_the_particle_thermostat_operator_is_gone(self):
        from pydyn.dynamics import PILELangevinOp

        ensemble = self._ensemble()
        names = [type(op).__name__ for op, _ in ensemble.op_list]
        assert "PILELangevinOp" not in names

    def test_the_barostat_chain_operator_stays(self):
        """NPH thermostats the cell but not the particles."""
        ensemble = self._ensemble()
        names = [type(op).__name__ for op, _ in ensemble.op_list]
        assert "MTTKNPTBarostatOp" in names

    def test_the_remaining_operators_keep_their_weights(self):
        """Dropping a step must not renormalise the others."""
        from pydyn.dynamics import PIMDMTKNPT

        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        npt = PIMDMTKNPT(evaluator, BarostatConfig.aniso(0.5), tau_t=0.1, seed=7)
        nph = PIMDMTKNPH(evaluator, BarostatConfig.aniso(0.5), tau_t=0.1, seed=7)
        npt_kept = [
            (type(op).__name__, w) for op, w in npt.op_list
            if type(op).__name__ != "PILELangevinOp"
        ]
        nph_names = [(type(op).__name__, w) for op, w in nph.op_list]
        assert nph_names == npt_kept
