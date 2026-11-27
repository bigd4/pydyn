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


class TestMeasureAndPartialCoupling:
    """Closeout regressions: 1/2/3-axis phase-space Jacobian, partial coupling DOF, and API."""

    @pytest.mark.parametrize(
        "config,expected_dof",
        [
            (BarostatConfig.iso(0.5), 1),
            (BarostatConfig.aniso(0.5), 3),
            (BarostatConfig.tri(0.5), 6),
            (BarostatConfig(("x", "y"), "xy", 0.5), 1),
            (BarostatConfig(("x", "y", "z"), "xy", 0.5), 2),
            (BarostatConfig(("x", "z"), "xz", 0.5), 1),
            (BarostatConfig(("y", "z"), "yz", 0.5), 1),
            (BarostatConfig(("x", "y", "z", "xy"), "xy", 0.5), 3),
        ],
    )
    def test_pressure_dof_counts_independent_piston_modes(self, config, expected_dof):
        assert config.pressure_dof == expected_dof

    def test_unwired_pressure_argument_is_rejected(self):
        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        with pytest.raises(TypeError):
            PIMDMTKNPT(evaluator, BarostatConfig.iso(0.5), pressure=2.0)

    def test_partial_axis_mtk_rejects_constraints(self):
        from types import SimpleNamespace
        from pydyn.constraints import RemoveCOMMomentum

        evaluator = BeadForceEvaluator(
            HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        npt = PIMDMTKNPT(evaluator, BarostatConfig(("x",), "none", 0.5))
        ctx = SimpleNamespace(
            target_temp=300.0,
            constraints=[RemoveCOMMomentum()],
            target_stress=TargetStress.constant({"x": 1.0}, unit="GPa"),
        )
        with pytest.raises(ValueError, match="constraints"):
            npt.validate_context(ctx)

    @pytest.mark.parametrize(
        "components",
        [("x",), ("x", "y"), ("x", "y", "z")],
    )
    def test_centroid_cell_and_kick_preserve_phase_space_volume(self, components):
        """Finite-difference Jacobian of (q_c, p_c, V) under kick + cell flow must be 1."""
        from types import SimpleNamespace
        from pydyn.dynamics.ensembles.pimd_mtk import _MTKBeadKickOp, _MTKCentroidCellOp

        class ZeroBeadEval:
            properties = (FORCES, POTENTIAL_ENERGY, VIRIAL)

            def compute(self, state, context, properties=(FORCES,)):
                from pydyn.dynamics.beadforce import BeadForcePacket
                ext = state.get_extension("ring_polymer")
                P, N, _ = ext.bead_r.shape
                return BeadForcePacket(
                    forces=np.zeros((P, N, 3), dtype=float),
                    energy=np.zeros(P, dtype=float),
                    virial=np.zeros((P, 3, 3), dtype=float),
                    available=list(properties),
                    P=P,
                    N=N,
                )

        # Fake rate_tensor with numpy so test runs on CPU node without CUDA driver
        config = BarostatConfig(components, "none", 0.5)
        rates_map = {"x": 0.7, "y": -0.4, "z": 0.2}
        config.rate_tensor = lambda r: np.diag([
            float(r[components.index(c)]) if c in components else 0.0
            for c in ("x", "y", "z")
        ])

        kick = _MTKBeadKickOp(ZeroBeadEval(), config)
        cell_op = _MTKCentroidCellOp(config)
        P, N, dt = 4, 2, 0.03
        box_p_vals = np.array([rates_map[c] for c in components], dtype=float)
        W_vals = np.ones(len(components), dtype=float)

        def evolve(vec):
            # vec: [q_c (N*3), p_c (N*3), V (1)]
            q_c = vec[: N * 3].reshape(N, 3)
            p_c = vec[N * 3 : 2 * N * 3].reshape(N, 3)
            vol = float(vec[-1])
            with pydyn_state.use_backend("numpy"):
                st = pydyn_state.State(
                    r=q_c.copy(),
                    p=p_c.copy(),
                    m=np.array([1.0, 2.0]),
                    box=np.diag([vol ** (1.0 / 3.0)] * 3),
                    pbc=np.array([True, True, True]),
                )
                ext = RingPolymerExtension(P=P, T_ref=300.0, nm_factor=np.ones(P))
                ext.bead_r = np.broadcast_to(q_c[None, :, :], (P, N, 3)).copy()
                ext.bead_p = np.broadcast_to(p_c[None, :, :], (P, N, 3)).copy()
                st.register_extension(ext)
                st.register_extension(
                    SimpleNamespace(descriptor="mttk_barostat", box_p=box_p_vals, W=W_vals)
                )
                kick.apply(st, None, dt)
                cell_op.apply(st, None, dt)
                out_q = ext.centroid_r().ravel()
                out_p = ext.centroid_p().ravel()
                out_v = np.array([float(np.linalg.det(st.box))])
                return np.concatenate([out_q, out_p, out_v])

        base = np.concatenate([
            np.array([0.3, -0.5, 0.2, -0.1, 0.4, -0.6]),
            np.array([0.8, -0.3, 0.5, -0.7, 0.2, 0.9]),
            np.array([12.0]),
        ])
        eps = 1e-6
        jac = np.zeros((len(base), len(base)), dtype=float)
        for j in range(len(base)):
            dp = np.zeros_like(base)
            dp[j] = eps
            jac[:, j] = (evolve(base + dp) - evolve(base - dp)) / (2.0 * eps)
        det = float(np.linalg.det(jac))
        assert det == pytest.approx(1.0, abs=1e-7)
