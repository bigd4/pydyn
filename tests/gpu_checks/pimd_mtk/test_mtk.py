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

import cupy as cp
import numpy as np
import pytest
import torch

from pydyn import ForceEvaluator, SimulationContext, state as pydyn_state
from pydyn.constants import Constants
from pydyn.context import TargetStress
from pydyn.dynamics import (
    BeadForceEvaluator,
    MTTKNPH,
    PIMDNPT,
    PIMDMTKNPH,
    PIMDMTKNPT,
    RingPolymerInitializer,
    Simulation,
)
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.schedules import Constant, LinearRamp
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


@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
def test_mtk_freezes_the_configuration_shared_by_its_operators(ensemble_type):
    source = BarostatConfig.iso(0.5)
    evaluator = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
    ensemble = ensemble_type(evaluator, source)
    config = ensemble.config
    operators = [op for op, _ in ensemble.op_list if hasattr(op, "config")]
    assert config is not source
    assert ensemble.barostat_op in operators and ensemble.box_momentum in operators
    assert all(op.config is config for op in operators)

    for name, value in (
        ("couple", "none"), ("components", ("x",)), ("component_taus", (0.3,)),
        ("rate_tensor", lambda rates: rates),
    ):
        with pytest.raises(AttributeError, match=name):
            setattr(config, name, value)
    with pytest.raises(AttributeError, match="config"):
        ensemble.config = BarostatConfig.aniso(0.5)

    source.couple = "none"
    assert config.couple == "xyz"
    context = SimulationContext(300., TargetStress.constant({"x": 2., "y": -1., "z": 4.}))
    with pytest.raises(ValueError, match="identical target schedules"):
        ensemble.validate_context(context)


@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
@pytest.mark.parametrize("override", ["subclass", "instance_validator", "instance_tensor", "class_tensor"])
def test_mtk_rejects_custom_config_semantics_at_construction(ensemble_type, override, monkeypatch):
    class GuardedConfig(BarostatConfig):
        def validate(self, state, context):
            raise ValueError("configured maximum pressure is 1 GPa")

    evaluator = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
    config = BarostatConfig.iso(0.5)
    if override == "subclass":
        config = GuardedConfig.iso(0.5)
    elif override == "instance_validator":
        config.validate_specification = lambda context: None
    elif override == "instance_tensor":
        config.rate_tensor = lambda rates: np.diag(rates)
    else:
        monkeypatch.setattr(BarostatConfig, "rate_tensor", lambda self, rates: np.diag(rates))

    with pytest.raises(TypeError, match="BarostatConfig"):
        ensemble_type(evaluator, config)


@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
@pytest.mark.parametrize("edit", ["insert-foreign", "replace-chain-config"])
def test_mtk_refuses_a_foreign_operator_config_before_initializing(ensemble_type, edit):
    class Initializer:
        def initialize(self, state, conditions):
            pytest.fail("MTK performed initialization with a foreign operator config")

    with pydyn_state.use_backend("numpy"):
        state = pydyn_state.State().from_atoms(_atoms())
        state.register_extension(RingPolymerExtension(P=4, T_ref=300.))
        evaluator = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        ensemble = ensemble_type(evaluator, BarostatConfig.iso(0.5))
        if edit == "insert-foreign":
            foreign = ensemble_type(evaluator, BarostatConfig.iso(0.5))
            ensemble.op_list[1] = (foreign.box_momentum, 0.5)
        else:
            ensemble.barostat_op.config = BarostatConfig.iso(0.5)
        target = TargetStress.constant(dict.fromkeys("xyz", 0.), unit="GPa")
        sim = Simulation(state, SimulationContext(300., target), 0.0005, [Initializer()], ensemble)
        with pytest.raises(ValueError, match="share the ensemble's barostat config"):
            sim.step()
        assert sim.step_count == 0 and not state.has_extension("mttk_barostat")


class TestClassicalNPHPressureTargets:
    @pytest.mark.parametrize(
        "targets",
        [
            {"x": 0.0, "y": 1.0, "z": 2.0},
            {"x": 0.0, "y": 0.0, "z": LinearRamp(0.0, 2.0, 0.0, 0.1)},
        ],
        ids=["unequal-pressures", "schedules-diverge-after-step-zero"],
    )
    def test_coupled_targets_are_checked_before_initializers(self, targets):
        class Initializer:
            def initialize(self, state, conditions):
                pytest.fail("initializer received an invalid barostat specification")

        with pydyn_state.use_backend("numpy"):
            state = pydyn_state.State().from_atoms(_atoms())
            context = SimulationContext(300.0, TargetStress(targets, unit="GPa"))
            ensemble = MTTKNPH(
                BarostatConfig.iso(0.5), ForceEvaluator.from_model(HarmonicProvider())
            )
            simulation = Simulation(state, context, 0.0005, [Initializer()], ensemble)

            with pytest.raises(ValueError, match="identical target schedules"):
                simulation.step()

            assert simulation.step_count == 0
            assert not state.has_extension("mttk_barostat")

    @pytest.mark.parametrize(
        "config,targets",
        [
            (BarostatConfig.iso(0.5), {"x": 1.0, "y": 1.0, "z": 1.0}),
            (BarostatConfig.aniso(0.5), {"x": 0.0, "y": 1.0, "z": 2.0}),
            (
                BarostatConfig(("x", "y"), "xy", 0.5),
                {"x": LinearRamp(0.0, 1.0, 0.0, 0.1),
                 "y": LinearRamp(0.0, 1.0, 0.0, 0.1)},
            ),
        ],
    )
    def test_supported_pressure_layouts_pass_specification_validation(self, config, targets):
        ensemble = MTTKNPH(config, ForceEvaluator.from_model(HarmonicProvider()))
        ensemble.validate_context(SimulationContext(300.0, TargetStress(targets)))


@pytest.fixture
def numpy_mtk(monkeypatch):
    from pydyn.dynamics.ensembles import _work_kernels, barostat, barostat_work, nhc

    for module in (barostat, barostat_work, nhc):
        monkeypatch.setattr(module, "cp", np)
    monkeypatch.setattr(_work_kernels, "_KNOWN_LU", False)
    with pydyn_state.use_backend("numpy"):
        yield


@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
@pytest.mark.parametrize("bead_reference", [None, 375.0])
def test_prepopulated_rings_keep_reference_piston_mass_during_ramp(
        numpy_mtk, ensemble_type, bead_reference):
    state = pydyn_state.State().from_atoms(_atoms())
    beads = RingPolymerExtension(
        bead_r=np.stack([state.r] * 4), bead_p=np.stack([state.p] * 4), T_ref=bead_reference
    )
    state.register_extension(beads)
    evaluator = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
    tau, dt = 0.5, 0.0005
    target = TargetStress.constant(dict.fromkeys("xyz", 0.0))
    context = SimulationContext(LinearRamp(300.0, 600.0, 0.0, dt), target)
    ensemble = ensemble_type(evaluator, BarostatConfig.iso(tau), seed=7)
    sim = Simulation(state, context, dt, [], ensemble)
    reference = 300.0 if bead_reference is None else bead_reference
    expected_mass = tau**2 * (beads.P * state.N) * (Constants.kB * reference)
    for temperature in (300.0, 600.0):
        sim.step()
        assert sim.conditions.target_temp == temperature
        ensemble.prepare_barostat(state, sim.context)
        np.testing.assert_array_equal(state.mttk_barostat.W, np.full(3, expected_mass))


@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
@pytest.mark.parametrize("edit", ["unequal", "diverging", "bound_work"])
def test_mtk_rejects_changed_pressure_before_piston_bead_or_noise_writes(numpy_mtk, ensemble_type, edit):
    state, beads, ensemble, sim = _build(lambda ev: ensemble_type(ev, BarostatConfig.iso(.5), seed=7), 2)
    piston = state.get_extension("mttk_barostat", required=True)
    if edit == "diverging":
        # All *resolved* values still coincide at the current clock.
        targets = dict(x=0., y=0., z=LinearRamp(0., 2., sim.time + .001, sim.time + .002))
    elif edit == "bound_work":
        targets = dict.fromkeys(("x", "y", "z"), 2.)
    else:
        targets = dict(x=2., y=3., z=4.)
    snapshot = [array.copy() for array in
                (beads.bead_r, beads.bead_p, state.box, piston.W, piston.box_p, piston.p_xi, piston.xi)]
    draws = ensemble.thermostat.draws if ensemble.thermostat is not None else None
    clock = (sim.time, sim.step_count)
    sim.context.target_stress = TargetStress(targets, unit="GPa")
    reason = "bound reference" if edit == "bound_work" else "identical target schedules"
    with pytest.raises(ValueError, match=reason):
        sim.step()
    assert (sim.time, sim.step_count) == clock
    if ensemble.thermostat is not None:
        assert ensemble.thermostat.draws == draws
    for actual, saved in zip((beads.bead_r, beads.bead_p, state.box, piston.W, piston.box_p,
                              piston.p_xi, piston.xi), snapshot):
        np.testing.assert_array_equal(actual, saved)


class DeviceHarmonicProvider(HarmonicProvider):
    def compute_fresh(self, state, context, properties):
        self.calls += 1
        r = state.r
        forces = -self.k * r
        values = {
            FORCES: forces,
            POTENTIAL_ENERGY: 0.5 * self.k * cp.sum(r**2),
            VIRIAL: r.T @ forces,
        }
        return {name: values[name] for name in properties}


@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
@pytest.mark.parametrize("shear", [False, True], ids=["uncoupled", "coupled-shear"])
def test_equivalent_mtk_configurations_give_exact_device_trajectories(ensemble_type, shear):
    if not cp.is_available():
        pytest.skip("requires a CUDA device")

    if shear:
        first = BarostatConfig(("x", "y", "xy"), "xy", 0.5)
        second = BarostatConfig(("xy", "y", "x"), "xy", {"x": 0.5, "y": 0.5, "xy": 0.5})
        targets = {"x": 2., "y": 2., "xy": 1.}
    else:
        first = BarostatConfig.aniso(0.5)
        second = BarostatConfig.iso(0.5)
        second.couple = "none"
        targets = {"x": 2., "y": -1., "z": 4.}

    def run(source):
        state = pydyn_state.State().from_atoms(_atoms())
        beads = RingPolymerExtension(P=4, T_ref=300.)
        state.register_extension(beads)
        target = TargetStress.constant(targets, unit="GPa")
        evaluator = BeadForceEvaluator(DeviceHarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
        ensemble = ensemble_type(evaluator, source, seed=7)
        # Editing the original object after construction does not retarget any operator.
        source.components = ("z",)
        source.couple = "none"
        source.component_taus = (0.8,)
        sim = Simulation(
            state, SimulationContext(300., target), 0.0005,
            [RingPolymerInitializer(rng=cp.random.default_rng(7))], ensemble,
        )
        sim.run(2)
        piston = state.mttk_barostat
        assert piston.pressure_dof == (2 if shear else 3)
        if shear:
            assert float(state.box[0, 1]) != 0.
            cp.testing.assert_array_equal(state.box[:, 2], cp.array([0., 0., 8.]))
        else:
            assert float(cp.ptp(state.box.diagonal())) > 1e-4
        return state.box, beads.bead_r, beads.bead_p, piston.box_p, piston.p_xi

    with pydyn_state.use_backend("cupy"):
        for expected, actual in zip(run(first), run(second)):
            cp.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
@pytest.mark.parametrize("pressure", [0., 10.])
@pytest.mark.parametrize("cell_length", [-8., 0., np.nan], ids=["left", "singular", "nonfinite"])
@pytest.mark.parametrize("initialized", [False, True], ids=["initial", "running"])
def test_mtk_rejects_invalid_cell_before_writes(ensemble_type, pressure, cell_length, initialized):
    if not cp.is_available():
        pytest.skip("requires a CUDA device")

    with pydyn_state.use_backend("cupy"):
        state = pydyn_state.State().from_atoms(_atoms())
        beads = RingPolymerExtension(P=4, T_ref=300.)
        state.register_extension(beads)
        target = TargetStress.constant(dict.fromkeys("xyz", pressure), unit="GPa")
        provider = DeviceHarmonicProvider()
        evaluator = BeadForceEvaluator(provider, (FORCES, POTENTIAL_ENERGY, VIRIAL))
        ensemble = ensemble_type(evaluator, BarostatConfig.iso(0.5))
        rng = cp.random.default_rng(7)
        sim = Simulation(
            state, SimulationContext(300., target), 0.0005,
            [RingPolymerInitializer(rng=rng)], ensemble, trajectory_seed=7,
        )
        if initialized:
            sim.run(1)
            assert sim.step_count == 1
            assert float(state.volume) > 0.
        state.box[0, 0] = cell_length

        piston = state.get_extension("mttk_barostat")
        fields = [(state, "r"), (state, "p"), (state, "box"),
                  (beads, "bead_r"), (beads, "bead_p")]
        if piston is not None:
            fields.extend((piston, name) for name in ("W", "R", "box_p", "xi", "p_xi"))
        arrays = [getattr(owner, name) for owner, name in fields]
        saved = [array.copy() if array is not None else None for array in arrays]
        rng_state = cp.asarray(rng.bit_generator.state()).copy()
        thermostat = ensemble.thermostat
        noise = (thermostat.seed, thermostat.draws) if thermostat is not None else None
        clock = sim.step_count, sim.time
        calls = provider.calls

        with pytest.raises(ValueError, match="right-handed cell with a positive determinant"):
            sim.run(1)

        assert (sim.step_count, sim.time) == clock
        assert state.get_extension("mttk_barostat") is piston
        assert provider.calls == calls
        if thermostat is not None:
            assert (thermostat.seed, thermostat.draws) == noise
        cp.testing.assert_array_equal(rng.bit_generator.state(), rng_state)
        for (owner, name), array, original in zip(fields, arrays, saved):
            assert getattr(owner, name) is array
            if array is not None:
                cp.testing.assert_array_equal(array, original)


@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
def test_mtk_rejects_cell_reflected_by_an_initializer_before_binding(ensemble_type):
    if not cp.is_available():
        pytest.skip("requires a CUDA device")

    class ReflectCell:
        def initialize(self, state, conditions):
            state.box[0] *= -1

    with pydyn_state.use_backend("cupy"):
        state = pydyn_state.State().from_atoms(_atoms())
        state.register_extension(RingPolymerExtension(P=4, T_ref=300.))
        target = TargetStress.constant(dict.fromkeys("xyz", 10.), unit="GPa")
        provider = DeviceHarmonicProvider()
        evaluator = BeadForceEvaluator(provider, (FORCES, POTENTIAL_ENERGY, VIRIAL))
        ensemble = ensemble_type(evaluator, BarostatConfig.iso(0.5), seed=7)
        sim = Simulation(
            state, SimulationContext(300., target), 0.0005,
            [RingPolymerInitializer(rng=cp.random.default_rng(7)), ReflectCell()],
            ensemble,
        )

        with pytest.raises(ValueError, match="right-handed cell with a positive determinant"):
            sim.initialize()

        assert float(cp.linalg.det(state.box)) < 0.
        assert not state.has_extension("mttk_barostat")
        with pytest.raises(RuntimeError, match="Failed trajectory"):
            sim.step()
        assert (sim.step_count, sim.time) == (0, 0.)
        assert provider.calls == 0
        if ensemble.thermostat is not None:
            assert ensemble.thermostat.draws == 0


def test_mtk_rejects_left_handed_reference_in_step_and_enthalpy(numpy_mtk):
    state, _, ensemble, sim = _build(
        lambda ev: PIMDMTKNPH(ev, BarostatConfig.iso(0.5)), 1, pressure=10.
    )
    piston = state.get_extension("mttk_barostat", required=True)
    conditions = sim.context.resolve(step=sim.step_count, time=sim.time)
    assert np.isfinite(ensemble.get_conserved_energy(state, conditions))

    # A reused extension can retain a left-handed reference after the live cell was fixed.
    piston.reference_box[0] *= -1
    piston.reference_volume *= -1
    with pytest.raises(ValueError, match="positive determinant for the reference cell"):
        ensemble.get_conserved_energy(state, conditions)
    with pytest.raises(ValueError, match="positive determinant for the reference cell"):
        sim.step()


@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
@pytest.mark.parametrize("steps,copy_state", [(0, False), (1, False), (1, True)])
def test_mtk_rejects_an_existing_piston_with_different_coupling_before_writes(
    numpy_mtk, ensemble_type, steps, copy_state,
):
    state, beads, original, sim = _build(
        lambda ev: ensemble_type(ev, BarostatConfig(tuple("xyz"), "xy", 0.5), seed=7), steps,
    )
    if copy_state:
        state = state.copy()
        beads = state.ring_polymer
    replacement = ensemble_type(original.force_evaluator, BarostatConfig(tuple("xyz"), "xz", 0.5))
    piston = state.mttk_barostat
    assert piston.pressure_dof == replacement.config.pressure_dof
    arrays = (beads.bead_r, beads.bead_p, state.box, piston.box_p, piston.xi, piston.p_xi, piston.W)
    saved = tuple(array.copy() for array in arrays)

    with pytest.raises(ValueError, match="cannot reuse with couple"):
        replacement.step(state, sim.conditions, sim.dt)
    for actual, expected in zip(
        (beads.bead_r, beads.bead_p, state.box, piston.box_p, piston.xi, piston.p_xi, piston.W),
        saved,
    ):
        np.testing.assert_array_equal(actual, expected)
    if replacement.thermostat is not None:
        assert replacement.thermostat.draws == 0


def test_mtk_piston_copy_and_component_load_preserve_bound_axes(numpy_mtk):
    def piston_for(couple):
        state, _, _, sim = _build(
            lambda ev: PIMDMTKNPT(ev, BarostatConfig(tuple("xyz"), couple, 0.5)), 0,
        )
        return state, sim.conditions, state.mttk_barostat

    state, conditions, piston = piston_for("xy")
    other_state, other_conditions, other = piston_for("xz")
    copied = piston.copy()
    assert copied.configure_same_as(piston)
    assert not copied.configure_same_as(other)
    copied.load_state_dict(piston.state_dict(state, conditions), state, conditions)
    with pytest.raises(ValueError, match="couple"):
        copied.load_state_dict(other.state_dict(other_state, other_conditions), state, conditions)
    assert copied.configure_same_as(piston)


@pytest.mark.parametrize("couple", ["xyz", "none"])
def test_mtk_permits_coupled_and_independent_pressure_schedules(numpy_mtk, couple):
    ramp = LinearRamp(0., 2., 0., .001)
    targets = (dict.fromkeys(("x", "y", "z"), ramp) if couple == "xyz"
               else dict(x=ramp, y=1.0))
    state = pydyn_state.State().from_atoms(_atoms())
    state.register_extension(RingPolymerExtension(P=2, T_ref=300.))
    config = BarostatConfig(tuple(targets), couple, .5)
    sim = Simulation(
        state, SimulationContext(300., TargetStress(targets, unit="GPa")), .0005,
        [RingPolymerInitializer(rng=np.random.default_rng(7))],
        PIMDMTKNPT(BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)),
                   config, seed=7),
    )
    sim.run(3)
    assert sim.step_count == 3 and np.isfinite(state.box).all()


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
        ens = PIMDMTKNPT(
            type("E", (), {"properties": (FORCES, POTENTIAL_ENERGY, VIRIAL)})(),
            config,
        )
        assert ens.config.pressure_dof == expected_dof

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


class TestFinalMTKCloseout:
    def test_classical_barostat_config_unchanged_while_pimd_uses_independent_dof(self):
        cfg = BarostatConfig(("x", "y"), "xy", 0.5)
        assert cfg.pressure_dof == 2
        ens = PIMDMTKNPT(
            type("E", (), {"properties": (FORCES, POTENTIAL_ENERGY, VIRIAL)})(),
            cfg,
            tau_t=0.1,
            seed=1,
        )
        assert ens.config.pressure_dof == 1

    def test_partial_coupling_first_chain_force_uses_independent_dof(self):
        from types import SimpleNamespace
        from pydyn.dynamics.ensembles._chain_kernels import barostat_step
        from pydyn.constants import Constants

        cfg = BarostatConfig(("x", "y"), "xy", 0.5)
        ens = PIMDMTKNPT(
            type("E", (), {"properties": (FORCES, POTENTIAL_ENERGY, VIRIAL)})(),
            cfg,
            tau_t=0.1,
            seed=1,
        )
        kt = Constants.kB * 300.0
        b_pimd = SimpleNamespace(
            box_p=np.array([1.0, 1.0]),
            W=np.array([10.0, 10.0]),
            R=np.array([5.0, 5.0]),
            xi=np.zeros(2),
            p_xi=np.zeros(2),
            pressure_dof=float(ens.config.pressure_dof),
        )
        b_clas = SimpleNamespace(
            box_p=np.array([1.0, 1.0]),
            W=np.array([10.0, 10.0]),
            R=np.array([5.0, 5.0]),
            xi=np.zeros(2),
            p_xi=np.zeros(2),
            pressure_dof=float(cfg.pressure_dof),
        )
        assert ens.barostat_op.config.pressure_dof == 1
        assert cfg.pressure_dof == 2
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()
            has_cuda = True
        except Exception:
            has_cuda = False
        if has_cuda:
            from pydyn.dynamics.ensembles.nhc import MTTKNPTBarostatOp
            from pydyn.context import SimulationContext, TargetStress

            def _first_p_xi(baro_cfg):
                st = pydyn_state.State(
                    r=cp.zeros((2, 3)),
                    p=cp.zeros((2, 3)),
                    m=cp.ones(2),
                    box=cp.eye(3) * 10.0,
                    pbc=cp.array([True, True, True]),
                )
                ctx = SimulationContext(
                    target_temp=300.0,
                    target_stress=TargetStress({"x": 0.0, "y": 0.0}),
                ).resolve(step=0, time=0.0)
                op = MTTKNPTBarostatOp(baro_cfg)
                op.extend_state(st, ctx)
                ext = st.get_extension("mttk_barostat", required=True)
                ext.box_p = cp.array([1.0, 1.0])
                op.apply(st, ctx, 0.001)
                return float(ext.p_xi[0])

            p_xi_pimd = _first_p_xi(ens.config)
            p_xi_clas = _first_p_xi(cfg)
            assert abs(p_xi_pimd - p_xi_clas) > 1e-8

    @pytest.mark.parametrize(
        "components,couple",
        [
            (("x",), "none"),
            (("x", "y"), "none"),
            (("x", "y", "z"), "xyz"),
        ],
    )
    def test_all_mtk_ensembles_reject_momentum_constraints(self, components, couple):
        from types import SimpleNamespace

        cfg = BarostatConfig(components, couple, 0.5)
        ev = type("E", (), {"properties": (FORCES, POTENTIAL_ENERGY, VIRIAL)})()
        ens = PIMDMTKNPT(ev, cfg, tau_t=0.1, seed=1)
        from pydyn.context import SimulationContext, TargetStress
        ctx = SimulationContext(
            target_temp=300.0,
            target_stress=TargetStress({"x": 0.0, "y": 0.0, "z": 0.0}),
            constraints=["RemoveCOMMomentum"],
        )
        with pytest.raises(ValueError, match="momentum constraints"):
            ens.validate_context(ctx)
        with pytest.raises(ValueError, match="momentum constraints"):
            ens.step(SimpleNamespace(), ctx, 0.001)

    def test_pimd_nph_conserved_enthalpy_uses_resolved_temperature(self, monkeypatch):
        from pydyn.dynamics.ensembles import _work_kernels, barostat, barostat_work, nhc

        # Run the shared barostat's reference arithmetic on NumPy arrays.
        for module in (barostat, barostat_work, nhc):
            monkeypatch.setattr(module, "cp", np)
        monkeypatch.setattr(_work_kernels, "_KNOWN_LU", False)
        cfg = BarostatConfig(("x", "y", "z"), "xyz", 0.5)
        stress = TargetStress.constant({"x": 0.0, "y": 0.0, "z": 0.0})
        ramp = LinearRamp(300.0, 600.0, 0.0, 0.001)
        enthalpies = []

        with pydyn_state.use_backend("numpy"):
            for target in (300.0, Constant(300.0), ramp):
                state = pydyn_state.State().from_atoms(_atoms())
                state.register_extension(RingPolymerExtension(P=2, T_ref=300.0))
                context = SimulationContext(target, stress)
                evaluator = BeadForceEvaluator(
                    HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
                )
                ensemble = PIMDMTKNPH(evaluator, cfg)
                simulation = Simulation(
                    state, context, 0.0001,
                    [RingPolymerInitializer(rng=np.random.default_rng(7))],
                    ensemble,
                )
                simulation.run(2)
                conditions = context.resolve(step=simulation.step_count, time=simulation.time)
                assert conditions.target_temp == (360.0 if target is ramp else 300.0)
                enthalpies.append(ensemble.get_conserved_energy(state, conditions))

        numeric, constant, scheduled = enthalpies
        assert numeric is not None and np.isfinite(numeric)
        assert constant == numeric
        assert scheduled is None
