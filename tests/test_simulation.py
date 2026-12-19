"""Simulation runner tests.
模拟运行器测试。

Tests verify simulation initialization, stepping, running, and finalization,
including interaction with initializers, ensembles, and observers.
"""

import pytest
import cupy as cp

from pydyn.dynamics.driver import Simulation
from pydyn.state import State, SpinExtension
from pydyn.context import ResolvedSimulationContext, SimulationContext, TargetStress
from pydyn.schedules import LinearRamp
from pydyn.dynamics.initializer import MaxwellBoltzmannDistribution
from pydyn.dynamics.ensembles.verlet import VelocityVerlet
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.dynamics.ensembles.npt import MTTKNPT
from pydyn.dynamics.ensembles.spin import SpinLLG
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.properties import FORCES, VIRIAL
from pydyn.observers import TableLogger


class MockForceModel(ForceModel):
    """Mock force model for testing.
    用于测试的模拟力模型。
    """
    implemented_properties = [FORCES, VIRIAL]

    def compute(self, state, context, properties=None):
        """Return dummy forces (zeros).
        返回虚拟力（零）。
        """
        array_module = cp
        self.results[FORCES] = array_module.zeros_like(state.local.r)
        self.state = state.copy()


def force_evaluator(model):
    return ForceEvaluator.from_model(model)


class MockObserver:
    """Mock observer for tracking simulation callbacks.
    用于跟踪模拟回调的模拟观察者。
    """
    def __init__(self):
        """Initialize observer.
        初始化观察者。
        """
        self.call_count = 0
        self.initialized = False
        self.finalized = False

    def initialize(self):
        """Track initialization.
        跟踪初始化。
        """
        self.initialized = True

    def __call__(self, sim):
        """Track calls.
        跟踪调用。
        """
        self.call_count += 1

    def finalize(self):
        """Track finalization.
        跟踪最终化。
        """
        self.finalized = True


class RecordingEnsemble:
    """Minimal ensemble that records the resolved context for each step."""

    op_list = ()

    def __init__(self):
        self.contexts = []

    def step(self, state, context, dt):
        self.contexts.append(context)


class EventEnsemble:
    op_list = ()

    def __init__(self, events):
        self.events = events

    def step(self, state, context, dt):
        self.events.append("md")


class EventUpdater:
    def __init__(self, events):
        self.events = events
        self.initialize_calls = 0
        self.finalize_calls = 0

    def initialize(self, state, conditions):
        self.initialize_calls += 1

    def update(self, state, candidate):
        self.events.append(f"updater:{candidate.step}")

    def finalize(self):
        self.finalize_calls += 1


class EventObserver:
    def __init__(self, events):
        self.events = events

    def __call__(self, driver):
        self.events.append(f"observer:{driver.step_count}")


class TestTableLogger:
    def test_table_logger_writes_none_quantities_as_nan(self, tmp_path):
        class DummySimulation:
            step_count = 1

        log = TableLogger(
            tmp_path / "thermo.log",
            {
                "conserveE": lambda sim: None,
                "Temp": lambda sim: 300.0,
            },
        )

        log.initialize()
        log.observe(DummySimulation())
        log.finalize()

        lines = (tmp_path / "thermo.log").read_text().splitlines()
        assert lines[0] == "Time\tStep\tconserveE\tTemp"
        assert lines[1].split()[2:] == ["nan", "3.000000e+02"]


class TestSimulationInitialization:
    """Test Simulation object creation and setup.
    测试 Simulation 对象创建和设置。
    """

    def test_simulation_creation(self, mock_state, mock_context):
        """Test that a simulation can be created.
        测试可以创建模拟。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        initializer = [MaxwellBoltzmannDistribution(target_temp=300.0)]

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=initializer,
            ensemble=ensemble
        )

        assert sim is not None
        assert sim.state is mock_state
        assert sim.context is mock_context
        assert sim.dt == 0.001

    def test_simulation_attributes(self, mock_state, mock_context):
        """Test that simulation has correct initial attributes.
        测试模拟具有正确的初始属性。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.002,
            initializer=[],
            ensemble=ensemble
        )

        assert sim.time == 0.0
        assert sim.step_count == 0
        assert len(sim.observers) == 0

    def test_simulation_with_observers(self, mock_state, mock_context):
        """Test that simulation can be created with observers.
        测试可以使用观察者创建模拟。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        observer1 = MockObserver()
        observer2 = MockObserver()

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
            observers=[observer1, observer2]
        )

        assert len(sim.observers) == 2


class TestSimulationInitialize:
    """Test simulation initialization phase.
    测试模拟初始化阶段。
    """

    def test_initialize_calls_initializers(self, mock_state, mock_context):
        """Test that initialize() calls all initializers.
        测试 initialize() 调用所有初始化程序。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        init = MaxwellBoltzmannDistribution(target_temp=300.0)

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[init],
            ensemble=ensemble
        )

        array_module = cp

        # Before initialize, momentum should be zero
        # 初始化前，动量应该为零
        assert array_module.allclose(mock_state.local.p, array_module.zeros((3, 3)))

        sim.initialize()

        # After initialize, momentum should be set by initializer
        # 初始化后，初始化程序应该设置动量
        assert not array_module.allclose(mock_state.local.p, array_module.zeros((3, 3)))

    def test_initialize_passes_resolved_conditions_to_initializers(self, mock_state):
        seen = []

        class RecordingInitializer:
            def initialize(self, state, context):
                seen.append(context)

        sim = Simulation(
            state=mock_state,
            context=SimulationContext(target_temp=300.0),
            dt=0.001,
            initializer=[RecordingInitializer()],
            ensemble=RecordingEnsemble(),
        )

        sim.initialize()

        assert len(seen) == 1
        assert isinstance(seen[0], ResolvedSimulationContext)
        assert sim.conditions is seen[0]

    def test_initialize_calls_observers(self, mock_state, mock_context):
        """Test that initialize() calls observer.initialize().
        测试 initialize() 调用 observer.initialize()。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        observer = MockObserver()

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
            observers=[observer]
        )

        assert not observer.initialized
        sim.initialize()
        assert observer.initialized

    def test_initialize_accepts_function_observer(self, mock_state, mock_context):
        """Function observers do not need initialize/finalize hooks."""
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        calls = []

        def observer(sim):
            calls.append(sim.step_count)

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
            observers=[observer],
        )

        sim.initialize()
        sim.step()
        sim.finalize()

        assert calls == [1]

    def test_initialize_idempotent(self, mock_state, mock_context):
        """Test that calling initialize multiple times is safe.
        测试多次调用初始化是安全的。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        observer = MockObserver()

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
            observers=[observer]
        )

        sim.initialize()
        sim.initialize()
        # Should have called initialize() only once
        # 应该只调用一次 initialize()
        assert observer.initialized

    def test_initialize_validates_after_operator_extensions(self, mock_state_with_momentum):
        """Validation runs after operators add their state extensions.
        验证在操作符添加 state extension 之后运行。
        """
        context = SimulationContext(
            target_temp=300.0,
            target_stress=TargetStress.constant(
                {"x": 0.0, "y": 0.0, "z": 0.0},
                unit="bar",
            ),
        )
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig.iso(1.0),
            force_evaluator=force_evaluator(MockForceModel()),
        )
        sim = Simulation(
            state=mock_state_with_momentum,
            context=context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
        )

        sim.initialize()

        assert mock_state_with_momentum.has_extension("nh_thermostat")
        assert mock_state_with_momentum.has_extension("mttk_barostat")

    def test_initialize_reports_missing_required_extension(self, mock_state, mock_context):
        """Simulation initialization reports user-supplied extension gaps.
        Simulation 初始化会报告用户应提供但缺失的 extension。
        """
        ensemble = SpinLLG(force_evaluator(MockForceModel()))
        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
        )

        with pytest.raises(ValueError, match="Missing required state extensions"):
            sim.initialize()

    def test_initialize_reports_missing_force_property(self, mock_state, mock_context):
        """Simulation initialization reports unavailable force properties.
        Simulation 初始化会报告缺失的力场 property。
        """
        state = mock_state.copy()
        state.register_extension(SpinExtension(cp.ones_like(state.local.r)))
        ensemble = SpinLLG(force_evaluator(MockForceModel()))
        sim = Simulation(
            state=state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
        )

        with pytest.raises(ValueError, match="spin_torques"):
            sim.initialize()

        # No initializers or extension writers have run. Supply the missing
        # magnetic route and continue with the same state and simulation.
        from pydyn.forces.heisenberg_force import HeisenbergForceModel
        from pydyn.forces.properties import SPIN_TORQUES
        ensemble.force_evaluator.registry.register(SPIN_TORQUES, HeisenbergForceModel())
        sim.initialize()
        assert sim.step_count == 0

    def test_initialize_validates_coupled_target_schedules(
        self,
        mock_state_with_momentum,
    ):
        context = SimulationContext(
            target_temp=300.0,
            target_stress=TargetStress(
                {
                    "x": LinearRamp(0.0, 1.0, 0.0, 1.0),
                    "y": LinearRamp(0.0, 2.0, 0.0, 1.0),
                },
                unit="GPa",
            ),
        )
        ensemble = MTTKNPT(
            t_tau=0.1,
            barostat=BarostatConfig(("x", "y"), "xy", 1.0),
            force_evaluator=force_evaluator(MockForceModel()),
        )
        sim = Simulation(
            state=mock_state_with_momentum,
            context=context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
        )

        with pytest.raises(ValueError, match="identical target schedules"):
            sim.initialize()


class TestSimulationStep:
    """Test simulation stepping.
    测试模拟步进。
    """

    def test_step_increments_counters(self, mock_state, mock_context):
        """Test that step() increments time and step_count.
        测试 step() 增加时间和步数计数。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        dt = 0.001

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=dt,
            initializer=[],
            ensemble=ensemble
        )

        assert sim.time == 0.0
        assert sim.step_count == 0

        sim.step()

        assert abs(sim.time - dt) < 1e-15
        assert sim.step_count == 1

    def test_step_auto_initializes(self, mock_state, mock_context):
        """Test that step() calls initialize if not already done.
        测试 step() 在尚未初始化时调用初始化。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        init = MaxwellBoltzmannDistribution(target_temp=300.0)

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[init],
            ensemble=ensemble
        )

        array_module = cp
        assert array_module.allclose(mock_state.local.p, array_module.zeros((3, 3)))

        sim.step()

        # Should have initialized automatically
        # 应该自动初始化
        assert not array_module.allclose(mock_state.local.p, array_module.zeros((3, 3)))

    def test_step_calls_observers(self, mock_state, mock_context):
        """Test that step() calls all observers.
        测试 step() 调用所有观察者。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        observer1 = MockObserver()
        observer2 = MockObserver()

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
            observers=[observer1, observer2]
        )

        assert observer1.call_count == 0
        assert observer2.call_count == 0

        sim.step()

        assert observer1.call_count == 1
        assert observer2.call_count == 1

        sim.step()

        assert observer1.call_count == 2
        assert observer2.call_count == 2

    def test_runs_updater_after_md_and_before_observer(self, mock_state):
        events = []
        updater = EventUpdater(events)
        sim = Simulation(
            state=mock_state,
            context=SimulationContext(target_temp=300.0),
            dt=0.001,
            initializer=[],
            ensemble=EventEnsemble(events),
            updaters=[updater],
            observers=[EventObserver(events)],
        )

        sim.step()

        assert events == ["md", "updater:1", "observer:1"]
        assert updater.initialize_calls == 1

    def test_without_updaters_keeps_clock_behavior(self, mock_state):
        sim = Simulation(
            state=mock_state,
            context=SimulationContext(target_temp=300.0),
            dt=0.001,
            initializer=[],
            ensemble=RecordingEnsemble(),
        )

        sim.step()

        assert sim.step_count == 1
        assert sim.time == pytest.approx(0.001)
        assert sim.updaters == []


class TestSimulationRun:
    """Test simulation running.
    测试模拟运行。
    """

    def test_run_multiple_steps(self, mock_state, mock_context):
        """Test that run() executes correct number of steps.
        测试 run() 执行正确数量的步数。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble
        )

        nsteps = 5
        sim.run(nsteps)

        assert sim.step_count == nsteps
        assert abs(sim.time - nsteps * 0.001) < 1e-15

    def test_run_zero_steps(self, mock_state, mock_context):
        """Test that run(0) doesn't change state.
        测试 run(0) 不改变状态。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble
        )

        sim.run(0)

        assert sim.step_count == 0
        assert sim.time == 0.0

    def test_simulation_resolves_one_context_per_step(self, mock_state):
        context = SimulationContext(
            target_temp=300.0,
            target_stress=TargetStress(
                {"x": LinearRamp(0.0, 10.0, 0.0, 0.002)},
                unit="bar",
            ),
        )
        ensemble = RecordingEnsemble()
        sim = Simulation(
            state=mock_state,
            context=context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
        )

        sim.run(3)

        targets = [
            item.get_target_stress("x", "bar")
            for item in ensemble.contexts
        ]
        assert targets == pytest.approx([0.0, 5.0, 10.0])
        assert sim.conditions is ensemble.contexts[-1]

    def test_split_run_matches_single_run_schedule(self, mock_state):
        def make_simulation(state):
            ensemble = RecordingEnsemble()
            sim = Simulation(
                state=state,
                context=SimulationContext(
                    target_stress=TargetStress(
                        {"x": LinearRamp(-2.0, 4.0, 0.0, 0.005)},
                        unit="GPa",
                    )
                ),
                dt=0.001,
                initializer=[],
                ensemble=ensemble,
            )
            return sim, ensemble

        one, one_ensemble = make_simulation(mock_state.copy())
        split, split_ensemble = make_simulation(mock_state.copy())

        one.run(6)
        split.run(2)
        split.run(4)

        one_targets = [
            item.get_target_stress("x", "GPa")
            for item in one_ensemble.contexts
        ]
        split_targets = [
            item.get_target_stress("x", "GPa")
            for item in split_ensemble.contexts
        ]
        assert one_targets == pytest.approx(split_targets)
        assert one.step_count == split.step_count == 6


class TestSimulationFinalize:
    """Test simulation finalization.
    测试模拟最终化。
    """

    def test_finalize_calls_observers(self, mock_state, mock_context):
        """Test that finalize() calls observer.finalize().
        测试 finalize() 调用 observer.finalize()。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        observer = MockObserver()

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
            observers=[observer]
        )

        assert not observer.finalized
        sim.finalize()
        assert observer.finalized

    def test_finalize_all_observers(self, mock_state, mock_context):
        """Test that finalize() calls all observer finalizers.
        测试 finalize() 调用所有观察者的终结器。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        observer1 = MockObserver()
        observer2 = MockObserver()

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[],
            ensemble=ensemble,
            observers=[observer1, observer2]
        )

        sim.finalize()

        assert observer1.finalized
        assert observer2.finalized

    def test_finalize_calls_updater_finalize(self, mock_state):
        updater = EventUpdater([])
        sim = Simulation(
            state=mock_state,
            context=SimulationContext(target_temp=300.0),
            dt=0.001,
            initializer=[],
            ensemble=RecordingEnsemble(),
            updaters=[updater],
        )

        sim.initialize()
        sim.finalize()

        assert updater.finalize_calls == 1


class TestSimulationWorkflow:
    """Test complete simulation workflows.
    测试完整的模拟工作流。
    """

    def test_full_simulation_workflow(self, mock_state, mock_context):
        """Test a complete simulation: initialize -> run -> finalize.
        测试完整的模拟：初始化 -> 运行 -> 最终化。
        """
        force_model = MockForceModel()
        ensemble = VelocityVerlet(force_evaluator(force_model))
        observer = MockObserver()

        sim = Simulation(
            state=mock_state,
            context=mock_context,
            dt=0.001,
            initializer=[MaxwellBoltzmannDistribution(target_temp=300.0)],
            ensemble=ensemble,
            observers=[observer]
        )

        # Initialize
        # 初始化
        sim.initialize()
        assert observer.initialized

        # Run
        # 运行
        sim.run(3)
        assert sim.step_count == 3
        assert observer.call_count == 3

        # Finalize
        # 最终化
        sim.finalize()
        assert observer.finalized
