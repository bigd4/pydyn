"""Real NEP/pyGAS: operator-program execution must follow op_list, not indices."""
import pytest
from ._frame import assert_frame_equal
from .test_resident_execution import factory, compare


def edit(sim, variant):
    ops = sim.ensemble.op_list
    if variant == 'generic_ensemble':
        from pydyn.dynamics.ensembles.base import Ensemble
        assembled = Ensemble()
        assembled.op_list = list(ops)
        assembled.barostat = sim.ensemble.barostat
        assembled.force_evaluator = sim.ensemble.force_evaluator
        sim.ensemble = assembled
    elif variant == 'split_momentum':
        op, _ = ops[3]; ops[3:4] = [(op,.2),(op,.3)]
    elif variant == 'split_position':
        op, _ = ops[4]; ops[4:5] = [(op,.4),(op,.6)]
    elif variant == 'split_drive':
        op, _ = ops[2]; ops[2:3] = [(op,.2),(op,.3)]
    elif variant == 'extra_thermostat':
        op, _ = ops[1]; ops[1:2] = [(op,.2),(op,.3)]
    elif variant == 'one_thermostat':
        del ops[8]
    elif variant == 'pressure_subloops':
        from pydyn.dynamics.ensembles.nhc import MTTKNPTBarostatOp
        ops[-1] = (MTTKNPTBarostatOp(sim.ensemble.barostat,ploop=2),.5)
    elif variant == 'zero_negative':
        op, _ = ops[4]; ops[4:5] = [(op,0.),(op,-.1),(op,1.1)]


@pytest.mark.parametrize('variant', ['standard','split_momentum','split_position','split_drive',
                                    'extra_thermostat','one_thermostat','pressure_subloops','zero_negative'])
def test_native_program_uses_actual_composition(factory, variant):
    reference, compiled = factory(), factory()
    for current in (reference,compiled): edit(current[0],variant)
    reference[0].initialize(); compiled[0].initialize()
    before=compiled[0].state.copy()
    report=compiled[0].prepare(backend='device')
    assert report['execution_type']=='resident', report
    instructions=compiled[0]._execution_plan.native_operator_program
    if variant == 'standard':
        assert len(instructions) == 14
    assert all(len(node.indices) == 1 for node in instructions)
    covered={i for n in instructions for i in n.indices}
    assert covered==set(range(len(compiled[0].ensemble.op_list)))
    assert_frame_equal(before, compiled[0].state)
    def forbidden(): raise AssertionError('Native program entered Python step')
    compiled[0].step=forbidden
    reference[0].run(4); compiled[0].run(2); compiled[0].run(2)
    compare(reference,compiled)
    assert compiled[0]._execution_plan.resident_execution.program.instruction_dispatches==4*len(instructions)


def test_native_program_checkpoint_and_layout_boundary(factory,tmp_path):
    reference, compiled = factory(ramp=True), factory(ramp=True)
    for current in (reference,compiled): edit(current[0],'split_position')
    compiled[0].prepare(backend='device')
    reference[0].run(3);compiled[0].run(3)
    path = compiled[0].save_checkpoint(tmp_path / "plan.npz")
    restored=factory(ramp=True);edit(restored[0],'split_position')
    restored[0].restore_checkpoint(path)
    assert restored[0]._execution_plan is None
    restored[0].prepare(backend='device')
    # Same-layout replacement at a public boundary is imported, never frozen.
    restored[0].state.local.p=restored[0].state.local.p.copy()
    reference[0].run(2);compiled[0].run(2);restored[0].run(2)
    compare(reference,compiled);compare(reference,restored)


def test_unknown_operator_is_an_explicit_fallback(factory):
    from pydyn.dynamics.ensembles.base import Operator
    calls=[]
    class Custom(Operator):
        reads = ()
        modifies = ()

        def apply(self,state,context,dt): calls.append(dt)
    sim,_,_=factory()
    sim.ensemble.op_list.insert(2,(Custom(),.5))
    report=sim.prepare(backend='device')
    assert report['execution_type']!='resident'
    assert any('no native NPT lowering' in r for r in report['fallbacks'])
    sim.run(2)
    assert calls==[sim.dt*.5]*2


def test_undeclared_writes_before_pressure_drive_stop_biased_npt(factory):
    from pydyn.dynamics.ensembles.base import Operator

    calls = []

    class LegacyRecorder(Operator):
        def apply(self, state, context, dt):
            calls.append(dt)

    sim, bias, _ = factory()
    sim.ensemble.op_list.insert(2, (LegacyRecorder(), .5))
    sim.prepare(backend='device')
    revision = bias.runtime.revision

    # Unknown writes mark geometry dirty. The first pressure drive then requests
    # a bias evaluation before the normal NPT position update.
    with pytest.raises(RuntimeError, match='Multiple force/geometry stages'):
        sim.run(1)
    assert calls == [sim.dt * .5]
    assert sim.step_count == bias.runtime.last_step == 0
    assert bias.runtime.revision == revision
    with pytest.raises(RuntimeError, match='fresh checkpoint restore'):
        sim.run(1)


def test_plan_coefficients_are_frozen_and_repreparable(factory):
    current=factory();sim=current[0]
    sim.prepare(backend='device')
    op,_=sim.ensemble.op_list[4];sim.ensemble.op_list[4]=(op,.9)
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)
    assert sim.step_count==0
    report=sim.prepare(backend='device')
    assert report['execution_type']=='resident'
    sim.run(1)


def test_malformed_native_program_is_rejected(factory):
    sim,_,_=factory();sim.prepare(backend='device')
    program=sim._execution_plan.resident_execution.program
    # An installed plan cannot be mutated behind the prepared structural guard.
    with pytest.raises(RuntimeError,match='replace'):
        program.configure_plan([[99.,-1.,0.,0.]],[],0,-1)


def test_configuration_override_is_not_hidden_by_legacy_specialization(factory,monkeypatch):
    sim,_,_=factory();config=sim.ensemble.barostat
    original=config.rate_tensor
    monkeypatch.setattr(config,'rate_tensor',lambda value:original(value))
    report=sim.prepare(backend='device')
    assert report['execution_type']=='fallback'
    assert not any('Native CUDA' in v for v in report['optimized'])


def test_class_configuration_change_invalidates_native_plan(factory,monkeypatch):
    sim,_,_=factory();sim.prepare(backend='device')
    cls=type(sim.ensemble.barostat);original=cls.coupled_values
    monkeypatch.setattr(cls,'coupled_values',lambda self,values:original(self,values))
    with pytest.raises(RuntimeError,match='prepare'):sim.run(1)
    assert sim.step_count==0


def test_original_sampling_retains_ensemble_validation(factory):
    sim, _, _ = factory()
    edit(sim, 'generic_ensemble')
    with pytest.raises(TypeError, match='built-in non-spin'):
        sim.prepare(backend='device')
