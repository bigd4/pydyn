"""A composable operator whose standalone and fused kernels share one IR."""
from ..._state_fields import effect_ids
from ..ensembles.base import Operator, _compiler_originals
from .ir import PointwiseProgram


class PointwiseOp(Operator):
    planning_mode = 'read_then_write'

    def __init__(self, program, *, label='PointwiseOp'):
        if type(program) is not PointwiseProgram or 'force' in program.reads:
            raise ValueError('PointwiseOp needs a state-only PointwiseProgram')
        if not isinstance(label, str):
            raise TypeError('label must be a string')
        self.program = program
        self.label = label
        self._compiled = None
        self._compiled_key = None

    @property
    def reads(self):
        return effect_ids(self.program.ordered_reads)

    @property
    def modifies(self):
        return effect_ids(self.program.writes)

    def apply(self, state, context, dt):
        import cupy as cp
        from .codegen import CompiledRegion, generate_source
        key = (generate_source([self.program]), cp.cuda.runtime.getDevice())
        if key != self._compiled_key:
            self._compiled = CompiledRegion([self.program])
            self._compiled_key = key
        self._compiled.launch(state, [dt])


_compiler_originals(PointwiseOp)
