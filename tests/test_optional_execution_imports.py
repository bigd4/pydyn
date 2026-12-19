"""Core MD works when optional integration and Torch imports are unavailable."""
from pathlib import Path
import subprocess
import sys


def test_core_execution_does_not_import_optional_stack():
    source = '''
import importlib.abc
import sys
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'mpi4py') or fullname.startswith(('pydyn.bias', 'cupyx.distributed')):
            raise AssertionError('Core execution imported optional stack: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
from ase.build import bulk
from pydyn import State, SimulationContext
from pydyn.dynamics import Simulation
from pydyn.dynamics.ensembles import VelocityVerlet
from pydyn.forces import ForceEvaluator, EMTForceModel
state = State().from_atoms(bulk('Cu', 'fcc', a=3.61, cubic=True))
evaluator = ForceEvaluator.from_model(EMTForceModel())
# Some CuPy builds load their NCCL extension during import. No communicator
# should be constructed by scope binding, preparation or ordinary reads.
nccl = sys.modules.get('cupy.cuda.nccl')
if nccl is not None:
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected NCCL setup")
    nccl.NcclCommunicator = forbidden
    nccl.get_unique_id = forbidden
else:
    sys.modules['cupy.cuda.nccl'] = None
sim = Simulation(state, SimulationContext(), .001, [], VelocityVerlet(evaluator))
assert sim.execution_boundaries[-1].event == 'publish_clock'
assert sim.prepare()['execution_scope'] == 'single_gpu'
assert sim.execution_scope == 'single_gpu'
assert state.local.n_owned == state.n_global == 4
assert state.local.r.shape == (4, 3) and state.box.shape == (3, 3)
sim.run(1)
assert sim.step_count == 1
assert not any(name.split('.')[0] in ('torch', 'mpi4py') or name.startswith(('pydyn.bias', 'cupyx.distributed'))
               for name in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', source],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
