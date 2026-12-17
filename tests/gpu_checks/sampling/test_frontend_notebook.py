"""Exercise the shipped notebook on a real GPU."""
import json
import os
from pathlib import Path
import sys

import pytest


def test_frontend_notebook_preserves_log_open_failure(tmp_path, monkeypatch):
    """A directory passed as the log and summary filename fails twice."""
    import cupy as cp
    from pydyn.observers import Observer, TableLogger

    class Summary(Observer):
        finalized = False

        def finalize(self):
            self.finalized = True
            tmp_path.write_text("Finished")

    pytest.importorskip('matplotlib')
    root = Path(__file__).resolve().parents[3]
    notebook = json.loads((root / 'examples/notebooks/md_frontend.ipynb').read_text())
    cells = {cell['id']: ''.join(cell['source']) for cell in notebook['cells']}
    monkeypatch.chdir(tmp_path)
    namespace = {}
    for name in ('imports', 'parameters', 'forces', 'assembly', 'callbacks'):
        exec(cells[name], namespace)
    sim = namespace['sim']
    summary = Summary()
    sim.observers.extend([summary, TableLogger(tmp_path, {})])

    previous = cp.random.get_random_state()
    try:
        cp.random.set_random_state(cp.random.RandomState())
        with pytest.raises(OSError, match="Failed to open log file") as error:
            exec(cells['run'], namespace)
    finally:
        cp.random.set_random_state(previous)
    assert str(tmp_path) in str(error.value)
    assert summary.finalized
    assert sim.step_count == 0


@pytest.mark.parametrize('profile', ['emt', 'nep_sampling'])
def test_frontend_notebook_run_all(profile, tmp_path):
    nbformat = pytest.importorskip('nbformat')
    NotebookClient = pytest.importorskip('nbclient').NotebookClient
    AsyncKernelManager = pytest.importorskip('jupyter_client').AsyncKernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    pytest.importorskip('ipykernel')
    root = Path(__file__).resolve().parents[3]
    notebook = nbformat.read(root / 'examples/notebooks/md_frontend.ipynb', as_version=4)
    nbformat.validate(notebook)
    assert all(not cell.get('outputs') and cell.get('execution_count') is None
               for cell in notebook.cells if cell.cell_type == 'code')
    settings = {}
    if profile == 'nep_sampling':
        model = os.getenv('PYDYN_PAIRS_MODEL')
        library = os.getenv('PYDYN_PAIRS_LIBRARY')
        if not model or not library:
            pytest.skip('Set PYDYN_PAIRS_MODEL and PYDYN_PAIRS_LIBRARY')
        pytest.importorskip('pydyn.dynamics._native_device')
        import torch
        from ase.build import bulk
        from ase.io import write
        from examples.nep_sampling import MeanDistanceUmbrella
        from pydyn.forces import NEPForceModel
        symbols = NEPForceModel(model, library=library).symbols
        if symbols == ['Si']:
            atoms = bulk('Si', 'diamond', a=5.43, cubic=True) * (4, 4, 4)
        elif {'Ga', 'N'}.issubset(symbols):
            atoms = bulk('GaN', 'wurtzite', a=3.19, c=5.19) * (5, 5, 3)
        else:
            pytest.skip('The notebook fixture requires Si or Ga/N NEP weights')
        structure = tmp_path / 'structure.xyz'
        write(structure, atoms)
        artifact = tmp_path / 'original.pt'
        torch.jit.save(torch.jit.script(MeanDistanceUmbrella(2., .2)), str(artifact))
        config = tmp_path / 'sampling.json'
        config.write_text(json.dumps(dict(mode='static', cv_size=1, neighbor_rc=3.,
                                          max_neighbors=64, log_interval=5)))
        settings = dict(STRUCTURE=structure, NEP_MODEL=Path(model).resolve(),
                        NEP_LIBRARY=Path(library).resolve(), PYGAS_MODEL=artifact,
                        SAMPLING_CONFIG=config)
    for cell in notebook.cells:
        if cell.get('id') == 'parameters':
            cell.source = cell.source.replace('PROFILE = "emt"', f'PROFILE = {profile!r}')
            for name, path in settings.items():
                cell.source += f'\n{name} = Path({str(path)!r})\n'
    # Use this exact Python environment, not a user's unrelated default kernel.
    kernels = tmp_path / 'kernels'
    spec = kernels / 'pydyn-test'
    spec.mkdir(parents=True)
    (spec / 'kernel.json').write_text(json.dumps({
        'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'PyDyn test', 'language': 'python',
        'env': {'PYTHONPATH': str(root)},
    }))
    manager = AsyncKernelManager(
        kernel_name='pydyn-test',
        kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]),
    )
    # The extra assertion cell is validation only, not part of the shipped example.
    notebook.cells.append(nbformat.v4.new_code_cell('''
assert sim.step_count == STEPS
assert len(records) == STEPS // OBSERVE_EVERY
assert (OUTPUT / "thermo.csv").is_file()
assert (OUTPUT / "final.xyz").is_file()
assert (OUTPUT / "thermodynamics.png").is_file()
assert sim._execution_plan is None
from pydyn.checkpoint import read_checkpoint_frame
assert read_checkpoint_frame(OUTPUT / "checkpoint.npz").step == STEPS
if PROFILE == "nep_sampling":
    assert report["execution_type"] == "resident", report
    assert bias.runtime.last_step == STEPS
'''))
    client = NotebookClient(notebook, km=manager, timeout=300,
                            resources={'metadata': {'path': str(tmp_path)}})
    try:
        client.execute()
    finally:
        nbformat.write(notebook, tmp_path / f'{profile}.executed.ipynb')
