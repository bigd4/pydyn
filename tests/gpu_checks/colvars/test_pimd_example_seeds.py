"""Exercise the random streams selected by the two user-facing PIMD examples."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import write

import pydyn
from tests.test_beadforce_batch import HarmonicModel


@pytest.mark.skipif(not cp.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("example", ["pimd-ensembles", "pimd-coordination-umbrella"])
def test_cli_seed_reproduces_independent_initial_and_pile_draws(example, monkeypatch, tmp_path):
    script = Path(__file__).resolve().parents[3] / "examples" / "dynamics" / example / "run.py"
    structure = tmp_path / "hydrogen.xyz"
    write(structure, Atoms("H2", positions=[[0, 0, 0], [0.95, 0, 0]], cell=[8]*3, pbc=True))
    model = tmp_path / "model.pt"
    torch.save(SimpleNamespace(cutoff=2.0), model)
    monkeypatch.setattr(pydyn, "OptimizedMiaoForceModel", lambda *args, **kwargs: HarmonicModel(cp))
    args = [str(script), "--structure", str(structure), "--model-file", str(model),
            "--beads", "4", "--steps", "1", "--seed", "123"]
    if example == "pimd-coordination-umbrella":
        args.extend(["--target", "1.0", "--sigma", "1.0"])
    monkeypatch.setattr(sys, "argv", args)
    main = runpy.run_path(str(script))["main"]

    default_rng = cp.random.default_rng
    draws = []

    class ObservedGenerator:
        def __init__(self, seed):
            self.generator = default_rng(seed)
            self.first = True

        def standard_normal(self, shape):
            values = self.generator.standard_normal(shape)
            if self.first:
                draws.append(values.get())
                self.first = False
            return values

    monkeypatch.setattr(cp.random, "default_rng", ObservedGenerator)
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    try:
        runs = []
        for _ in range(2):
            draws.clear()
            assert main() == 0
            # The initializer draws mode coordinates first. PILE constructs
            # its first generator for the opening thermostat half-step.
            initial, pile = draws[:2]
            assert initial.shape == pile.shape == (4, 2, 3)
            assert not np.array_equal(initial[1:], pile[1:])
            runs.append((initial, pile))
        np.testing.assert_array_equal(runs[0], runs[1])
    finally:
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision(precision)
