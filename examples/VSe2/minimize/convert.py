import argparse
from pathlib import Path

from ase.io import read, write
import matplotlib.pyplot as plt
import numpy as np


EXAMPLE_DIR = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--indir", type=Path, default=EXAMPLE_DIR / "outputs")
parser.add_argument("--outdir", type=Path, default=EXAMPLE_DIR / "outputs")
args = parser.parse_args()
args.outdir.mkdir(parents=True, exist_ok=True)

frames = read(args.indir / "trajectory.xyz", ":")
magnetization = []
for frame in frames:
    frame.arrays["force"] = frame.info["spin"]
    magnetization.append(np.linalg.norm(frame.info["spin"].sum(0)) / len(frame) * 3)

write(args.outdir / "spin_traj.xyz", frames)
plt.plot(magnetization)
plt.savefig(args.outdir / "magnetization.png")
