"""Sample an unwrapped harmonic well with an exactly integrable finite-P volume law.

With u=V/V0, the potential per bead is sum_a k0*c_a*r_a²/(2u²)
+ A*kBT*(u + 1/u - 2); p_ext=kBT/V0. Every coordinate is integrated over
the real line. PBC enables isotropic cell dynamics, with no wrapping or cell
walls in the model. In Cartesian coordinates the normal-mode Gaussian integrals
already include the volume dependence: the density below uses dV. Specifically,

    rho_P(V) ∝ exp[-A(u + 1/u - 2) - u]
               * product_(a,j) [k0*c_a/u² + m*omega_j²]**(-1/2),

where omega_j = 2 P kBT/hbar sin(pi*j/P) and m*omega_j² is converted
to eV/Å². At one bead the product is proportional to u³.
"""

import argparse
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np

from pydyn import (
    FORCES, POTENTIAL_ENERGY, VIRIAL, ForceEvaluator, ForceModel,
    RingPolymerExtension, SimulationContext, State, TargetStress,
)
from pydyn.constants import Constants
from pydyn.dynamics import BarostatConfig, BeadForceEvaluator, MTTKNPT, PIMDMTKNPT, Simulation


TEMPERATURE = 100.0
MASS = 1.0
V0 = 64.0
A = 4.0
KT = Constants.kB * TEMPERATURE
K0 = MASS * (8 * KT / Constants.hbar)**2 * Constants.mv2_to_e
COEFFICIENTS = np.array([0.6, 1., 1.8])
TAU_P = 0.02
TAU_T = 0.015
PROPERTIES = (FORCES, POTENTIAL_ENERGY, VIRIAL)


class VolumeWell(ForceModel):
    implemented_properties = PROPERTIES
    cache_state_fields = frozenset({"box", "r"})
    cache_context_fields = frozenset()

    def __init__(self):
        super().__init__()
        self.axis_k0 = cp.asarray(K0 * COEFFICIENTS)
        self.identity = cp.eye(3)

    def compute(self, state, context, properties):
        # One isotropically evolving box; keep the determinant for general row bases.
        u = state.volume / V0
        atoms = state.local if isinstance(state, State) else state
        r = atoms.r
        kr = r * (self.axis_k0 / u**2)
        kr2 = cp.sum(r * kr)
        # Explicit -V*dU/dV at fixed Cartesian bead positions is isotropic.
        explicit = kr2 - A * KT * (u - 1 / u)
        self.results = {FORCES: -kr,
                        POTENTIAL_ENERGY: kr2 / 2 + A * KT * (u + 1 / u - 2),
                        VIRIAL: -r.T @ kr + explicit * self.identity}


def reference(beads):
    """Separate Gaussian integral per Cartesian component and cyclic spring mode."""
    u = np.linspace(.02, 12., 23961)
    omega = 2 * beads * KT / Constants.hbar * np.sin(np.pi * np.arange(beads) / beads)
    springs = MASS * omega**2 * Constants.mv2_to_e
    stiffness = (K0 * COEFFICIENTS / u[:, None]**2)[:, :, None] + springs
    log_weight = -A * (u + 1/u - 2) - u - .5 * np.log(stiffness).sum(axis=(1, 2))
    w = np.exp(log_weight - np.max(log_weight))
    grid = u * V0
    cumulative = np.concatenate(([0.], np.cumsum((w[:-1] + w[1:]) * np.diff(grid) / 2)))

    def expectation(values):
        weighted = w * values
        areas = np.diff(grid) * (weighted[1:] + weighted[:-1]) / 2
        return np.sum(areas) / cumulative[-1]

    mean = expectation(grid)
    sd = np.sqrt(expectation((grid - mean)**2))
    return dict(reference_grid=grid, reference_cdf=cumulative / cumulative[-1],
                reference_mean=mean, reference_sd=sd)


def make_simulation(seed, dt, initial_ratio, *, beads=4, classical=False):
    """Initialize canonical rings conditional on user-selected starting volumes."""
    if beads <= 0 or (classical and beads != 1):
        raise ValueError("a classical run requires one bead, a ring at least one")
    if initial_ratio <= 0 or dt <= 0:
        raise ValueError("initial volume ratio and dt must be positive")
    rng = np.random.default_rng(seed)
    ring_diff = np.eye(beads) - np.roll(np.eye(beads), 1, axis=1)
    spring = MASS * (beads * KT / Constants.hbar)**2 * Constants.mv2_to_e
    r = np.empty((beads, 1, 3))
    for axis, coefficient in enumerate(COEFFICIENTS):
        stiffness = (K0 * coefficient / initial_ratio**2 * np.eye(beads)
                     + spring * ring_diff.T @ ring_diff)
        r[:, 0, axis] = (np.sqrt(beads * KT) * np.linalg.solve(
            np.linalg.cholesky(stiffness).T, rng.normal(size=beads)))
    p = rng.normal(size=r.shape) * np.sqrt(MASS * KT * beads * Constants.e_to_mv2)
    state = State(cp.asarray(r.mean(axis=0)), cp.asarray(p.mean(axis=0)), cp.array([MASS]),
                  cp.eye(3) * (V0 * initial_ratio)**(1/3), cp.array([1]), cp.ones(3, dtype=bool))
    evaluator = ForceEvaluator.from_model(VolumeWell())
    config = BarostatConfig.iso(TAU_P)
    if classical:
        ensemble = MTTKNPT(TAU_T, config, evaluator)
    else:
        state.register_extension(RingPolymerExtension(cp.asarray(r), cp.asarray(p), T_ref=TEMPERATURE))
        state.ring_polymer.sync_from_beads(state)
        ensemble = PIMDMTKNPT(BeadForceEvaluator(evaluator, PROPERTIES), config,
                               kind="cayley", tau_t=TAU_T, seed=seed + 1000000)
    context = SimulationContext(TEMPERATURE, TargetStress(dict.fromkeys("xyz", KT / V0), unit="eV/A^3"))
    return Simulation(state, context, dt, [], ensemble)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--initial-ratio", type=float, required=True)
    parser.add_argument("--dt", type=float, default=.001, help="ps")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--burn", type=int, default=1600, help="integration steps")
    parser.add_argument("--stride", type=int, default=4, help="integration steps")
    parser.add_argument("--beads", type=int, default=4)
    parser.add_argument("--classical", action="store_true")
    args = parser.parse_args()
    if not (0 <= args.burn < args.steps and args.stride > 0
            and args.burn % args.stride == args.steps % args.stride == 0):
        parser.error("require 0 <= burn < steps and burn/steps divisible by positive stride")
    if args.out.suffix != ".npz" or args.out.exists():
        parser.error("--out must name a new .npz file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    exact = reference(args.beads)
    sim = make_simulation(args.seed, args.dt, args.initial_ratio, beads=args.beads, classical=args.classical)
    volumes = []
    sim.attach(lambda current: volumes.append(float(current.state.volume)), interval=args.stride)
    start = time.monotonic()
    temporary = args.out.with_suffix(".tmp.npz")
    sim.initialize()
    print(f"output={args.out} target_mean={exact['reference_mean']:.8f} Å³", flush=True)
    while sim.step_count < args.steps:
        chunk = min(100 * args.stride, args.steps - sim.step_count)
        sim.run(chunk)
        np.savez(temporary, volume=np.asarray(volumes), dt_ps=args.dt, stride=args.stride,
                 burn_samples=args.burn // args.stride, seed=args.seed, beads=args.beads,
                 classical=args.classical, initial_ratio=args.initial_ratio, target_steps=args.steps,
                 completed_steps=sim.step_count, temperature_K=TEMPERATURE, V0=V0, A=A, k0=K0,
                 mass_amu=MASS, coefficients=COEFFICIENTS, tau_p_ps=TAU_P, tau_t_ps=TAU_T, **exact)
        temporary.replace(args.out)
        print(json.dumps(dict(step=sim.step_count, mean_so_far=np.mean(volumes),
                              seconds=time.monotonic()-start)), flush=True)


if __name__ == "__main__":
    main()
