"""Run one independent trajectory leg for the MC and sampling restart tests."""

import argparse
from functools import partial
from pathlib import Path

import cupy as cp
import numpy as np
from ase import Atoms

from pydyn.context import SimulationContext
from pydyn.dynamics import Simulation, TSPINNVT, VelocityVerlet
from pydyn.forces import ForceEvaluator
from pydyn.forces.emt_force import EMTForceModel
from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
from pydyn.forces.properties import FORCES, MAGNETIC_ENERGY, POTENTIAL_ENERGY, VIRIAL
from pydyn.mc import (
    CanonicalTarget, CartesianSpinMove, ForceEvaluatorEnergy,
    MetropolisSampler, MonteCarlo, MonteCarloUpdater,
)
from pydyn.state import CanonicalSpinExtension, State


def spin_system():
    atoms = Atoms("Fe3", positions=[[0, 0, 0], [5, 0, 0], [10, 0, 0]], cell=[20] * 3)
    state = State().from_atoms(atoms)
    state.register_extension(
        CanonicalSpinExtension(
            spins=cp.asarray([[0.2, -0.1, 0.05], [0.0, 0.0, 0.0], [-0.15, 0.08, 0.03]]),
            momenta=cp.asarray([[0.04, -0.02, 0.01], [0.0, 0.0, 0.0], [-0.03, 0.01, 0.02]]),
            inertias=cp.asarray([1.0, 2.0, 1.5]),
            active_mask=cp.asarray([True, False, True]),
        )
    )
    model = LandauHeisenbergForceModel(a=0.3, b=0.2, J=0.0)
    return state, ForceEvaluator.from_model(model)


def recorded_move(proposals, width=0.25):
    move = CartesianSpinMove(width)
    propose = move.propose

    def observe_proposal(state, conditions, rng):
        proposal = propose(state, conditions, rng)
        proposals.append(proposal)
        return proposal

    move.propose = observe_proposal
    return move


def make_mc(kind, proposals, history, *, attempts=None, changed=False):
    state, evaluator = spin_system()
    move = recorded_move(proposals, 0.20 if changed and kind == "mc" else 0.25)
    sampler = MetropolisSampler(
        [move], ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]), CanonicalTarget(), seed=23
    )
    context = SimulationContext(target_temp=300.0)

    def observe(driver):
        stats = sampler.statistics[move.name]
        history.append({
            "step": driver.step_count,
            "attempted": stats.attempted,
            "accepted": stats.accepted,
            "rejected": stats.rejected,
            "spins": cp.asnumpy(state.spin.spins),
            "spin_momenta": cp.asnumpy(state.spin.momenta),
        })

    if kind == "mc":
        state.register_extension(state.spin, name="spin_alias")
        return MonteCarlo(state, context, sampler, attempts_per_sweep=attempts,
                          observers=[observe]), sampler
    updater = MonteCarloUpdater(sampler, interval=2 if changed else 3, attempts=2)
    return Simulation(
        state, context, 0.0005, [], TSPINNVT(0.08, evaluator),
        observers=[observe], updaters=[updater],
    ), sampler


def run_mc(kind, leg, directory):
    proposals, history = [], []
    resuming = leg == "resume"
    attempts = 3 if resuming and kind == "mc" else None
    driver, sampler = make_mc(kind, proposals, history, attempts=attempts)
    checkpoint = directory / "checkpoint.npz"
    if resuming:
        driver.restore_checkpoint(checkpoint)
        assert driver.step_count == 7
        assert sampler.attempt_count == (17 if kind == "mc" else 4)
        assert history == proposals == []
        if kind == "mc":
            assert driver.state.spin_alias is driver.state.spin
        rejected, _ = make_mc(kind, [], [], attempts=attempts, changed=True)
        assert_rejected(rejected, checkpoint, ".width:" if kind == "mc" else ".interval:")
    steps = {"continuous": 13, "prefix": 7, "resume": 6}[leg]
    if kind == "mc" and not resuming:
        driver.run(4)
        driver.attempts_per_sweep = 3
        steps -= 4
    driver.run(steps)
    if leg == "prefix":
        driver.save_checkpoint(checkpoint)
    data = {key: np.stack([frame[key] for frame in history]) for key in history[0]}
    np.savez(directory / f"{leg}.npz", **data, **proposal_trace(proposals))


def proposal_trace(proposals):
    for proposal in proposals:
        assert proposal.status in ("committed", "reverted")
    return {
        "proposal_site": np.asarray([proposal.patches[0].index for proposal in proposals]),
        "proposal_spin": np.stack([cp.asnumpy(proposal.patches[0].new_value) for proposal in proposals]),
        "decision": np.asarray([proposal.status == "committed" for proposal in proposals]),
    }


def make_two_updaters(sharing, proposals):
    state, evaluator = spin_system()

    def sampler(seed, stream=None):
        return MetropolisSampler(
            [recorded_move(proposals)], ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
            CanonicalTarget(), seed=seed, random_stream=stream,
        )

    first = sampler(23)
    second = first if sharing == "sampler" else sampler(
        55, first.random_stream if sharing == "stream" else None,
    )
    driver = Simulation(
        state, SimulationContext(target_temp=300.0), 0.0005, [], TSPINNVT(0.08, evaluator),
        updaters=[MonteCarloUpdater(first, 1, 1), MonteCarloUpdater(second, 2, 1)],
    )
    return driver, (first, second)


def run_mc_owners(leg, directory):
    """Two cadences can share a sampler, just a stream, or neither."""
    layouts = ("independent", "sampler", "stream")
    traces = {}
    for sharing in layouts:
        checkpoint = directory / f"{sharing}.npz"
        proposals = []
        driver, samplers = make_two_updaters(sharing, proposals)
        if leg == "resume":
            for other in layouts:
                if other == sharing:
                    continue
                wrong, owners = make_two_updaters(other, [])
                spins = wrong.state.spin.spins.copy()
                seeds = [s.random_stream.seed for s in owners]
                assert_rejected(wrong, checkpoint, ".owners.")
                cp.testing.assert_array_equal(wrong.state.spin.spins, spins)
                assert [s.random_stream.seed for s in owners] == seeds
                assert all(s.attempt_count == 0 for s in owners)
            driver.restore_checkpoint(checkpoint)
            assert driver.step_count == 2 and not proposals
        spins, attempts = [], []
        for _ in range({"continuous": 6, "prefix": 2, "resume": 4}[leg]):
            driver.step()
            spins.append(cp.asnumpy(driver.state.spin.spins))
            attempts.append([s.attempt_count for s in samplers])
        if leg == "prefix":
            driver.save_checkpoint(checkpoint)
        assert len(proposals) == {"continuous": 9, "prefix": 3, "resume": 6}[leg]
        for name, values in proposal_trace(proposals).items():
            traces[f"{sharing}_{name}"] = values
        traces[f"{sharing}_spins"] = np.stack(spins)
        traces[f"{sharing}_attempts"] = np.asarray(attempts)
        driver.finalize()
    np.savez(directory / f"{leg}.npz", **traces)


def hydrogen_state():
    return State().from_atoms(Atoms(
        "H2", positions=[[0.35, 4.0, 4.0], [7.44, 4.0, 4.0]], cell=[8.0] * 3, pbc=True,
    ))


def make_metad(directory, leg, history, *, changed=False, legacy=False,
               changed_route=False, changed_weight=False, restrained=False):
    import torch

    from pydyn.bias import BiasedForceEvaluator, PyGASForceModel, SamplingConfig
    from pydyn.forces import LinearCombinationForceModel
    from pydyn.neighbors.small_cell_neighbor import SmallCellNeighborList
    from tests.gpu_checks.sampling.models import PairMetaD

    state = hydrogen_state()
    artifact = directory / "metad.pt"
    if leg == "continuous":
        torch.jit.save(torch.jit.script(PairMetaD().double().eval()), str(artifact))
    config = SamplingConfig(
        "metad", (1, 1), 1, 2.0, 4, history_capacity=16, deposit_interval=3 if changed else 2,
    )
    log_leg = "prefix" if leg == "resume" else leg
    bias = PyGASForceModel(
        artifact, config, SmallCellNeighborList(2.0), log_dir=directory / f"{log_leg}-sampling",
    )
    physical = EMTForceModel()
    if legacy:
        base = ForceEvaluator.from_model(physical)
        if changed_route:
            base.registry.register(FORCES, EMTForceModel())
        evaluator = BiasedForceEvaluator(base, bias)
        if changed_weight:
            evaluator.registry.default_model.set_weights({"physical": 1.0, "bias": 0.5})
    else:
        components = {"physical": physical}
        if restrained:
            from .physical_state import InitialFrameRestraint
            state.local.p = cp.asarray([[0.3, 0.2, 0.1], [-0.3, -0.2, -0.1]])
            components["restraint"] = InitialFrameRestraint()
        profile = LinearCombinationForceModel({**components, "bias": bias})
        evaluator = ForceEvaluator.from_model(profile)
    driver = Simulation(
        state, SimulationContext(), 0.0001, [], VelocityVerlet(evaluator), hooks=[bias],
    )

    def observe(sim):
        history.append({
            "step": sim.step_count,
            "r": cp.asnumpy(sim.state.local.r),
            "p": cp.asnumpy(sim.state.local.p),
            "deposits": bias.runtime.state["saved_cv_nums"].item(),
            "stored_cv": bias.runtime.state["cv_traj"].cpu().numpy().copy(),
            "cv": bias.runtime.current["cv_now"].cpu().numpy().copy(),
            "bias": bias.runtime.current["bias"].item(),
            "bias_force": cp.asnumpy(bias.results[FORCES]),
        })

    driver.attach(observe)
    return driver, bias


def make_umbrella(directory, leg, history, *, changed=False):
    from pydyn.bias.base.switch import LessThanCubic
    from pydyn.bias.centroid import CentroidBiasBeadEvaluator
    from pydyn.bias.colvar_log import ColvarLogger
    from pydyn.bias.colvars import CoordinationRestraint, MolecularCount, centroid_pairs
    from pydyn.dynamics import BeadForceEvaluator, PIMDNVT, RingPolymerInitializer
    from pydyn.state import RingPolymerExtension

    state = hydrogen_state()
    state.register_extension(RingPolymerExtension(P=4))
    physical = BeadForceEvaluator(
        ForceEvaluator.from_model(EMTForceModel()), (FORCES, POTENTIAL_ENERGY, VIRIAL),
    )
    cv = MolecularCount(state.local.r.shape[0], LessThanCubic(0.8, 1.1))
    forces = CentroidBiasBeadEvaluator(
        physical, CoordinationRestraint(cv, target=0.8 if changed else 1.0, kappa=0.02),
        pairs_provider=partial(centroid_pairs, cutoff=1.1),
    )
    driver = Simulation(
        state, SimulationContext(target_temp=300.0), 0.0002, [RingPolymerInitializer()],
        PIMDNVT(forces, tau=0.1, kind="cayley"), trajectory_seed=2026,
    )

    def observe(sim):
        history.append({
            "step": sim.step_count,
            "bead_r": cp.asnumpy(state.ring_polymer.bead_r),
            "bead_p": cp.asnumpy(state.ring_polymer.bead_p),
            **forces.last_evaluation(state),
        })

    driver.attach(observe)
    log_leg = "prefix" if leg == "resume" else leg
    driver.attach(ColvarLogger(directory / log_leg / "COLVAR", forces))
    return driver, forces


def assert_rejected(driver, checkpoint, field):
    initial_r = driver.state.local.r.copy()
    try:
        driver.restore_checkpoint(checkpoint)
    except ValueError as exc:
        assert field in str(exc), str(exc)
    else:
        raise AssertionError("Restore accepted an incompatible configuration")
    assert driver.step_count == 0
    assert driver.conditions is None
    cp.testing.assert_array_equal(driver.state.local.r, initial_r)


def run_bias(kind, leg, directory):
    history = []
    makers = {
        "metad": make_metad, "metad_legacy": partial(make_metad, legacy=True),
        "metad_restraint": partial(make_metad, restrained=True),
        "umbrella": make_umbrella,
    }
    make_driver = makers[kind]
    metad = kind.startswith("metad")
    driver, bias = make_driver(directory, leg, history)
    checkpoint = directory / "checkpoint.npz"
    if kind == "metad_restraint":
        restraint = driver.ensemble.force_evaluator.registry.default_model.components["restraint"]
        origin = driver.state.local.r.copy()
    if leg == "resume":
        driver.restore_checkpoint(checkpoint)
        if kind == "metad_restraint":
            assert restraint.imports == 1
            cp.testing.assert_array_equal(restraint.reference, origin)
            assert not cp.array_equal(driver.state.local.r, origin)
        rejected, _ = make_driver(directory, leg, [], changed=True)
        assert_rejected(
            rejected, checkpoint, ".deposit_interval:" if metad else ".target:",
        )
        if kind == "metad_legacy":
            rejected, _ = make_driver(directory, leg, [], changed_route=True)
            assert_rejected(rejected, checkpoint, ".physical_evaluator.routes:")
            rejected, _ = make_driver(directory, leg, [], changed_weight=True)
            assert_rejected(rejected, checkpoint, ".components[1][1]:")
        assert driver.step_count == 4
        assert history == []
        if metad:
            assert bias.runtime.last_step == 4
            assert bias.runtime.state["saved_cv_nums"].item() == 2
            assert bias.runtime.model_calls == 0
            with np.load(directory / "prefix.npz", allow_pickle=False) as prefix:
                np.testing.assert_array_equal(
                    bias.runtime.current["forces"].cpu().numpy(), prefix["bias_force"][-1],
                )
        else:
            with np.load(directory / "prefix.npz", allow_pickle=False) as prefix:
                for key, value in bias.last_evaluation(driver.state).items():
                    assert value == prefix[key][-1], key
    steps = {"continuous": 8, "prefix": 4, "resume": 4}[leg]
    driver.run(steps)
    if metad:
        assert bias.runtime.model_calls == steps + int(leg in ("continuous", "prefix"))
    if leg == "prefix":
        driver.save_checkpoint(checkpoint)
        if kind == "metad_restraint":
            assert restraint.exports == 1
    data = {key: np.stack([frame[key] for frame in history]) for key in history[0]}
    np.savez(directory / f"{leg}.npz", **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=(
        "mc", "embedded", "mc_owners", "metad", "metad_legacy", "metad_restraint", "umbrella",
    ))
    parser.add_argument("leg", choices=("continuous", "prefix", "resume"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.kind == "mc_owners":
        return run_mc_owners(args.leg, args.directory)
    runner = run_mc if args.kind in ("mc", "embedded") else run_bias
    runner(args.kind, args.leg, args.directory)


if __name__ == "__main__":
    main()
