"""Independent one-step reference for a split, zero-pressure anisotropic NPT run."""
from operator import attrgetter

import cupy as cp
import numpy as np

from pydyn import SimulationContext, TargetStress
from pydyn.constants import Constants
from pydyn.constraints import RemoveCOMMomentum
from pydyn.dynamics import BarostatConfig, MTTKNPT, Simulation


def split_simulation(state, evaluator):
    context = SimulationContext(300., TargetStress.constant(dict.fromkeys("xyz", 0.)),
                                constraints=[RemoveCOMMomentum()])
    ensemble = MTTKNPT(.05, BarostatConfig.aniso(.1), evaluator)
    ops = ensemble.op_list
    ops[-1][0].ploop = 2
    thermostat = ops[1][0]
    thermostat.tloop = 2
    ops[1:2] = [(thermostat, .2), (thermostat, .3)]
    return Simulation(state, context, .0005, [], ensemble)


_FIELDS = ("local.r", "local.p", "box", "mttk_barostat.box_p", "mttk_barostat.xi",
           "mttk_barostat.p_xi", "nh_thermostat.eta", "nh_thermostat.p_eta")


def snapshot(state):
    return tuple(cp.asnumpy(attrgetter(name)(state)) for name in _FIELDS)


def assert_frame(actual, reference, *, atol=1e-12):
    for name, value, expected in zip(_FIELDS, actual, reference, strict=True):
        np.testing.assert_allclose(value, expected, atol=atol, rtol=0., err_msg=name)


def _chain(momentum, mass, position, conjugate, inertia, dof, units, duration, loops):
    """Advance a three-link chain and re-reduce current momenta at each stage."""
    kt = Constants.kB * 300.
    root = 2. ** (1. / 3.)
    for weight in (1., -root, 1.) * loops:
        delta = weight / (2. - root) * duration / loops
        for order in (range(2, -1, -1), range(3)):
            twice_kinetic = np.sum(momentum**2 / mass) * units
            for j in order:
                drive = (twice_kinetic - dof * kt if j == 0
                         else conjugate[j - 1]**2 / inertia[j - 1] - kt)
                decay = np.exp(-.25 * delta * conjugate[j + 1] / inertia[j + 1])
                conjugate[j] = decay * (decay * conjugate[j] + .5 * delta * drive)
            if order.step < 0:
                position += delta * conjugate / inertia
                momentum *= np.exp(-delta * conjugate[0] / inertia[0])


def _affine(value, rate, source, dt):
    z = rate * dt
    ratio = np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0.)
    value[:] = value * np.exp(z) + dt * source * ratio


def reference_frames(state, force_and_virial, *, split=True):
    """Independent split or symmetric two-loop NPT, without PyDyn's program or kernels."""
    dt = .0005
    frame = snapshot(state)
    r, p, box, piston, xi, p_xi, eta, p_eta = frame
    mass = cp.asnumpy(state.local.m)[:, None]
    w = cp.asnumpy(state.mttk_barostat.W)
    pressure_mass = cp.asnumpy(state.mttk_barostat.R)
    thermal_mass = cp.asnumpy(state.nh_thermostat.Q)
    frames = []

    def record():
        frames.append(tuple(value.copy() for value in frame))

    def bath(fraction, loops):
        _chain(p, mass, eta, p_eta, thermal_mass, 3 * len(r) - 3, Constants.mv2_to_e,
               fraction * dt, loops)
        record()

    def drive(virial):
        kinetic = p.T @ (p / mass) * Constants.mv2_to_e
        piston[:] += .5 * dt * (np.diag(virial + kinetic) + np.trace(kinetic) / (3 * len(r)))
        record()

    def kick(force):
        rate = piston / w
        _affine(p, -rate - rate.mean() / len(r), Constants.e_to_mv2 * force, .5 * dt)
        record()

    _chain(piston, w, xi, p_xi, pressure_mass, 3, 1., .5 * dt, 1 if split else 2)
    record()
    if split:
        bath(.2, 2)
        bath(.3, 2)
    else:
        bath(.5, 2)
    force, virial = force_and_virial(r, box)
    drive(virial)
    kick(force)
    _affine(r, piston / w, p / mass, dt)
    record()
    box *= np.exp(dt * piston / w)
    record()
    force, virial = force_and_virial(r, box)
    kick(force)
    drive(virial)
    bath(.5, 1 if split else 2)
    _chain(piston, w, xi, p_xi, pressure_mass, 3, 1., .5 * dt, 2)
    record()
    p -= mass * p.sum(axis=0) / mass.sum()
    record()
    return frames
