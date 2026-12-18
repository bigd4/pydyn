"""Host-only work and chain algebra for both P06 pressure tests at 300 K."""

import numpy as np


KT = 8.617333262145e-5 * 300.


def work(lengths, reference, target):
    """Differentiate the external work in logarithmic stretches of the cell."""
    mean = target.mean()
    dev = np.zeros(3)
    dev[:len(target)] = target - mean
    v0 = reference.prod()
    v = lengths.prod()
    strain = (lengths / reference)**2
    energy = mean * (v - v0) + v0 * dev @ (strain - 1) / 2
    gradient = mean * v + v0 * dev * strain
    return energy, np.diag(gradient)


def chain(momentum, masses, dof, position, conjugate, inertia, dt):
    """Host Yoshida composition for one thermostat half, including all three links."""
    w = 1 / (2 - np.cbrt(2))
    for h in np.array([w, 1 - 2*w, w]) * dt / 2:
        def kick(i):
            if i:
                force = conjugate[i-1]**2 / inertia[i-1] - KT
            else:
                force = np.sum(momentum**2 / masses) - dof * KT
            factor = np.exp(-h * conjugate[i+1] / (4 * inertia[i+1]))
            conjugate[i] = factor * (factor * conjugate[i] + h * force / 2)

        for i in (2, 1, 0):
            kick(i)
        position += h * conjugate / inertia
        momentum *= np.exp(-h * conjugate[0] / inertia[0])
        for i in (0, 1, 2):
            kick(i)
