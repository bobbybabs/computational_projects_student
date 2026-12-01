"""Hofstadter butterfly: spectrum as a function of the rational flux ratio p/q."""

import numpy as np


def rational_fluxes(max_q, min_ratio=0.0, max_ratio=1.0):
    """All coprime (p, q) with q <= max_q and min_ratio <= p/q <= max_ratio, sorted by p/q.

    Keep max_q moderate: the Hamiltonian dimension grows linearly with q.
    Returns (p, q, p_over_q) as arrays.
    """
    pairs = [
        (p, q)
        for q in range(1, max_q + 1)
        for p in range(max(int(np.ceil(q * min_ratio)), 1), int(np.floor(q * max_ratio)) + 1)
        if np.gcd(p, q) == 1
    ]
    pairs.sort(key=lambda pq: pq[0] / pq[1])
    p, q = (np.array(x, dtype=int) for x in zip(*pairs))
    return p, q, p / q


def butterfly(model, p_values, q_values, kz=0.0, max_l=10):
    """Eigenvalues (meV) of `model` for each (p, q). Returns a list of arrays."""
    return [
        np.linalg.eigvalsh(model.hamiltonian(int(p), int(q), kz=kz, max_l=max_l))
        for p, q in zip(p_values, q_values)
    ]
