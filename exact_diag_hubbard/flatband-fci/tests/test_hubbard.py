from itertools import combinations
from math import comb

import numpy as np
import pytest

from flatband.bands import ChiralPi, Haldane
from flatband.hubbard import (Torus, build_sectors, coulomb, diagonalize, laughlin_sectors,
                              nearest_neighbour, sector_hamiltonian, zhang_das_sarma)

MODELS = [Haldane.optimal_flatness(), ChiralPi.optimal_flatness()]
POTENTIALS = [nearest_neighbour(1.0), coulomb(1.0), zhang_das_sarma(1.0)]


# ------------------------------------------------------------- independent reference
def real_space_hamiltonian(torus, potential, states, kinetic):
    """<s|H|t> computed in real space, independently of the momentum-space derivation.

    Band states phi_k(r) = u_a(k) exp(i k.r) / sqrt(N) on the actual sites r = R + tau_a;
    many-body states are Slater determinants in the real-space Fock basis, and the
    interaction (1/2) sum_{i != j} V(r_ij) n_i n_j is diagonal there (minimum image).
    """
    model, N = torus.model, torus.N
    A, tau = model.bravais, np.asarray(model.orbital_positions)
    a, b = np.divmod(np.arange(N), torus.n2)
    R = a[:, None] * A[0] + b[:, None] * A[1]
    sites = np.concatenate([R + tau[0], R + tau[1]])           # 2N sites: (cell, orbital)
    orbital = np.repeat([0, 1], N)
    phi = (torus.u[:, orbital] * np.exp(1j * torus.k @ sites.T)) / np.sqrt(N)   # (k, site)

    T1, T2 = torus.n1 * A[0], torus.n2 * A[1]
    images = np.array([m * T1 + l * T2 for m in range(-2, 3) for l in range(-2, 3)])
    diff = sites[:, None, :] - sites[None, :, :]
    r = np.linalg.norm(diff[:, :, None, :] + images, axis=-1).min(-1)
    nn = torus.nearest_neighbour_distance()
    with np.errstate(divide="ignore"):
        Vr = np.where(r > 1e-9, potential(np.maximum(r, 1e-12), nn), 0.0)

    n_elec = bin(int(states[0])).count("1")
    configs = list(combinations(range(2 * N), n_elec))
    E_int = np.array([0.5 * sum(Vr[i, j] for i in c for j in c if i != j) for c in configs])

    def slater(s):
        ks = [p for p in range(N) if (int(s) >> p) & 1]
        return np.array([np.linalg.det(phi[np.ix_(ks, list(c))]) for c in configs])

    S = np.array([slater(s) for s in states])                  # (states, configs)
    H = S.conj() @ (E_int[:, None] * S.T)
    occ = [[p for p in range(N) if (int(s) >> p) & 1] for s in states]
    return H + np.diag([kinetic * torus.energy[o].sum() for o in occ])


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("potential", POTENTIALS)
def test_matches_real_space_calculation(model, potential):
    torus = Torus(model, 2, 3, flux=(0.7, -0.3))
    W = torus.interaction_kernel(potential)
    for n_elec in (2, 3):
        for states in build_sectors(n_elec, torus)[:3]:
            H = sector_hamiltonian(states, torus, W, kinetic=0.5).toarray()
            ref = real_space_hamiltonian(torus, potential, states, kinetic=0.5)
            assert np.allclose(H, ref, atol=1e-10)


# ------------------------------------------------------------------- properties
@pytest.mark.parametrize("model", MODELS)
def test_hermitian(model):
    torus = Torus(model, 3, 4)
    W = torus.interaction_kernel(coulomb())
    for states in build_sectors(4, torus)[:4]:
        H = sector_hamiltonian(states, torus, W)
        assert abs(H - H.conj().T).max() < 1e-12


@pytest.mark.parametrize("model", MODELS)
def test_gauge_invariant_spectrum(model):
    """A random phase on every Bloch vector must not change any energy."""
    torus = Torus(model, 3, 4)
    states = build_sectors(4, torus)[2]
    e0 = np.linalg.eigvalsh(sector_hamiltonian(states, torus, torus.interaction_kernel(coulomb())).toarray())
    torus.u = torus.u * np.exp(2j * np.pi * np.random.default_rng(0).random((torus.N, 1)))
    e1 = np.linalg.eigvalsh(sector_hamiltonian(states, torus, torus.interaction_kernel(coulomb())).toarray())
    assert np.allclose(e0, e1)


def test_sectors_cover_hilbert_space():
    torus = Torus(Haldane.optimal_flatness(), 3, 4)
    sectors = build_sectors(4, torus)
    assert sum(len(s) for s in sectors) == comb(12, 4)
    for K, states in enumerate(sectors):
        for s in states[:10]:
            occ = [p for p in range(12) if (int(s) >> p) & 1]
            Ksum = torus.ij[occ].sum(0) % (3, 4)
            assert Ksum[0] * 4 + Ksum[1] == K


def test_no_interaction_gives_band_energies():
    model = Haldane.optimal_flatness()
    spec = diagonalize(model, 2, 2, 3, potential=lambda r, nn: 0 * r, kinetic=1.0, n_eig=20)
    torus = Torus(model, 2, 3)
    exact = sorted(torus.energy[list(c)].sum() for c in combinations(range(6), 2))
    found = sorted(e for row in spec.energies for e in row if np.isfinite(e))
    assert np.allclose(found, exact)


def test_full_flux_quantum_returns_spectrum():
    """Threading 2 pi through the torus maps the spectrum onto itself."""
    model = Haldane.optimal_flatness()
    a = diagonalize(model, 3, 3, 3, nearest_neighbour(2.0), n_eig=3)
    b = diagonalize(model, 3, 3, 3, nearest_neighbour(2.0), n_eig=3, flux=(2 * np.pi, 0.0))
    assert np.allclose(np.sort(a.energies.ravel()), np.sort(b.energies.ravel()))


def test_parallel_matches_serial():
    model = ChiralPi.optimal_flatness()
    a = diagonalize(model, 4, 3, 4, coulomb(), n_jobs=1)
    b = diagonalize(model, 4, 3, 4, coulomb(), n_jobs=2)
    assert np.allclose(a.energies, b.energies)


def test_laughlin_sectors():
    assert laughlin_sectors(8, 4, 6) == [(0, 0), (0, 2), (0, 4)]
    assert laughlin_sectors(6, 3, 6) == [(0, 3)] * 3
    assert laughlin_sectors(10, 5, 6) == [(0, 3), (0, 1), (0, 5)]
    with pytest.raises(ValueError):
        laughlin_sectors(4, 3, 6)
