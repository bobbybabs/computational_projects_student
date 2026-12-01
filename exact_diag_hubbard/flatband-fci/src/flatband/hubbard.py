"""Interacting spinless fermions projected onto a flat Chern band: exact diagonalisation.

Model
-----
N_e electrons in the lower band of a two-band lattice model (`Haldane`, `ChiralPi`) on a
torus of n1 x n2 unit cells, interacting through a pair potential V(r) between lattice
sites. Writing gamma_k for the band operators and u(k) for the Bloch vectors,

  H = kinetic * sum_k eps(k) n_k
    + 1/(2N) sum_{q, k1, k2} W  gamma+_{k1+q} gamma+_{k2-q} gamma_{k2} gamma_{k1},

  W = sum_{alpha, beta} V_ab(q) lambda^a_q(k1) lambda^b_{-q}(k2),
  lambda^a_q(k) = u_a(k+q)^* u_a(k),
  V_ab(q) = sum_d V(|d|) exp(i q.d),  d = R + tau_b - tau_a over the torus (minimum image).

This is the exact projection of (1/2) sum_{i != j} V(r_ij) n_i n_j, so it is Hermitian
and gauge invariant by construction. Momenta k = ((i + f1)/n1) G1 + ((j + f2)/n2) G2 are
points of the Brillouin zone (f = flux / 2 pi threads a flux through the torus), and
k + q outside the zone is handled with the orbital embedding u(k + G) = D(G)^dagger u(k).

Algorithm
---------
States are bit-encoded integers (bit p = orbital k_p occupied, p = i * n2 + j) grouped by
total momentum; each sector Hamiltonian is assembled with vectorised bit operations,
including the Jordan-Wigner signs, and diagonalised with Lanczos (`eigsh`).
"""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations, permutations
from math import comb
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from .bands import TwoBandModel

MAX_ORBITALS = 64

# A pair potential: V(r, nearest-neighbour distance) -> energies, same shape as r.
Potential = Callable[[NDArray[np.float64], float], NDArray[np.float64]]


# =============================================================================
# Pair potentials
# =============================================================================
def nearest_neighbour(strength: float = 1.0) -> Potential:
    """V(r) = strength for nearest-neighbour sites, 0 otherwise (Neupert et al.)."""
    def V(r: NDArray[np.float64], nn_distance: float) -> NDArray[np.float64]:
        return np.where(np.isclose(r, nn_distance, atol=1e-6), strength, 0.0)
    V.label = f"nearest-neighbour, V1 = {strength}"
    return V


def coulomb(strength: float = 1.0) -> Potential:
    """V(r) = strength / r (2D Fourier transform 2 pi / q)."""
    def V(r: NDArray[np.float64], nn_distance: float) -> NDArray[np.float64]:
        return strength / r
    V.label = "Coulomb 1/r"
    return V


def zhang_das_sarma(thickness: float = 1.0, strength: float = 1.0) -> Potential:
    """V(r) = strength / sqrt(r^2 + l^2): Coulomb in a layer of thickness l.

    Its 2D Fourier transform is exactly 2 pi exp(-l q) / q (Zhang - Das Sarma form).
    """
    def V(r: NDArray[np.float64], nn_distance: float) -> NDArray[np.float64]:
        return strength / np.sqrt(r ** 2 + thickness ** 2)
    V.label = f"Zhang-Das Sarma, l = {thickness}"
    return V


# =============================================================================
# Lattice data on the torus
# =============================================================================
@dataclass
class Torus:
    """Grid of momenta, Bloch vectors and interaction matrix elements for one model."""

    model: TwoBandModel
    n1: int
    n2: int
    flux: tuple[float, float] = (0.0, 0.0)
    band: int = 0

    def __post_init__(self) -> None:
        n1, n2 = self.n1, self.n2
        self.N = n1 * n2
        if self.N > MAX_ORBITALS:
            raise ValueError(f"at most {MAX_ORBITALS} momenta are supported")
        G = self.model.reciprocal
        f1, f2 = np.asarray(self.flux, dtype=float) / (2 * np.pi)
        i, j = np.divmod(np.arange(self.N), n2)
        self.ij = np.stack([i, j], 1)                          # grid coordinates of k_p
        self.k = ((i + f1) / n1)[:, None] * G[0] + ((j + f2) / n2)[:, None] * G[1]
        self.u = self.model.eigenvectors(self.k)[:, :, self.band]   # gauge fixed once
        self.energy = self.model.bands(self.k)[:, self.band]

    # -------------------------------------------------------------- momentum algebra
    def shift(self, p: NDArray[np.int64], qi: NDArray[np.int64],
              qj: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Index of k_p + q and the reciprocal vector G with k_p + q = k_index + G."""
        i, j = self.ij[p, 0] + qi, self.ij[p, 1] + qj
        m1, m2 = np.floor_divide(i, self.n1), np.floor_divide(j, self.n2)
        index = (i % self.n1) * self.n2 + j % self.n2
        G = m1[..., None] * self.model.reciprocal[0] + m2[..., None] * self.model.reciprocal[1]
        return index, G

    def orbital_form_factors(self, sign: int = +1) -> NDArray[np.complex128]:
        """L[p, q, a] = u_a(k_p + s q)^* u_a(k_p) for every grid transfer q (s = sign)."""
        qi, qj = np.divmod(np.arange(self.N), self.n2)
        p = np.arange(self.N)[:, None]
        index, G = self.shift(p, sign * qi[None, :], sign * qj[None, :])
        u_kq = self.u[index] * self.model.embedding(G).conj()          # u(k + G) = D^+ u(k)
        return u_kq.conj() * self.u[:, None, :]

    def potential_matrix(self, V: Potential) -> NDArray[np.complex128]:
        """V_ab(q) = sum_d V(|d|) exp(i q.d) on the torus, shape (2, 2, N)."""
        A = self.model.bravais
        tau = np.asarray(self.model.orbital_positions)
        T1, T2 = self.n1 * A[0], self.n2 * A[1]
        a, b = np.divmod(np.arange(self.N), self.n2)
        R = a[:, None] * A[0] + b[:, None] * A[1]                       # cells of the torus
        images = np.array([m * T1 + l * T2 for m in range(-2, 3) for l in range(-2, 3)])
        qi, qj = np.divmod(np.arange(self.N), self.n2)
        q = (qi / self.n1)[:, None] * self.model.reciprocal[0] + \
            (qj / self.n2)[:, None] * self.model.reciprocal[1]

        d_all = (R[:, None, None, :] + tau[None, None, :, :] - tau[None, :, None, :])  # (N,a,b,2)
        cand = d_all[..., None, :] + images                                           # + images
        dist = np.linalg.norm(cand, axis=-1)
        best = np.argmin(dist, axis=-1)
        d = np.take_along_axis(cand, best[..., None, None], axis=-2)[..., 0, :]
        r = np.take_along_axis(dist, best[..., None], axis=-1)[..., 0]

        nn = self.nearest_neighbour_distance()
        with np.errstate(divide="ignore"):
            Vr = np.where(r > 1e-9, V(np.maximum(r, 1e-12), nn), 0.0)              # no self-interaction
        phase = np.exp(1j * np.einsum("nabx,qx->nabq", d, q))
        return np.einsum("nab,nabq->abq", Vr, phase)

    def nearest_neighbour_distance(self) -> float:
        A, tau = self.model.bravais, np.asarray(self.model.orbital_positions)
        cells = np.array([m * A[0] + l * A[1] for m in range(-2, 3) for l in range(-2, 3)])
        d = (cells[:, None, None, :] + tau[None, None, :] - tau[None, :, None]).reshape(-1, 2)
        r = np.linalg.norm(d, axis=-1)
        return r[r > 1e-9].min()

    def interaction_kernel(self, V: Potential) -> NDArray[np.complex128]:
        """W[k1, k2, q] = (1/2N) sum_ab V_ab(q) L_a(k1, +q) L_b(k2, -q)."""
        Vq = self.potential_matrix(V)
        Lp, Lm = self.orbital_form_factors(+1), self.orbital_form_factors(-1)
        return np.einsum("abq,kqa,lqb->klq", Vq, Lp, Lm) / (2 * self.N)


# =============================================================================
# Many-body basis
# =============================================================================
def _bit(p: NDArray) -> NDArray[np.uint64]:
    return np.left_shift(np.uint64(1), np.asarray(p, dtype=np.uint64))


def _count_below(states: NDArray[np.uint64], p: NDArray) -> NDArray[np.uint8]:
    return np.bitwise_count(states & (_bit(p) - np.uint64(1)))


def build_sectors(n_elec: int, torus: Torus) -> list[NDArray[np.uint64]]:
    """All n_elec-particle states, sorted, grouped by total momentum (K1, K2) in grid units."""
    N, n1, n2 = torus.N, torus.n1, torus.n2
    occ = np.fromiter((p for c in combinations(range(N), n_elec) for p in c),
                      dtype=np.int16, count=comb(N, n_elec) * n_elec).reshape(-1, n_elec)
    states = _bit(occ).sum(axis=1, dtype=np.uint64)
    K = torus.ij[occ].sum(axis=1)
    sector = (K[:, 0] % n1) * n2 + K[:, 1] % n2
    order = np.lexsort((states, sector))
    bounds = np.searchsorted(sector[order], np.arange(N + 1))
    return [states[order[bounds[s]:bounds[s + 1]]] for s in range(N)]


def laughlin_sectors(n_elec: int, n1: int, n2: int) -> list[tuple[int, int]]:
    """Total momenta (K1, K2) expected for the three Laughlin-like ground states at filling 1/3.

    They are the momenta of the three thin-torus (Tao-Thouless) configurations 100100...,
    010010..., 001001... of the orbitals taken in the order p = i * n2 + j used here; see
    Bernevig & Regnault, PRB 85, 075128 (2012) for the general counting rule. A necessary
    signature of a fractional Chern insulator, not a sufficient one.
    """
    if 3 * n_elec != n1 * n2:
        raise ValueError(f"filling 1/3 needs 3 * n_elec = n1 * n2, got {n_elec}, {n1} x {n2}")
    sectors = []
    for shift in range(3):
        i, j = np.divmod(shift + 3 * np.arange(n_elec), n2)
        sectors.append((int(i.sum() % n1), int(j.sum() % n2)))
    return sectors


# =============================================================================
# Hamiltonian
# =============================================================================
def sector_hamiltonian(states: NDArray[np.uint64], torus: Torus, W: NDArray[np.complex128],
                       kinetic: float = 1.0) -> sp.csr_matrix:
    """Sparse Hamiltonian of one momentum sector (rows = final states, columns = initial)."""
    states = np.asarray(states, dtype=np.uint64)
    D, N = len(states), torus.N
    bits = (states[:, None] >> np.arange(N, dtype=np.uint64)) & np.uint64(1)
    occ = np.nonzero(bits)[1].reshape(D, -1)
    n_elec = occ.shape[1]

    qi, qj = np.divmod(np.arange(N), torus.n2)
    plus = torus.shift(np.arange(N)[:, None], qi[None, :], qj[None, :])[0]     # k + q
    minus = torus.shift(np.arange(N)[:, None], -qi[None, :], -qj[None, :])[0]  # k - q
    one, source = np.uint64(1), np.arange(D)

    rows, cols, vals = [], [], []
    for a, b in permutations(range(n_elec), 2):          # ordered pairs: (k1, k2) and (k2, k1)
        k1, k2 = occ[:, a], occ[:, b]
        s1 = states & ~_bit(k1)
        emptied = s1 & ~_bit(k2)
        n_before = _count_below(states, k1) + _count_below(s1, k2)
        t1, t2 = plus[k1], minus[k2]                     # (D, N): final momenta for each q
        e = emptied[:, None]
        ok = ((t1 != t2) & ((e >> t1.astype(np.uint64)) & one == 0)
              & ((e >> t2.astype(np.uint64)) & one == 0))
        target = e | _bit(t1) | _bit(t2)
        n_after = _count_below(e, t2) + _count_below(e | _bit(t2), t1)
        sign = 1 - 2 * ((n_before[:, None] + n_after) % 2).astype(float)
        j = np.minimum(np.searchsorted(states, target), D - 1)
        ok &= states[j] == target
        amp = W[k1[:, None], k2[:, None], np.arange(N)[None, :]] * sign
        rows.append(j[ok]); cols.append(np.broadcast_to(source[:, None], ok.shape)[ok])
        vals.append(amp[ok])

    H = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(D, D)).tocsr() if rows else sp.csr_matrix((D, D), dtype=complex)
    if kinetic:
        H = H + sp.diags(kinetic * torus.energy[occ].sum(axis=1))
    return H.tocsr()


def lowest_eigenvalues(H: sp.csr_matrix, n_eig: int, dense_cutoff: int = 1500) -> NDArray[np.float64]:
    """The n_eig lowest eigenvalues of a Hermitian sparse matrix (NaN-padded)."""
    dim = H.shape[0]
    out = np.full(n_eig, np.nan)
    if dim == 0:
        return out
    if dim <= dense_cutoff or n_eig >= dim - 1:
        e = np.linalg.eigvalsh(H.toarray())[:n_eig]
    else:
        e = np.sort(spla.eigsh(H, k=n_eig, which="SA", return_eigenvectors=False).real)
    out[:len(e)] = e
    return out


# =============================================================================
# Driver
# =============================================================================
def sector_labels(n1: int, n2: int) -> list[str]:
    """Labels "(K1,K2)" of the total-momentum sectors, in the order s = K1 * n2 + K2."""
    if n1 <= 0 or n2 <= 0:
        raise ValueError(f"n1 and n2 must be > 0, got {n1}, {n2}")
    return [f"({s // n2},{s % n2})" for s in range(n1 * n2)]


def ground_manifold(energies: NDArray[np.float64], labels: list[str], size: int = 3) -> dict:
    """The `size` lowest levels over all sectors, their spread, and the gap to the next level.

    energies: (n_sectors, n_levels), NaN where a sector has fewer states. The result is only
    meaningful if n_levels >= size (all `size` lowest states could sit in one sector).
    """
    energies = np.asarray(energies, dtype=float)
    if energies.ndim != 2 or energies.shape[0] != len(labels):
        raise ValueError(f"energies must have shape ({len(labels)}, n_levels), got {energies.shape}")
    levels = sorted((e, label) for label, row in zip(labels, energies) for e in row if np.isfinite(e))
    if len(levels) <= size:
        raise ValueError(f"need more than {size} computed levels, got {len(levels)}")
    e = np.array([level[0] for level in levels])
    return {"sectors": [level[1] for level in levels[:size]], "energies": e[:size],
            "spread": float(e[size - 1] - e[0]), "gap": float(e[size] - e[size - 1])}


@dataclass
class Spectrum:
    """Lowest energies in every total-momentum sector."""

    model_name: str
    n_elec: int
    n1: int
    n2: int
    energies: np.ndarray            # (N, n_eig)
    dimensions: np.ndarray
    flux: tuple = (0.0, 0.0)
    info: dict = field(default_factory=dict)

    @property
    def labels(self) -> list[str]:
        return sector_labels(self.n1, self.n2)

    def levels(self) -> list[tuple[float, str]]:
        """All computed energies, sorted, with their sector labels: [(E, label), ...]."""
        out = [(e, lab) for lab, row in zip(self.labels, self.energies) for e in row
               if np.isfinite(e)]
        return sorted(out)

    def ground_manifold(self, size: int = 3) -> dict:
        """The `size` lowest levels, their spread, and the gap to the next level."""
        return ground_manifold(self.energies, self.labels, size)


def _solve(args: tuple) -> NDArray[np.float64]:
    states, torus, W, kinetic, n_eig = args
    return lowest_eigenvalues(sector_hamiltonian(states, torus, W, kinetic), n_eig)


def diagonalize(model: TwoBandModel, n_elec: int, n1: int, n2: int,
                potential: Potential | None = None, kinetic: float = 1.0, n_eig: int = 4,
                flux: tuple[float, float] = (0.0, 0.0), n_jobs: int = 1) -> Spectrum:
    """Lowest energies of n_elec electrons in the flat band of `model` on an n1 x n2 torus.

    potential : pair potential V(r) from this module (default: nearest_neighbour(1.0))
    kinetic   : weight of the band dispersion (0 = projected interaction only)
    flux      : (theta1, theta2) threaded through the torus, for spectral flow
    """
    t0 = perf_counter()
    potential = potential or nearest_neighbour(1.0)
    torus = Torus(model, n1, n2, tuple(flux))
    W = torus.interaction_kernel(potential)
    sectors = build_sectors(n_elec, torus)
    tasks = [(s, torus, W, kinetic, n_eig) for s in sectors]
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as pool:
            energies = list(pool.map(_solve, tasks))
    else:
        energies = [_solve(t) for t in tasks]
    return Spectrum(getattr(model, "name", "model"), n_elec, n1, n2, np.array(energies),
                    np.array([len(s) for s in sectors]), tuple(flux),
                    {"potential": getattr(potential, "label", "custom"), "kinetic": kinetic,
                     "runtime": perf_counter() - t0})


def spectral_flow(model: TwoBandModel, n_elec: int, n1: int, n2: int,
                  potential: Potential | None = None, kinetic: float = 1.0, n_eig: int = 3,
                  n_steps: int = 7, direction: int = 0,
                  n_jobs: int = 1) -> tuple[NDArray[np.float64], list[Spectrum]]:
    """Spectra while a flux 0 -> 2 pi is threaded along direction 0 or 1 of the torus.

    For a fractional Chern insulator at filling 1/3, the three ground states flow into
    each other and return to the start after 3 flux quanta, staying separated from the
    rest of the spectrum.
    """
    thetas = np.linspace(0, 2 * np.pi, n_steps)
    out = []
    for th in thetas:
        f = (th, 0.0) if direction == 0 else (0.0, th)
        out.append(diagonalize(model, n_elec, n1, n2, potential, kinetic, n_eig, f, n_jobs))
    return thetas, out
