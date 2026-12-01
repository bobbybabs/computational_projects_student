"""One-dimensional Hubbard chain: exact diagonalisation in real space (TPIVb report, section 2).

    H = -t sum_{<i,j>, s} (c+_{i,s} c_{j,s} + h.c.) + U sum_i n_{i,up} n_{i,down}

States are |up configuration> x |down configuration>, each configuration a bit pattern
(bit i = site i occupied). With all up operators ordered before all down operators, the
hopping of one spin species never picks up a sign from the other, so

    H = T_up (x) 1 + 1 (x) T_down + U * (number of doubly occupied sites),

and N_up, N_down are conserved separately. The chain is open by default, which is what
the report's Fig. 1 shows; `periodic=True` closes it into a ring.
"""

from itertools import combinations

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

MAX_SITES = 16


def _check_sites_and_filling(n_sites: int, n_particles: int) -> None:
    if not isinstance(n_sites, (int, np.integer)) or not isinstance(n_particles, (int, np.integer)):
        raise TypeError(f"n_sites and n_particles must be integers, got {n_sites!r}, {n_particles!r}")
    if not 1 <= n_sites <= MAX_SITES:
        raise ValueError(f"n_sites must lie in [1, {MAX_SITES}], got {n_sites}")
    if not 0 <= n_particles <= n_sites:
        raise ValueError(f"n_particles must lie in [0, n_sites = {n_sites}], got {n_particles}")


def configurations(n_sites: int, n_particles: int) -> NDArray[np.int64]:
    """All bit patterns with n_particles of n_sites bits set, sorted, shape (C(n_sites, n_particles),)."""
    _check_sites_and_filling(n_sites, n_particles)
    states = [sum(1 << i for i in occupied) for occupied in combinations(range(n_sites), n_particles)]
    return np.array(sorted(states), dtype=np.int64)


def bonds(n_sites: int, periodic: bool = False) -> list[tuple[int, int]]:
    """Nearest-neighbour bonds (i, j) with i < j. The ring is closed only for n_sites > 2,
    so that two sites are joined by a single bond."""
    pairs = [(i, i + 1) for i in range(n_sites - 1)]
    if periodic and n_sites > 2:
        pairs.append((0, n_sites - 1))
    return pairs


def hopping_matrix(states: NDArray[np.int64], n_sites: int, t: float = 1.0,
                   periodic: bool = False) -> sp.csr_matrix:
    """-t sum_<ij> (c+_i c_j + h.c.) for one spin species in the basis `states` (sorted)."""
    states = np.asarray(states, dtype=np.int64)
    if states.ndim != 1 or np.any(np.diff(states) <= 0):
        raise ValueError("states must be a sorted 1D array of distinct bit patterns")
    rows, cols, vals = [], [], []
    for i, j in bonds(n_sites, periodic):
        occupied_i, occupied_j = (states >> i) & 1, (states >> j) & 1
        movable = np.nonzero(occupied_i != occupied_j)[0]          # exactly one end occupied
        target = states[movable] ^ ((1 << i) | (1 << j))
        between = (states[movable] >> (i + 1)) & ((1 << (j - i - 1)) - 1)
        sign = 1 - 2 * (np.bitwise_count(between.astype(np.uint64)).astype(np.int64) % 2)
        rows.append(np.searchsorted(states, target))
        cols.append(movable)
        vals.append(-t * sign)
    if not rows:
        return sp.csr_matrix((len(states), len(states)))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(len(states), len(states)))


def chain_hamiltonian(n_sites: int, n_up: int, n_down: int, t: float = 1.0, U: float = 1.0,
                      periodic: bool = False) -> sp.csr_matrix:
    """Hubbard Hamiltonian in the (n_up, n_down) sector; basis index = i_up * D_down + i_down."""
    up, down = configurations(n_sites, n_up), configurations(n_sites, n_down)
    hop_up = hopping_matrix(up, n_sites, t, periodic)
    hop_down = hopping_matrix(down, n_sites, t, periodic)
    doubly_occupied = np.bitwise_count((up[:, None] & down[None, :]).astype(np.uint64)).ravel()
    return (sp.kron(hop_up, sp.identity(len(down))) + sp.kron(sp.identity(len(up)), hop_down)
            + sp.diags(U * doubly_occupied.astype(float))).tocsr()


def chain_spectrum(n_sites: int, n_electrons: int | None = None, t: float = 1.0, U: float = 1.0,
                   periodic: bool = False) -> NDArray[np.float64]:
    """All energies with n_electrons electrons (default: half filling), every S_z, sorted.

    Dense diagonalisation of each (n_up, n_down) sector: use n_sites <= 8.
    """
    n_electrons = n_sites if n_electrons is None else n_electrons
    if not 0 <= n_electrons <= 2 * n_sites:
        raise ValueError(f"n_electrons must lie in [0, {2 * n_sites}], got {n_electrons}")
    energies = []
    for n_up in range(max(0, n_electrons - n_sites), min(n_sites, n_electrons) + 1):
        H = chain_hamiltonian(n_sites, n_up, n_electrons - n_up, t, U, periodic)
        energies.append(np.linalg.eigvalsh(H.toarray()))
    return np.sort(np.concatenate(energies))


def degeneracies(energies: NDArray[np.float64], tol: float = 1e-8) -> list[tuple[float, int]]:
    """Group sorted energies closer than `tol`: [(energy, multiplicity), ...]."""
    energies = np.sort(np.asarray(energies, dtype=float))
    if energies.size == 0:
        raise ValueError("energies is empty")
    starts = np.r_[0, np.nonzero(np.diff(energies) > tol)[0] + 1, energies.size]
    return [(float(energies[a:b].mean()), int(b - a)) for a, b in zip(starts[:-1], starts[1:])]
