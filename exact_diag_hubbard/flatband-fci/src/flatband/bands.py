"""Flat Chern bands: Haldane (honeycomb) and chiral-pi (square) tight-binding models.

Contents
--------
* Models     : `Haldane`, `ChiralPi` - Bloch Hamiltonians H(k) = d0(k) + d(k) . sigma,
               energies, eigenvectors and band projectors.
               `ExtendedHaldane` adds third- to fifth-neighbour hoppings;
               `DiracContinuum` is the massive Dirac fermion (no lattice).
* Grids      : `bz_grid` (the Brillouin zone as a parallelogram), `box_grid`, `band_path`.
* Flatness   : `bandwidth_and_gap`, `flatness_ratio` (full zone), `line_flatness_ratio`
               (one cut, as in the TPIVa report), `optimize_flatness`.
* Form factors: `form_factor_norm` (gauge invariant) and `FormFactorTable`
               (form factors in one fixed gauge, as needed for projected interactions).

Conventions
-----------
* Bands are sorted by energy: band 0 is the lower (flat) band.
* The Bloch phases contain the actual orbital positions tau_alpha ("atomic" convention,
  as in the report). Then H(k + G) = D(G)^dagger H(k) D(G) with D(G) = diag(e^{i G.tau}),
  and the eigenvectors satisfy u(k + G) = D(G)^dagger u(k).
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, minimize

SIGMA = np.array([
    [[1, 0], [0, 1]],
    [[0, 1], [1, 0]],
    [[0, -1j], [1j, 0]],
    [[1, 0], [0, -1]],
], dtype=complex)


# =============================================================================
# Models
# =============================================================================
class TwoBandModel:
    """Base class: subclasses define `d_vector`, `bravais`, `orbital_positions`."""

    name = "two-band model"
    bravais = None              # Bravais lattice vectors as rows (2 x 2)
    orbital_positions = None    # positions of the two orbitals in the unit cell (rows)
    zone_shape = None           # "hexagon" or "square", for plotting

    def d_vector(self, k: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return (d0, d) with shapes (...) and (..., 3) for momenta k of shape (..., 2)."""
        raise NotImplementedError

    @property
    def reciprocal(self) -> NDArray[np.float64]:
        """Reciprocal lattice vectors G1, G2 as rows: G_i . A_j = 2 pi delta_ij."""
        return 2 * np.pi * np.linalg.inv(self.bravais).T

    def hamiltonian(self, k: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Bloch Hamiltonians, shape (..., 2, 2)."""
        d0, d = self.d_vector(np.asarray(k, dtype=float))
        return d0[..., None, None] * SIGMA[0] + np.einsum("...i,ijk->...jk", d, SIGMA[1:])

    def bands(self, k: NDArray[np.float64]) -> NDArray[np.float64]:
        """Energies d0 -/+ |d|, shape (..., 2), ascending."""
        d0, d = self.d_vector(np.asarray(k, dtype=float))
        norm = np.linalg.norm(d, axis=-1)
        return np.stack([d0 - norm, d0 + norm], axis=-1)

    def eigenvectors(self, k: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Eigenvectors as columns, shape (..., 2, 2), ascending energy.

        Their phases are arbitrary: use them only in gauge-invariant combinations,
        or through `FormFactorTable`, which fixes the gauge once.
        """
        return np.linalg.eigh(self.hamiltonian(k))[1]

    def projector(self, k: NDArray[np.float64], band: int = 0) -> NDArray[np.complex128]:
        """Band projector P = (1 -/+ d_hat . sigma) / 2 (gauge invariant)."""
        _, d = self.d_vector(np.asarray(k, dtype=float))
        d_hat = d / np.linalg.norm(d, axis=-1, keepdims=True)
        sign = -1.0 if band == 0 else 1.0
        return 0.5 * (SIGMA[0] + sign * np.einsum("...i,ijk->...jk", d_hat, SIGMA[1:]))

    def embedding(self, G: NDArray[np.float64]) -> NDArray[np.complex128]:
        """D(G) = diag(exp(i G . tau)) as a vector of phases, so that u(k+G) = conj(D) * u(k)."""
        return np.exp(1j * np.asarray(G) @ np.asarray(self.orbital_positions).T)


class Haldane(TwoBandModel):
    """Haldane model on the honeycomb lattice, nearest-neighbour distance 1 (report, eq. 23).

    H(k) = 2 t2 cos(phi) sum_j cos(k.b_j) s0 + t1 sum_j [cos(k.a_j) s1 + sin(k.a_j) s2]
           + [M - 2 t2 sin(phi) sum_j sin(k.b_j)] s3

    a_j: nearest-neighbour vectors, b_j: next-nearest-neighbour vectors, M: sublattice
    mass (0 in the report). The bands are topological for |M| < 3 sqrt(3) t2 |sin(phi)|.
    """

    name = "Haldane (honeycomb)"
    zone_shape = "hexagon"
    a = np.array([[0.0, 1.0], [-np.sqrt(3) / 2, -0.5], [np.sqrt(3) / 2, -0.5]])
    b = np.array([a[1] - a[2], a[2] - a[0], a[0] - a[1]])
    bravais = np.array([[np.sqrt(3), 0.0], [np.sqrt(3) / 2, 1.5]])
    orbital_positions = np.array([[0.0, 0.0], -a[0]])            # sublattices A, B

    def __init__(self, t1: float = 1.0, t2: float = 0.3, phi: float = np.pi / 2,
                 mass: float = 0.0) -> None:
        self.t1, self.t2, self.phi, self.mass = t1, t2, phi, mass

    @classmethod
    def optimal_flatness(cls) -> "Haldane":
        """Neupert et al.: t2 = 1, t1 = 12 sqrt(3/43), cos(phi) = 3 sqrt(3/43)."""
        return cls(t1=12 * np.sqrt(3 / 43), t2=1.0, phi=np.arccos(3 * np.sqrt(3 / 43)))

    def d_vector(self, k: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        ka, kb = np.asarray(k) @ self.a.T, np.asarray(k) @ self.b.T
        d0 = 2 * self.t2 * np.cos(self.phi) * np.cos(kb).sum(-1)
        d = np.stack([
            self.t1 * np.cos(ka).sum(-1),
            self.t1 * np.sin(ka).sum(-1),
            self.mass - 2 * self.t2 * np.sin(self.phi) * np.sin(kb).sum(-1),
        ], axis=-1)
        return d0, d

    def high_symmetry_points(self) -> dict[str, NDArray[np.float64]]:
        G1, G2 = self.reciprocal
        return {"G": np.zeros(2), "K": (2 * G1 + G2) / 3, "M": (G1 + G2) / 2}


class ChiralPi(TwoBandModel):
    """Chiral-pi flux model on the square (checkerboard) lattice (report, eq. 31).

    Nearest neighbours a1 = (1, 0)/sqrt2, a2 = (0, 1)/sqrt2 with amplitude t1 e^{i pi/4};
    next-nearest neighbours x, y = (1, +-1)/sqrt2 with amplitudes +t2 and -t2.
    """

    name = "chiral-pi (square)"
    zone_shape = "square"
    a1, a2 = np.array([1 / np.sqrt(2), 0.0]), np.array([0.0, 1 / np.sqrt(2)])
    x, y = np.array([1.0, 1.0]) / np.sqrt(2), np.array([1.0, -1.0]) / np.sqrt(2)
    bravais = np.array([x, y])
    orbital_positions = np.array([[0.0, 0.0], a1])                 # sublattices A, B

    def __init__(self, t1: float = np.sqrt(2), t2: float = 1.0) -> None:
        self.t1, self.t2 = t1, t2

    @classmethod
    def optimal_flatness(cls) -> "ChiralPi":
        """Flattest band at t1 / t2 = sqrt(2)."""
        return cls(t1=np.sqrt(2), t2=1.0)

    def d_vector(self, k: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        k = np.asarray(k)
        c1, c2 = np.cos(k @ self.a1), np.cos(k @ self.a2)
        d = np.stack([
            np.sqrt(2) * self.t1 * (c1 + c2),
            np.sqrt(2) * self.t1 * (c2 - c1),
            2 * self.t2 * (np.cos(k @ self.x) - np.cos(k @ self.y)),
        ], axis=-1)
        return np.zeros(d.shape[:-1]), d

    def high_symmetry_points(self) -> dict[str, NDArray[np.float64]]:
        G1, G2 = self.reciprocal
        return {"G": np.zeros(2), "X": G1 / 2, "M": (G1 + G2) / 2}


def neighbour_vectors(bravais: NDArray[np.float64], offset: NDArray[np.float64],
                      distance: float, n_cells: int = 4) -> NDArray[np.float64]:
    """All vectors R + offset of length `distance`, R running over the Bravais lattice.

    bravais: lattice vectors as rows (2, 2); offset: (2,), the position of the target
    orbital relative to the starting one. Returns the vectors as rows, shape (n, 2).
    """
    if distance <= 0:
        raise ValueError(f"distance must be > 0, got {distance}")
    m = np.arange(-n_cells, n_cells + 1)
    i, j = (x.ravel() for x in np.meshgrid(m, m, indexing="ij"))
    vectors = i[:, None] * bravais[0] + j[:, None] * bravais[1] + np.asarray(offset, dtype=float)
    found = vectors[np.isclose(np.linalg.norm(vectors, axis=1), distance, atol=1e-8)]
    if len(found) == 0:
        raise ValueError(f"no lattice vector of length {distance} within {n_cells} cells")
    return found


class ExtendedHaldane(Haldane):
    """Haldane model with hoppings beyond second neighbours (TPIVa report, eqs. 32-37).

    On top of t1 (distance 1) and t2 e^{i phi} (distance sqrt 3):
      t3 e^{i phi3} : third neighbours,  A-B, distance 2       (3 per site, "4N" in the report)
      t4            : fourth neighbours, A-B, distance sqrt 7  (6 per site, "5N")
      t5            : fifth neighbours,  A-A and B-B, distance 3 (6 per site, "6N", real)
    The neighbour vectors are generated from the lattice, not typed in by hand.
    """

    name = "extended Haldane (honeycomb)"
    _ab = Haldane.orbital_positions[1] - Haldane.orbital_positions[0]
    c = neighbour_vectors(Haldane.bravais, _ab, 2.0)
    d = neighbour_vectors(Haldane.bravais, _ab, np.sqrt(7.0))
    p = neighbour_vectors(Haldane.bravais, np.zeros(2), 3.0)

    def __init__(self, t1: float = 1.0, t2: float = 0.3, phi: float = np.pi / 2,
                 t3: float = 0.0, t4: float = 0.0, t5: float = 0.0, phi3: float = 0.0,
                 mass: float = 0.0) -> None:
        super().__init__(t1, t2, phi, mass)
        self.t3, self.t4, self.t5, self.phi3 = t3, t4, t5, phi3

    def d_vector(self, k: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        d0, d = super().d_vector(k)
        k = np.asarray(k)
        # A -> B element of H(k): sum over displacements of t exp(i k.delta) = d1 - i d2
        h_ab = (self.t3 * np.exp(1j * (k @ self.c.T + self.phi3)).sum(-1)
                + self.t4 * np.exp(1j * (k @ self.d.T)).sum(-1))
        d0 = d0 + self.t5 * np.cos(k @ self.p.T).sum(-1)     # p already holds both +p and -p
        extra = np.stack([h_ab.real, -h_ab.imag, np.zeros_like(h_ab.real)], axis=-1)
        return d0, d + extra


class DiracContinuum(TwoBandModel):
    """Massive Dirac fermion in the continuum, H = kx s1 + ky s2 + m s3 (TPIVa report, eq. 43).

    There is no lattice, hence no Brillouin zone: the grid-based functions (`bz_grid`,
    `chern_number`, `flatness_ratio`) do not apply. The local geometry does, and it is
    known in closed form (`analytic_geometry`), which makes this a reference case.
    """

    name = "massive Dirac fermion (continuum)"

    def __init__(self, mass: float = 0.5) -> None:
        self.mass = mass

    def d_vector(self, k: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        k = np.asarray(k, dtype=float)
        d = np.stack([k[..., 0], k[..., 1], np.full(k.shape[:-1], float(self.mass))], axis=-1)
        return np.zeros(k.shape[:-1]), d

    def analytic_geometry(self, k: NDArray[np.float64],
                          band: int = 0) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Closed-form (Tr g, F) at momenta k (..., 2), with E = sqrt(k^2 + m^2):

        Tr g = (k^2 + 2 m^2) / (4 E^4),   F = +/- m / (2 E^3)  (lower / upper band),
        so that Tr g - |F| = (E - |m|)^2 / (4 E^4) >= 0, with equality only at k = 0.
        The curvature integrates to a half-integer "Chern number" +/- sgn(m) / 2.
        """
        if self.mass == 0:
            raise ValueError("the geometry is singular at k = 0 for mass = 0")
        if band not in (0, 1):
            raise ValueError(f"band must be 0 or 1, got {band}")
        k2 = np.sum(np.asarray(k, dtype=float) ** 2, axis=-1)
        energy = np.sqrt(k2 + self.mass ** 2)
        sign = 1.0 if band == 0 else -1.0
        return (k2 + 2 * self.mass ** 2) / (4 * energy ** 4), sign * self.mass / (2 * energy ** 3)


# =============================================================================
# Momentum grids
# =============================================================================
def bz_grid(model: TwoBandModel, n1: int, n2: int | None = None, endpoint: bool = False,
            centered: bool = False) -> tuple[NDArray[np.float64], float]:
    """k = (i/n1) G1 + (j/n2) G2 covering one Brillouin zone (a parallelogram).

    endpoint=True : (n1+1) x (n2+1) points including both edges (for plaquettes)
    centered=True : n1 x n2 cell midpoints (for integrals)
    Returns (k with shape (N1, N2, 2), area of one cell).
    """
    n2 = n1 if n2 is None else n2
    G = model.reciprocal

    def steps(n: int) -> NDArray[np.float64]:
        if centered:
            return (np.arange(n) + 0.5) / n
        return np.arange(n + 1) / n if endpoint else np.arange(n) / n

    i, j = np.meshgrid(steps(n1), steps(n2), indexing="ij")
    k = i[..., None] * G[0] + j[..., None] * G[1]
    return k, abs(np.linalg.det(G)) / (n1 * n2)


def box_grid(half_width: float, n: int = 201) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Cartesian square grid [-w, w]^2 for plots. Returns (kx, ky, k with shape (n, n, 2))."""
    kx = np.linspace(-half_width, half_width, n)
    KX, KY = np.meshgrid(kx, kx, indexing="xy")
    return kx, kx, np.stack([KX, KY], axis=-1)


def band_path(points: dict[str, NDArray[np.float64]], labels: list[str],
              n_per_segment: int = 100) -> tuple[NDArray[np.float64], NDArray[np.float64], list[float], list[str]]:
    """Straight segments through named points. Returns (k, distance, tick positions, labels)."""
    pts = [np.asarray(points[l], dtype=float) for l in labels]
    ks, dist, ticks, offset = [], [], [0.0], 0.0
    for p, q in zip(pts[:-1], pts[1:]):
        t = np.linspace(0, 1, n_per_segment, endpoint=False)
        ks.append(p + t[:, None] * (q - p))
        dist.append(offset + t * np.linalg.norm(q - p))
        offset += np.linalg.norm(q - p)
        ticks.append(offset)
    ks.append(pts[-1][None]); dist.append(np.array([offset]))
    return np.concatenate(ks), np.concatenate(dist), ticks, list(labels)


# =============================================================================
# Flatness
# =============================================================================
def bandwidth_and_gap(model: TwoBandModel, n: int = 120) -> tuple[float, float]:
    """(width of the lower band, indirect gap to the upper band) on an n x n grid of the zone.

    The gap is negative when the bands overlap in energy.
    """
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    k, _ = bz_grid(model, n)
    e = model.bands(k)
    return float(e[..., 0].max() - e[..., 0].min()), float(e[..., 1].min() - e[..., 0].max())


def flatness_ratio(model: TwoBandModel, n: int = 120, min_gap: float = 0.0) -> float:
    """Bandwidth of the lower band divided by the (indirect) gap, over the whole zone.

    Returns inf unless gap > min_gap. Width / gap alone is not a safe objective for an
    optimiser: it also tends to zero where an exactly flat band touches the other band
    (width and gap vanish together), so pass a `min_gap` when minimising.
    """
    width, gap = bandwidth_and_gap(model, n)
    return width / gap if gap > min_gap else np.inf


def line_flatness_ratio(model: TwoBandModel, direction: NDArray[np.float64], half_length: float,
                        n: int = 2001) -> float:
    """Width / gap evaluated only on the segment k = s * direction, |s| <= half_length.

    This is what the TPIVa report minimised (cuts through Gamma). It is a lower bound on
    the full-zone `flatness_ratio` and can be far below it.
    """
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (2,) or not np.any(direction):
        raise ValueError(f"direction must be a non-zero vector of shape (2,), got {direction}")
    if half_length <= 0:
        raise ValueError(f"half_length must be > 0, got {half_length}")
    s = np.linspace(-half_length, half_length, n)
    e = model.bands(s[:, None] * direction / np.linalg.norm(direction))
    gap = e[:, 1].min() - e[:, 0].max()
    return float((e[:, 0].max() - e[:, 0].min()) / gap) if gap > 0 else np.inf


def optimize_flatness(make_model: Callable[[NDArray[np.float64]], TwoBandModel],
                      x0: NDArray[np.float64], n: int = 90, min_gap: float = 0.0,
                      **kwargs) -> OptimizeResult:
    """Minimise the flatness ratio over model parameters (Nelder-Mead, a local search).

    make_model maps a parameter vector to a model; parameter sets with gap <= min_gap are
    rejected (see `flatness_ratio`). Returns scipy's OptimizeResult.
    """
    return minimize(lambda x: flatness_ratio(make_model(x), n, min_gap), x0,
                    method="Nelder-Mead", **kwargs)


# =============================================================================
# Form factors
# =============================================================================
def form_factor_norm(model: TwoBandModel, k: NDArray[np.float64], q: NDArray[np.float64],
                     band: int = 0) -> NDArray[np.float64]:
    """|<u(k+q)|u(k)>| from projectors: |lambda|^2 = Tr[P(k+q) P(k)] = (1 + d_hat.d_hat') / 2."""
    k = np.asarray(k, dtype=float)
    P, Pq = model.projector(k, band), model.projector(k + np.asarray(q), band)
    overlap = np.trace(Pq @ P, axis1=-2, axis2=-1).real
    return np.sqrt(np.clip(overlap, 0.0, 1.0))


class FormFactorTable:
    """Form factors lambda_q(k) = <u(k+q)|u(k)> on an n1 x n2 grid, in one fixed gauge.

    Grid momenta are k_ij = (i/n1) G1 + (j/n2) G2 and the flat index of k_ij is
    i * n2 + j. Transfers q are integer grid steps (qi, qj) of any size: when k + q
    leaves the zone, k + q = k' + G with k' on the grid, and u(k + q) = D(G)^dagger u(k')
    is used instead of a new diagonalisation, so all phases stay consistent.
    """

    def __init__(self, model: TwoBandModel, n1: int, n2: int | None = None, band: int = 0) -> None:
        n2 = n1 if n2 is None else n2
        self.model, self.n1, self.n2, self.band = model, n1, n2, band
        self.k, _ = bz_grid(model, n1, n2)
        self.u = model.eigenvectors(self.k)[..., :, band]          # gauge fixed here, once
        self.energy = model.bands(self.k)[..., band]

    def lam(self, qi: int, qj: int) -> NDArray[np.complex128]:
        """lambda_q(k) for every grid point k, shape (n1, n2)."""
        i = np.arange(self.n1)[:, None] + qi
        j = np.arange(self.n2)[None, :] + qj
        m1, m2 = np.broadcast_arrays(np.floor_divide(i, self.n1), np.floor_divide(j, self.n2))
        G = m1[..., None] * self.model.reciprocal[0] + m2[..., None] * self.model.reciprocal[1]
        u_kq = self.u[i % self.n1, j % self.n2] * self.model.embedding(G).conj()
        return np.sum(u_kq.conj() * self.u, axis=-1)
