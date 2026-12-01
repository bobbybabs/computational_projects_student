"""Quantum geometry of a band: Berry curvature, quantum metric, Chern number, trace condition.

The quantum geometric tensor of band n is

    G_ij(k) = <d_i u|(1 - |u><u|)|d_j u> = g_ij(k) - (i/2) F_ij(k),

with g the quantum (Fubini-Study) metric and F the Berry curvature
(convention: A = i<u|grad u>, F = d_x A_y - d_y A_x). Both are gauge invariant,
and this module computes them without ever fixing the phase of |u>:

* `quantum_geometry`  - from finite differences of the band projector P(k):
                        G_ij = Tr[P d_i P d_j P]. Works for any number of bands.
* `d_vector_geometry` - closed form for two bands H = d0 + d.sigma:
                        g_ij = (1/4) d_i d_hat . d_j d_hat,
                        F = +/- (1/2) d_hat . (d_x d_hat x d_y d_hat) (lower/upper band).
* `fhs_berry_flux`    - Fukui-Hatsugai-Suzuki: Berry phase of normalised overlaps around
                        each plaquette. The total is exactly 2 pi x (Chern number).

For every band and every k, Tr g(k) >= |F(k)|. "Ideal" bands, which saturate this
everywhere, behave like Landau levels; `trace_condition` measures the deviation.

Why not differentiate the angles theta_k, phi_k of d_hat? phi_k = atan2(d_y, d_x) jumps
by 2 pi along branch cuts and is undefined at the poles of d_hat; finite differences
of it diverge along lines. The projector and d_hat are smooth everywhere.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from .bands import TwoBandModel, bz_grid


# =============================================================================
# Local geometry
# =============================================================================
def _derivatives(f: Callable[[NDArray[np.float64]], NDArray], k: NDArray[np.float64], dk: float) -> tuple[NDArray, NDArray]:
    """Central finite differences of f along k_x and k_y."""
    k = np.asarray(k, dtype=float)
    ex, ey = np.array([dk, 0.0]), np.array([0.0, dk])
    return (f(k + ex) - f(k - ex)) / (2 * dk), (f(k + ey) - f(k - ey)) / (2 * dk)


def quantum_geometry(model: TwoBandModel, k: NDArray[np.float64], band: int = 0,
                     dk: float = 1e-4) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Quantum metric g (..., 2, 2) and Berry curvature F (...) at momenta k (..., 2)."""
    P = model.projector(k, band)
    dP = _derivatives(lambda q: model.projector(q, band), k, dk)
    G = np.empty(P.shape[:-2] + (2, 2), dtype=complex)
    for i in range(2):
        for j in range(2):
            G[..., i, j] = np.trace(P @ dP[i] @ dP[j], axis1=-2, axis2=-1)
    return G.real, -2 * G[..., 0, 1].imag


def d_vector_geometry(model: TwoBandModel, k: NDArray[np.float64], band: int = 0,
                      dk: float = 1e-4) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Same as `quantum_geometry`, from the closed-form two-band expressions."""
    def d_hat(q: NDArray[np.float64]) -> NDArray[np.float64]:
        _, d = model.d_vector(q)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    n = d_hat(np.asarray(k, dtype=float))
    nx, ny = _derivatives(d_hat, k, dk)
    g = 0.25 * np.stack([
        np.stack([np.sum(nx * nx, -1), np.sum(nx * ny, -1)], -1),
        np.stack([np.sum(ny * nx, -1), np.sum(ny * ny, -1)], -1),
    ], -2)
    F = (1.0 if band == 0 else -1.0) * 0.5 * np.sum(n * np.cross(nx, ny), -1)
    return g, F


def metric_trace(model: TwoBandModel, k: NDArray[np.float64], band: int = 0) -> NDArray[np.float64]:
    """Tr g(k)."""
    g, _ = quantum_geometry(model, k, band)
    return g[..., 0, 0] + g[..., 1, 1]


def berry_curvature(model: TwoBandModel, k: NDArray[np.float64], band: int = 0) -> NDArray[np.float64]:
    """F(k)."""
    return quantum_geometry(model, k, band)[1]


# =============================================================================
# Global quantities
# =============================================================================
def fhs_berry_flux(model: TwoBandModel, n: int = 60,
                   band: int = 0) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Berry flux through each plaquette of an n x n grid of the Brillouin zone.

    Returns (plaquette centres (n, n, 2), flux (n, n) in (-pi, pi], Chern number, plaquette area).
    flux / area approximates F at the plaquette centre.
    """
    k, area = bz_grid(model, n, endpoint=True)
    u = model.eigenvectors(k)[..., :, band]

    def link(a: NDArray[np.complex128], b: NDArray[np.complex128]) -> NDArray[np.complex128]:
        z = np.sum(a.conj() * b, -1)
        return z / np.abs(z)

    loop = (link(u[:-1, :-1], u[1:, :-1]) * link(u[1:, :-1], u[1:, 1:])
            * link(u[1:, 1:], u[:-1, 1:]) * link(u[:-1, 1:], u[:-1, :-1]))
    flux = -np.angle(loop)                       # Berry phase for A = i<u|grad u>
    if np.linalg.det(model.reciprocal) < 0:      # grid traversed clockwise
        flux = -flux
    centers = 0.25 * (k[:-1, :-1] + k[1:, :-1] + k[1:, 1:] + k[:-1, 1:])
    return centers, flux, flux.sum() / (2 * np.pi), area


def chern_number(model: TwoBandModel, n: int = 60, band: int = 0) -> int:
    """Chern number of `band` (FHS), rounded to an integer."""
    return int(np.rint(fhs_berry_flux(model, n, band)[2]))


def trace_condition(model: TwoBandModel, n: int = 120, band: int = 0) -> dict[str, float]:
    """Integrated deviation from an ideal band.

    T = (1/2pi) int d^2k [Tr g - |F|] >= 0, zero for an ideal band. Also returns the
    Chern number C = (1/2pi) int F and the smallest pointwise value of Tr g - |F|.
    """
    k, area = bz_grid(model, n, centered=True)
    g, F = quantum_geometry(model, k, band)
    tr = g[..., 0, 0] + g[..., 1, 1]
    return {"T": float(np.sum(tr - np.abs(F)) * area / (2 * np.pi)),
            "chern": float(np.sum(F) * area / (2 * np.pi)),
            "min_pointwise": float(np.min(tr - np.abs(F)))}


# =============================================================================
# Brillouin-zone outline (for maps, see plots.py)
# =============================================================================
def zone_outline(model: TwoBandModel) -> NDArray[np.float64]:
    """Vertices (closed) of the first Brillouin zone."""
    G = model.reciprocal
    if model.zone_shape == "hexagon":
        K = model.high_symmetry_points()["K"]
        ang = np.arctan2(K[1], K[0]) + np.arange(7) * np.pi / 3
        return np.linalg.norm(K) * np.stack([np.cos(ang), np.sin(ang)], -1)
    return 0.5 * np.array([G[0] + G[1], G[0] - G[1], -G[0] - G[1], -G[0] + G[1], G[0] + G[1]])
