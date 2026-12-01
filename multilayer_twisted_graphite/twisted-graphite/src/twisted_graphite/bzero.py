"""Chiral twisted graphite at zero magnetic field: plane-wave expansion.

Continuum model of Wu, Zhang & Das Sarma, "Three-dimensional topological
twistronics", Phys. Rev. Research 2, 022010 (2020): an infinite stack of
graphene layers, each rotated by the same angle theta relative to the previous
one. Thanks to the screw symmetry, the Bloch Hamiltonian (valley +K) is

    H(k, kz) = hbar v_F k . sigma + exp(i kz) T(r) + exp(-i kz) T(r)^dagger,

with T(r) = sum_j T_j exp(i g_j . r). It is expanded in plane waves k + G,
with G on the lattice spanned by kappa_+ and kappa_- and a kinetic-energy
cutoff hbar v_F |G| < ecut, which preserves the C3z/C6z symmetry of the mesh.

Energies are in eV and kz is in units of 2 pi / c (BZ: kz in [-0.5, 0.5]).
"""

import numpy as np
from ase.dft.kpoints import bandpath
from numpy.typing import NDArray

from .constants import A0, HBAR_VF, SX, SY, W_AA, W_AB, rotation, tunnelling_matrices
from .topology import zak_phase

# High-symmetry points of the moire Brillouin zone, in fractional coordinates.
SPECIAL_POINTS = {
    "K": [-1 / 3, -1 / 3, 0],
    "G": [0, 0, 0],
    "A": [-1 / 3, 2 / 3, 0],
    "B": [1 / 3, 1 / 3, 0],
}


class TwistedGraphiteB0:
    """Plane-wave model of chiral twisted graphite at B = 0.

    Parameters
    ----------
    theta : float
        Twist angle between successive layers, in degrees.
    w_aa, w_ab : float
        Interlayer tunnelling amplitudes in eV.
    """

    def __init__(self, theta=1.1, w_aa=W_AA, w_ab=W_AB):
        self.theta_deg = theta
        self.a_moire = A0 / np.deg2rad(theta)
        # Reciprocal basis kappa_+, kappa_- (rows), guiding the plane-wave mesh.
        self.recip_basis = (
            4 * np.pi / (3 * self.a_moire)
            * np.array([[np.sqrt(3) / 2, 1 / 2], [np.sqrt(3) / 2, -1 / 2]])
        )
        self.T = tunnelling_matrices(w_aa, w_ab)
        self._mesh_ready = False

    # ------------------------------------------------------------------ mesh
    def init_mesh(self, ecut=1.0, n_max=100, tol=1e-6):
        """Build the plane-wave basis G with hbar v_F |G| < ecut (eV).

        Also finds, for each scattering vector g_j, all pairs (a, b) with
        G_a - G_b = -g_j; these are the non-zero tunnelling blocks.
        """
        g1 = np.array([0, 4 * np.pi / (3 * self.a_moire)])
        self.g = [g1, rotation(2 * np.pi / 3) @ g1, rotation(4 * np.pi / 3) @ g1]

        i, j = np.meshgrid(np.arange(-n_max, n_max + 1), np.arange(-n_max, n_max + 1),
                           indexing="ij")
        miller = np.stack([i.ravel(), j.ravel()], axis=1)
        G = miller @ self.recip_basis
        keep = HBAR_VF * np.linalg.norm(G, axis=1) < ecut

        self.G = G[keep]
        self.miller = miller[keep]
        self.n_pw = len(self.G)

        dG = self.G[:, None, :] - self.G[None, :, :]
        self.g_pairs = [
            np.nonzero(np.linalg.norm(dG + g, axis=-1) < tol) for g in self.g
        ]
        self._mesh_ready = True
        return self

    def _check_mesh(self):
        if not self._mesh_ready:
            raise RuntimeError("Call init_mesh() before building Hamiltonians.")

    # ----------------------------------------------------------- Hamiltonian
    def _to_matrix(self, blocks):
        """(N, N, 2, 2) block array -> (2N, 2N) matrix."""
        n = self.n_pw
        return blocks.transpose(0, 2, 1, 3).reshape(2 * n, 2 * n)

    def kinetic_blocks(self, k=(0.0, 0.0)):
        """Diagonal Dirac term hbar v_F (k + G) . sigma, as (N, N, 2, 2) blocks."""
        self._check_mesh()
        kG = np.asarray(k) + self.G
        blocks = np.zeros((self.n_pw, self.n_pw, 2, 2), dtype=complex)
        idx = np.arange(self.n_pw)
        blocks[idx, idx] = HBAR_VF * (kG[:, 0, None, None] * SX + kG[:, 1, None, None] * SY)
        return blocks

    def _tunnelling_upper(self, kz):
        """exp(2 pi i kz) T(G - G') blocks, without the Hermitian conjugate part."""
        blocks = np.zeros((self.n_pw, self.n_pw, 2, 2), dtype=complex)
        phase = np.exp(2j * np.pi * kz)
        for Tj, (a, b) in zip(self.T, self.g_pairs):
            blocks[a, b] = Tj * phase
        return blocks

    def tunnelling_blocks(self, kz=0.0):
        """Interlayer term exp(i kz) T + h.c., as (N, N, 2, 2) blocks."""
        self._check_mesh()
        blocks = np.zeros((self.n_pw, self.n_pw, 2, 2), dtype=complex)
        phase = np.exp(2j * np.pi * kz)
        for Tj, (a, b) in zip(self.T, self.g_pairs):
            blocks[a, b] = Tj * phase
            blocks[b, a] = (Tj * phase).conj().T
        return blocks

    def hamiltonian(self, k=(0.0, 0.0), kz=0.0, kinetic=None, tunnelling=None):
        """Full (2N x 2N) Bloch Hamiltonian in eV.

        Precomputed `kinetic` (kz-independent) or `tunnelling` (k-independent)
        blocks can be passed in to avoid rebuilding them inside loops.
        """
        if kinetic is None:
            kinetic = self.kinetic_blocks(k)
        if tunnelling is None:
            tunnelling = self.tunnelling_blocks(kz)
        return self._to_matrix(kinetic + tunnelling)

    def velocity_z(self, kz=0.0):
        """dH/d(phi), phi = 2 pi kz: i [exp(i phi) T - h.c.]  (Hermitian, eV).

        Multiply by c / hbar (c = interlayer spacing) for the physical velocity v_z.
        """
        self._check_mesh()
        upper = self._tunnelling_upper(kz)
        anti = upper - upper.transpose(1, 0, 3, 2).conj()
        return 1j * self._to_matrix(anti)

    # ------------------------------------------------------------- spectra
    def bands_inplane(self, path="KGBAK", npoints=120, kz=0.0):
        """Bands along an in-plane path of the moire BZ at fixed kz.

        Returns (energies, x, x_ticks, x_labels) for plotting.
        """
        self._check_mesh()
        # A graphene-like hexagonal cell; only its shape matters for the path.
        cell = [[A0, 0, 0], [-A0 / 2, np.sqrt(3) / 2 * A0, 0], [0, 0, 15.0]]
        band_path = bandpath(path=path, cell=cell, special_points=SPECIAL_POINTS,
                             npoints=npoints)
        x, x_ticks, x_labels = band_path.get_linear_kpoint_axis()
        kpts = band_path.kpts[:, :2] @ self.recip_basis

        tunnelling = self.tunnelling_blocks(kz)
        energies = np.array([
            np.linalg.eigvalsh(self.hamiltonian(k=k, tunnelling=tunnelling)) for k in kpts
        ])
        return energies, x, x_ticks, x_labels

    def bands_at(self, kpoints: NDArray[np.float64], kz: float = 0.0) -> NDArray[np.float64]:
        """Energies (eV) at in-plane momenta `kpoints` of shape (..., 2) in 1/angstrom, fixed kz.

        Returns an array of shape (..., 2 * n_pw).
        """
        self._check_mesh()
        kpoints = np.asarray(kpoints, dtype=float)
        if kpoints.shape[-1] != 2:
            raise ValueError(f"kpoints must have shape (..., 2), got {kpoints.shape}")
        tunnelling = self.tunnelling_blocks(kz)
        flat = kpoints.reshape(-1, 2)
        energies = np.array([np.linalg.eigvalsh(self.hamiltonian(k=k, tunnelling=tunnelling))
                             for k in flat])
        return energies.reshape(kpoints.shape[:-1] + (2 * self.n_pw,))

    def zone_outline(self) -> NDArray[np.float64]:
        """Closed hexagon (7, 2) bounding the in-plane Brillouin zone of the plane-wave lattice."""
        radius = np.linalg.norm(self.recip_basis[0]) / np.sqrt(3)
        angles = np.arange(7) * np.pi / 3
        return radius * np.stack([np.cos(angles), np.sin(angles)], axis=-1)

    def bands_kz(self, npoints=301, k=(0.0, 0.0)):
        """Bands along kz in [-0.5, 0.5] at fixed in-plane k. Returns (kz, energies)."""
        self._check_mesh()
        kinetic = self.kinetic_blocks(k)
        kz = np.linspace(-0.5, 0.5, npoints)
        energies = np.array([
            np.linalg.eigvalsh(self.hamiltonian(kz=z, kinetic=kinetic)) for z in kz
        ])
        return kz, energies

    def zak_phase(self, kz_values, k=(0.0, 0.0), n_occupied=None):
        """Zak phase of the occupied bands along kz at in-plane momentum k."""
        kinetic = self.kinetic_blocks(k)
        return zak_phase(lambda z: self.hamiltonian(kz=z, kinetic=kinetic),
                         kz_values, n_occupied)
