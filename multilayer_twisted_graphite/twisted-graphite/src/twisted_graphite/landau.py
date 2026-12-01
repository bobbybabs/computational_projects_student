"""Chiral twisted graphite in an out-of-plane magnetic field (Landau-level basis).

Bistritzer-MacDonald-type treatment of the magnetic field (Bistritzer &
MacDonald, PRB 84, 035440 (2011); implementation in the spirit of Sheffer &
Stern, PRB 104, L121405 (2021)), extended to the 3D twisted-graphite model by
the kz dependence exp(i kz) T + h.c.

For a flux Phi per moire cell with Phi_0 / Phi = p / q (p, q coprime), the
Hamiltonian is block-diagonal in a basis |n, alpha, j>:
    n = 0..max_l  Landau-level index
    alpha = 0, 1  sublattice
    j = 0..q-1    guiding-centre index of the magnetic hopping chain
giving matrices of size 2 q (max_l + 1).

Energies are in meV; kz is in units of 2 pi / c (BZ: kz in [-0.5, 0.5]).
"""

import numpy as np
from scipy.special import eval_genlaguerre, gammaln

from .constants import (HBAR_E_ANGSTROM2_TO_TESLA, K_DIRAC, M_S_ANGSTROM_TO_MEV,
                        V_DIRAC, W_AA, W_AB)
from .topology import zak_phase


def form_factors(zx, zy, max_l):
    """Landau-level form factors F_nm(z) for n, m = 0..max_l (vectorised).

    F_nm(z) = sqrt(m!/n!) (-zx + i zy)^(n-m) exp(-|z|^2/2) L_m^(n-m)(|z|^2),  n >= m
    F_nm(z) = sqrt(n!/m!) ( zx + i zy)^(m-n) exp(-|z|^2/2) L_n^(m-n)(|z|^2),  n <  m
    """
    n, m = np.meshgrid(np.arange(max_l + 1), np.arange(max_l + 1), indexing="ij")
    z2 = zx ** 2 + zy ** 2
    lo, hi = np.minimum(n, m), np.maximum(n, m)
    base = np.where(n >= m, -zx + 1j * zy, zx + 1j * zy)
    log_mag = (gammaln(lo + 1) - gammaln(hi + 1)) / 2 + np.log(base) * (hi - lo) - z2 / 2
    return np.exp(log_mag) * eval_genlaguerre(lo, hi - lo, z2)


class TwistedGraphiteLL:
    """Landau-level model of chiral twisted graphite.

    Parameters
    ----------
    theta : float
        Twist angle between successive layers, in degrees.
    w_aa, w_ab : float
        Interlayer tunnelling amplitudes in eV (converted to meV internally).
    velocity : float
        Dirac velocity in m/s.
    cutoff_energy : float
        Energy (meV) assigned to the highest, truncated Landau level of one
        sublattice, pushing that spurious state far from the energies of interest.
    """

    def __init__(self, theta=1.1, w_aa=W_AA, w_ab=W_AB, velocity=V_DIRAC,
                 cutoff_energy=2e4):
        self.theta_deg = theta
        self.theta = np.deg2rad(theta)
        self.k_theta = 2 * K_DIRAC * np.sin(self.theta / 2)
        self.w_aa, self.w_ab = w_aa, w_ab
        self.velocity = velocity
        self.cutoff_energy = cutoff_energy
        # Momentum transfers of the three tunnelling processes.
        self.q_vectors = self.k_theta * np.array(
            [[0, -1], [np.sqrt(3) / 2, 1 / 2], [-np.sqrt(3) / 2, 1 / 2]]
        )

    # ----------------------------------------------------------- field
    def inverse_magnetic_length_sq(self, p, q):
        """1 / l_B^2 = e B / hbar in 1/angstrom^2, from (k_theta l_B)^2 = 8 pi p / (sqrt(3) q)."""
        return np.sqrt(3) / (8 * np.pi) * self.k_theta ** 2 * q / abs(p)

    def field_tesla(self, p, q):
        """Magnetic field B in tesla for flux ratio Phi_0 / Phi = p / q."""
        return self.inverse_magnetic_length_sq(p, q) * HBAR_E_ANGSTROM2_TO_TESLA

    def cyclotron_energy(self, p: int, q: int) -> float:
        """hbar omega_c = sqrt(2) hbar v / l_B in meV; Landau level n of one layer sits at
        +/- hbar omega_c sqrt(n)."""
        if p == 0 or q <= 0:
            raise ValueError(f"need p != 0 and q > 0, got p = {p}, q = {q}")
        mag_l = self.inverse_magnetic_length_sq(p, q) ** -0.5
        return float(np.sqrt(2) * self.velocity / mag_l * M_S_ANGSTROM_TO_MEV)

    def levels_for_cutoff(self, p: int, q: int, cutoff_mev: float = 1000.0) -> int:
        """Smallest max_l with hbar omega_c sqrt(max_l) >= cutoff_mev.

        The Landau-level truncation is an energy cutoff, like ecut in the B = 0 model: the
        number of levels needed grows as 1 / B. With a 1 eV cutoff the levels within
        100 meV of charge neutrality are converged to about 1 meV. The form factors
        overflow above roughly 1000 levels (the Hamiltonian then raises an error).
        """
        if cutoff_mev <= 0:
            raise ValueError(f"cutoff_mev must be > 0, got {cutoff_mev}")
        return int(np.ceil((cutoff_mev / self.cyclotron_energy(p, q)) ** 2))

    # ------------------------------------------------------ Hamiltonian
    def _tunnelling_upper(self, p, q, kz, max_l, kx, ky, w_aa, w_ab):
        """exp(2 pi i kz) T(k) in the |n, alpha, j> basis, without its Hermitian conjugate.

        Returned with shape (q, L, 2, q, L, 2), indices [j, m, beta, j', n, alpha].
        """
        mag_l = self.inverse_magnetic_length_sq(p, q) ** -0.5
        delta = 4 * np.pi * p / q / self.k_theta
        y0 = kx * mag_l ** 2
        L = max_l + 1

        w = np.exp(2j * np.pi / 3)
        phase_kz = np.exp(2j * np.pi * kz)
        T = [np.array([[w_aa, w_ab], [w_ab, w_aa]]),
             np.array([[w_aa, w_ab / w], [w_ab * w, w_aa]]),
             np.array([[w_aa, w_ab / w ** 2], [w_ab * w ** 2, w_aa]])]

        # Block[m, beta, n, alpha] = T[alpha, beta] * F_nm  for each process.
        blocks = []
        for Tj, qv in zip(T, self.q_vectors):
            z = qv * mag_l / np.sqrt(2)
            F = form_factors(z[0], z[1], max_l)          # F[n, m]
            blocks.append(phase_kz * np.einsum("nm,ab->mbna", F, Tj))

        h = np.zeros((q, L, 2, q, L, 2), dtype=complex)
        for j in range(q):
            jp, jm = (j + 1) % q, (j - 1) % q
            h[j, :, :, j] += blocks[0] * np.exp(
                -1j * self.k_theta * y0 - 4j * np.pi * p * j / q)
            h[j, :, :, jp] += blocks[1] * np.exp(
                1j * ky * delta + 0.5j * self.k_theta * y0 + 1j * np.pi * p / q * (2 * j - 1))
            h[j, :, :, jm] += blocks[2] * np.exp(
                -1j * ky * delta + 0.5j * self.k_theta * y0 + 1j * np.pi * p / q * (2 * j + 1))
        return h

    def hamiltonian(self, p, q, kz=0.0, max_l=10, kx=0.0, ky=0.0,
                    sublattice_potential=0.0, layer_potential=0.0):
        """Bloch Hamiltonian (meV) of size 2 q (max_l + 1)."""
        L = max_l + 1
        dim = 2 * q * L
        w_aa, w_ab = 1000 * self.w_aa, 1000 * self.w_ab
        h = self._tunnelling_upper(p, q, kz, max_l, kx, ky, w_aa, w_ab)

        # Landau-level ladder: couples (n, sublattice 1) to (n + 1, sublattice 0).
        hbar_wc = self.cyclotron_energy(p, q)
        levels = np.arange(max_l)
        ladder = -hbar_wc * np.exp(-0.5j * self.theta) * np.sqrt(levels + 1.0)
        for j in range(q):
            h[j, levels, 1, j, levels + 1, 0] += ladder

        h = h.reshape(dim, dim)
        h = h + h.conj().T

        # Diagonal terms, added after Hermitisation so they are not doubled.
        diag = np.zeros((q, L, 2))
        diag[:, :max_l, 0] = sublattice_potential - layer_potential
        diag[:, :max_l, 1] = -sublattice_potential - layer_potential
        diag[:, max_l, 1] = self.cutoff_energy
        h[np.diag_indices(dim)] += diag.ravel()

        if np.isnan(h).any():
            raise ValueError("NaN in Hamiltonian; try a smaller max_l.")
        return h

    def velocity_z(self, p, q, kz=0.0, max_l=10, kx=0.0, ky=0.0):
        """dH/d(phi), phi = 2 pi kz, in eV (Hermitian).

        Multiply by c / hbar (c = interlayer spacing) for the physical velocity v_z.
        """
        dim = 2 * q * (max_l + 1)
        upper = self._tunnelling_upper(p, q, kz, max_l, kx, ky, self.w_aa, self.w_ab)
        upper = upper.reshape(dim, dim)
        return 1j * (upper - upper.conj().T)

    # ------------------------------------------------------------- spectra
    def bands_kz(self, p, q, max_l=10, npoints=201, kx=0.0, ky=0.0):
        """Bands along kz in [-0.5, 0.5]. Returns (kz, energies) in meV."""
        kz = np.linspace(-0.5, 0.5, npoints)
        energies = np.array([
            np.linalg.eigvalsh(self.hamiltonian(p, q, z, max_l, kx, ky)) for z in kz
        ])
        return kz, energies

    def zak_phase(self, p, q, kz_values, max_l=10, kx=0.0, ky=0.0, n_occupied=None):
        """Zak phase of the occupied Landau-level bands along kz."""
        return zak_phase(lambda z: self.hamiltonian(p, q, z, max_l, kx, ky),
                         kz_values, n_occupied)
