"""Physical constants, model parameters and Pauli matrices shared by both models.

Units
-----
* Lengths in angstrom, momenta in 1/angstrom.
* The B = 0 model works in eV, the Landau-level model in meV
  (this follows the conventions of the original calculations).
* k_z is dimensionless and measured in units of 2*pi / c, so the out-of-plane
  Brillouin zone is k_z in [-0.5, 0.5].
"""

import numpy as np

# --- Graphene ---------------------------------------------------------------
A0 = 2.46                 # graphene lattice constant [angstrom]
D_CC = 1.42               # carbon-carbon distance [angstrom]
K_DIRAC = 4 * np.pi / (3 * np.sqrt(3) * D_CC)  # Dirac momentum |K| [1/angstrom]

HBAR_VF = 6.582           # hbar * v_F [eV angstrom], i.e. v_F ~ 1e6 m/s (B = 0 model)
V_DIRAC = 0.92e6          # Dirac velocity [m/s] (Landau-level model)

# --- Interlayer tunnelling (Wu, Zhang & Das Sarma, PRR 2, 022010 (2020)) ----
W_AA = 0.090              # intra-sublattice tunnelling [eV]
W_AB = 0.117              # inter-sublattice tunnelling [eV]

# --- Unit conversions -------------------------------------------------------
M_S_ANGSTROM_TO_MEV = 0.006582      # hbar * (m/s) / angstrom  ->  meV
HBAR_E_ANGSTROM2_TO_TESLA = 65821.2  # hbar / (e * angstrom^2)  ->  tesla
K_BOLTZMANN_EV = 8.617333262e-5      # [eV / K]

# --- Pauli matrices ---------------------------------------------------------
S0 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)


def tunnelling_matrices(w_aa=W_AA, w_ab=W_AB):
    """The three interlayer tunnelling matrices T_j, j = 0, 1, 2.

    T_j = w_AA * s0 + w_AB * (cos(2 pi j / 3) sx + sin(2 pi j / 3) sy)
    """
    T = np.zeros((3, 2, 2), dtype=complex)
    for j in range(3):
        phi = 2 * np.pi * j / 3
        T[j] = w_aa * S0 + w_ab * (np.cos(phi) * SX + np.sin(phi) * SY)
    return T


def rotation(angle):
    """2D rotation matrix by `angle` radians."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])
