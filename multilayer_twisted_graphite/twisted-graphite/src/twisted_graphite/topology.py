"""Berry/Zak phase along a closed k_z loop via a discrete Wilson loop."""

import numpy as np


def zak_phase(hamiltonian_at, kz_values, n_occupied=None):
    """Zak phase of the occupied bands along a path in k_z.

    Parameters
    ----------
    hamiltonian_at : callable
        Function kz -> Hermitian matrix H(kz).
    kz_values : array_like
        Ordered k_z points. For a closed loop, include both ends of the
        Brillouin zone (e.g. np.linspace(-0.5, 0.5, n)).
    n_occupied : int, optional
        Number of occupied bands (lowest eigenvalues). Defaults to half the
        matrix dimension, i.e. charge neutrality.

    Returns
    -------
    phase : float
        |arg det W| in [0, pi], with W the Wilson-loop matrix.
    eigenvalues : ndarray
        Eigenvalues of W; their phases are the individual Wannier-centre phases.
    """
    _, u_prev = np.linalg.eigh(hamiltonian_at(kz_values[0]))
    n_occ = u_prev.shape[0] // 2 if n_occupied is None else n_occupied

    wilson = np.eye(n_occ, dtype=complex)
    for kz in kz_values[1:]:
        _, u_next = np.linalg.eigh(hamiltonian_at(kz))
        overlap = u_prev[:, :n_occ].conj().T @ u_next[:, :n_occ]
        wilson = wilson @ overlap
        u_prev = u_next

    eigenvalues = np.linalg.eigvals(wilson)
    phase = abs(np.angle(np.prod(eigenvalues)))
    return phase, eigenvalues
