"""Fermi-Dirac statistics helpers (numerically stable)."""

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import expit

from .constants import K_BOLTZMANN_EV


def _beta(temperature, energy_unit):
    """1 / (k_B T) in the requested energy unit ('eV' or 'meV')."""
    kb = K_BOLTZMANN_EV * (1000.0 if energy_unit == "meV" else 1.0)
    return 1.0 / (kb * temperature)


def fermi_dirac(energies, mu, temperature=4.0, energy_unit="eV"):
    """Occupation f(E) = 1 / (exp(beta (E - mu)) + 1)."""
    beta = _beta(temperature, energy_unit)
    return expit(-beta * (np.asarray(energies) - mu))


def minus_dfermi_de(energies, mu, temperature=4.0, energy_unit="eV"):
    """-df/dE = beta / (4 cosh^2(beta (E - mu) / 2)), written in an overflow-free form.

    At low temperature this is sharply peaked around mu (width ~ k_B T), so a
    coarse k-grid can miss the peak entirely and give zero.
    """
    beta = _beta(temperature, energy_unit)
    x = beta * (np.asarray(energies) - mu)
    return beta * expit(x) * expit(-x)


def total_occupation(energies, mu, temperature=4.0, energy_unit="eV"):
    """Sum of occupations over all bands and k-points in `energies`."""
    return float(np.sum(fermi_dirac(energies, mu, temperature, energy_unit)))


def chemical_potential(energies: NDArray[np.float64], n_electrons: float, temperature: float = 4.0,
                       energy_unit: str = "eV") -> float:
    """Chemical potential mu such that the occupations of `energies` sum to n_electrons.

    energies: all band energies on the k-grid, any shape; n_electrons: total number of
    occupied states on that grid (bands filled per k-point times number of k-points).
    """
    energies = np.asarray(energies, dtype=float)
    if energies.size == 0:
        raise ValueError("energies is empty")
    if not 0 < n_electrons < energies.size:
        raise ValueError(f"n_electrons must lie strictly between 0 and {energies.size}, got {n_electrons}")
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if energy_unit not in ("eV", "meV"):
        raise ValueError(f"energy_unit must be 'eV' or 'meV', got {energy_unit!r}")

    def excess(mu: float) -> float:
        return total_occupation(energies, mu, temperature, energy_unit) - n_electrons

    return float(brentq(excess, energies.min() - 1.0, energies.max() + 1.0, xtol=1e-12))
