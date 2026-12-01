"""Figures. Every function takes arrays, draws one figure, and optionally saves it."""

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

KZ_TICKS = ([-0.5, 0.0, 0.5], [r'$-\pi$', '0', r'$\pi$'])


def _check_bands(x: NDArray[np.float64], energies: NDArray[np.float64]) -> None:
    if energies.ndim != 2 or energies.shape[0] != x.shape[0]:
        raise ValueError(f"energies must have shape ({x.shape[0]}, nbands), got {energies.shape}")


def plot_inplane_bands(
    x: NDArray[np.float64],
    energies: NDArray[np.float64],
    ticks: NDArray[np.float64],
    labels: list[str],
    ylim: tuple[float, float] = (-0.1, 0.1),
    title: str = '',
    save_fig: bool = False,
    path: str = 'inplane_bands.pdf',
) -> None:
    """Bands along an in-plane path of the moire Brillouin zone. energies: (nk, nbands) in eV."""
    _check_bands(x, energies)
    plt.figure(figsize=(5, 4))
    plt.plot(x, energies, lw=1.2)
    plt.axhline(0, color='gray', ls='--', lw=0.8)
    for tick in ticks[1:-1]:
        plt.axvline(tick, color='gray', ls='--', lw=0.8)
    plt.xticks(ticks, [r'$\Gamma$' if label == 'G' else label for label in labels])
    plt.xlim(x.min(), x.max())
    plt.ylim(*ylim)
    plt.ylabel('Energy (eV)')
    plt.title(title)
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_kz_bands(
    kz: NDArray[np.float64],
    energies_list: list[NDArray[np.float64]],
    titles: list[str],
    ylims: list[float],
    unit: str = 'eV',
    fermi_levels: list[float] | None = None,
    save_fig: bool = False,
    path: str = 'kz_bands.pdf',
) -> None:
    """Bands along k_z (in units of 2 pi / c), one panel per entry of `energies_list`.

    ylims: half-width of the energy window of each panel; fermi_levels: optional dashed lines.
    """
    if not len(energies_list) == len(titles) == len(ylims):
        raise ValueError("energies_list, titles and ylims must have the same length")
    fig, axes = plt.subplots(1, len(energies_list), figsize=(5 * len(energies_list), 4), squeeze=False)
    for n, (ax, energies) in enumerate(zip(axes[0], energies_list)):
        _check_bands(kz, energies)
        ax.plot(kz, energies, color='k', lw=1)
        if fermi_levels is not None:
            ax.axhline(fermi_levels[n], color='tab:red', ls='--', lw=0.8)
        ax.set_xticks(*KZ_TICKS)
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(-ylims[n], ylims[n])
        ax.set_xlabel(r'$k_z c$')
        ax.set_ylabel(f'Energy ({unit})')
        ax.set_title(titles[n])
    fig.tight_layout()
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_butterfly(
    ratios: NDArray[np.float64],
    energies: list[NDArray[np.float64]],
    ylim: tuple[float, float] = (-600, 600),
    title: str = '',
    save_fig: bool = False,
    path: str = 'hofstadter_butterfly.png',
) -> None:
    """Spectrum (meV) against the flux ratio p/q = Phi_0 / Phi; energies[i] belongs to ratios[i]."""
    if len(ratios) != len(energies):
        raise ValueError(f"need one energy array per ratio, got {len(energies)} arrays, {len(ratios)} ratios")
    x = np.concatenate([np.full(len(e), r) for r, e in zip(ratios, energies)])
    plt.figure(figsize=(6, 4.5))
    plt.plot(x, np.concatenate(energies), '.k', ms=0.8)
    plt.ylim(*ylim)
    plt.xlabel(r'$p/q = \Phi_0/\Phi$')
    plt.ylabel('Energy (meV)')
    plt.title(title)
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_meshes(
    meshes: list[NDArray[np.float64]],
    titles: list[str],
    save_fig: bool = False,
    path: str = 'plane_wave_meshes.pdf',
) -> None:
    """Plane-wave vectors G (1/angstrom) of several truncations, one panel each. meshes[i]: (n, 2)."""
    if len(meshes) != len(titles):
        raise ValueError(f"need one title per mesh, got {len(meshes)} meshes, {len(titles)} titles")
    fig, axes = plt.subplots(1, len(meshes), figsize=(4.5 * len(meshes), 4.5), squeeze=False)
    extent = 1.05 * max(np.abs(mesh).max() for mesh in meshes)
    for ax, mesh, title in zip(axes[0], meshes, titles):
        if mesh.ndim != 2 or mesh.shape[1] != 2:
            raise ValueError(f"each mesh must have shape (n, 2), got {mesh.shape}")
        ax.plot(mesh[:, 0], mesh[:, 1], 'o', color='tab:blue', ms=3)
        ax.set_aspect('equal')
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_xlabel(r'$G_x$ ($\mathrm{\AA}^{-1}$)')
        ax.set_ylabel(r'$G_y$ ($\mathrm{\AA}^{-1}$)')
        ax.set_title(title)
    fig.tight_layout()
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_convergence(
    x: NDArray[np.float64],
    errors: NDArray[np.float64],
    xlabel: str,
    ylabel: str,
    title: str = '',
    save_fig: bool = False,
    path: str = 'convergence.pdf',
) -> None:
    """Error of a quantity against a cutoff parameter, on a logarithmic scale."""
    if len(x) != len(errors):
        raise ValueError(f"x and errors must have the same length, got {len(x)} and {len(errors)}")
    plt.figure(figsize=(5, 3.8))
    plt.semilogy(x, errors, 'o-', color='k', lw=1.2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(which='both', alpha=0.3)
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_fermi_slices(
    kx: NDArray[np.float64],
    ky: NDArray[np.float64],
    band_lower: NDArray[np.float64],
    band_upper: NDArray[np.float64],
    kz_values: list[float],
    zone: NDArray[np.float64],
    fermi_level: float = 0.0,
    save_fig: bool = False,
    path: str = 'fermi_surface_slices.pdf',
) -> None:
    """Fermi-surface cross-sections E(kx, ky) = E_F at several k_z, one panel per k_z.

    band_lower / band_upper: (len(kz_values), len(ky), len(kx)) in eV, the two bands that
    cross the Fermi level (blue / red); zone: closed outline of the in-plane Brillouin zone.
    """
    shape = (len(kz_values), len(ky), len(kx))
    if band_lower.shape != shape or band_upper.shape != shape:
        raise ValueError(f"bands must have shape {shape}, got {band_lower.shape} and {band_upper.shape}")
    fig, axes = plt.subplots(1, len(kz_values), figsize=(3.6 * len(kz_values), 3.8), squeeze=False)
    for n, ax in enumerate(axes[0]):
        for band, color in ((band_lower[n], 'tab:blue'), (band_upper[n], 'tab:red')):
            if band.min() < fermi_level < band.max():          # contour only if the band crosses E_F
                ax.contour(kx, ky, band, levels=[fermi_level], colors=color, linewidths=1.5)
        ax.plot(zone[:, 0], zone[:, 1], color='gray', ls='--', lw=0.8)
        ax.set_aspect('equal')
        ax.set_xlim(kx[0], kx[-1])
        ax.set_ylim(ky[0], ky[-1])
        ax.set_xlabel(r'$k_x$ ($\mathrm{\AA}^{-1}$)')
        ax.set_title(rf'$k_z c = {2 * kz_values[n]:g}\pi$')
    axes[0, 0].set_ylabel(r'$k_y$ ($\mathrm{\AA}^{-1}$)')
    fig.tight_layout()
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()
