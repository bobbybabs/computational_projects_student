"""Figures. Every function takes arrays, draws one figure, and optionally saves it."""

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

LEVEL_COLORS = ['k', 'tab:blue', 'tab:red', 'tab:green', 'tab:orange', 'tab:purple']


def _check_map(kx: NDArray[np.float64], ky: NDArray[np.float64], values: NDArray[np.float64],
               name: str) -> None:
    if values.shape != (len(ky), len(kx)):
        raise ValueError(f"{name} must have shape (len(ky), len(kx)) = ({len(ky)}, {len(kx)}), "
                         f"got {values.shape}")


# ----------------------------------------------------------------------------- bands
def plot_band_path(
    distance: NDArray[np.float64],
    bands: NDArray[np.float64],
    ticks: list[float],
    labels: list[str],
    title: str = '',
    save_fig: bool = False,
    path: str = 'band_path.pdf',
) -> None:
    """Bands along a path. distance: (nk,), bands: (nk, nbands), energies in units of t2."""
    if bands.ndim != 2 or bands.shape[0] != distance.shape[0]:
        raise ValueError(f"bands must have shape ({distance.shape[0]}, nbands), got {bands.shape}")
    plt.figure(figsize=(5, 4))
    plt.plot(distance, bands, color='k', lw=1.5)
    for tick in ticks[1:-1]:
        plt.axvline(tick, color='gray', ls='--', lw=0.8)
    plt.xticks(ticks, [r'$\Gamma$' if label == 'G' else f'${label}$' for label in labels])
    plt.xlim(distance[0], distance[-1])
    plt.ylabel(r'$E / t_2$')
    plt.title(title)
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_band_cuts(
    k: NDArray[np.float64],
    bands_list: list[NDArray[np.float64]],
    labels: list[str],
    xlabel: str = r'$k_x$',
    title: str = '',
    save_fig: bool = False,
    path: str = 'band_cuts.pdf',
) -> None:
    """Both bands of several models on the same cut. k: (nk,), each bands: (nk, 2)."""
    if len(bands_list) != len(labels):
        raise ValueError(f"need one label per model, got {len(bands_list)} models, {len(labels)} labels")
    plt.figure(figsize=(5.5, 4))
    for n, (bands, label) in enumerate(zip(bands_list, labels)):
        color = LEVEL_COLORS[n % len(LEVEL_COLORS)]
        plt.plot(k, bands[:, 0], color=color, lw=1.5, label=label)
        plt.plot(k, bands[:, 1], color=color, lw=1.5)
    plt.xlim(k[0], k[-1])
    plt.xlabel(xlabel)
    plt.ylabel(r'$E / t_2$')
    plt.title(title)
    plt.legend(frameon=False)
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_band_surface(
    kx: NDArray[np.float64],
    ky: NDArray[np.float64],
    bands: NDArray[np.float64],
    title: str = '',
    save_fig: bool = False,
    path: str = 'band_surface.pdf',
) -> None:
    """Both bands over a rectangle of the k plane. bands: (len(ky), len(kx), 2)."""
    if bands.shape != (len(ky), len(kx), 2):
        raise ValueError(f"bands must have shape ({len(ky)}, {len(kx)}, 2), got {bands.shape}")
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection='3d')
    KX, KY = np.meshgrid(kx, ky)
    ax.plot_surface(KX, KY, bands[..., 1], cmap='turbo', lw=0)
    ax.plot_surface(KX, KY, bands[..., 0], cmap='viridis', lw=0)
    ax.set_xlabel(r'$k_x$')
    ax.set_ylabel(r'$k_y$')
    ax.set_zlabel(r'$E / t_2$')
    ax.set_title(title)
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_flatness_scan(
    x: NDArray[np.float64],
    ratios: list[NDArray[np.float64]],
    labels: list[str],
    xlabel: str,
    ymax: float = 1.1,
    title: str = '',
    save_fig: bool = False,
    path: str = 'flatness_scan.pdf',
) -> None:
    """Flatness ratio (bandwidth / gap) against one parameter, one curve per label."""
    if len(ratios) != len(labels):
        raise ValueError(f"need one label per curve, got {len(ratios)} curves, {len(labels)} labels")
    plt.figure(figsize=(5.5, 4))
    for ratio, label in zip(ratios, labels):
        plt.plot(x, ratio, lw=1.5, label=label)
    plt.xlim(x[0], x[-1])
    plt.ylim(0, ymax)
    plt.xlabel(xlabel)
    plt.ylabel(r'$\delta_- / \Delta$')
    plt.title(title)
    plt.legend(frameon=False)
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_flatness_vs_range(
    labels: list[str],
    series: dict[str, NDArray[np.float64]],
    save_fig: bool = False,
    path: str = 'flatness_vs_range.pdf',
) -> None:
    """Flatness ratio against the hopping range, one marker series per entry of `series`."""
    plt.figure(figsize=(5.5, 4))
    x = np.arange(len(labels))
    for marker, (name, values) in zip(['o', 's', 'D', '^'], series.items()):
        if len(values) != len(labels):
            raise ValueError(f"series '{name}' has {len(values)} values for {len(labels)} labels")
        plt.semilogy(x, values, marker + '-', lw=1.2, ms=7, label=name)
    plt.xticks(x, labels)
    plt.xlabel('longest hopping included')
    plt.ylabel(r'$\delta_- / \Delta$')
    plt.legend(frameon=False, fontsize=9, loc='lower left')
    plt.grid(axis='y', which='both', alpha=0.3)
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


# -------------------------------------------------------------------------- geometry
def plot_zone_map(
    kx: NDArray[np.float64],
    ky: NDArray[np.float64],
    values: NDArray[np.float64],
    zone: NDArray[np.float64],
    label: str = '',
    title: str = '',
    cmap: str = 'turbo',
    save_fig: bool = False,
    path: str = 'zone_map.pdf',
) -> None:
    """Colour map of values(kx, ky) with the first Brillouin zone outlined.

    values: (len(ky), len(kx)); zone: closed polygon (n, 2) from `geometry.zone_outline`.
    """
    _check_map(kx, ky, values, 'values')
    plt.figure(figsize=(5, 4.2))
    plt.pcolormesh(kx, ky, values, cmap=cmap, shading='auto')
    plt.colorbar(label=label)
    plt.plot(zone[:, 0], zone[:, 1], 'w--', lw=1.2)
    plt.gca().set_aspect('equal')
    plt.xlabel(r'$k_x$')
    plt.ylabel(r'$k_y$')
    plt.title(title)
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_geometry_maps(
    kx: NDArray[np.float64],
    ky: NDArray[np.float64],
    curvature: NDArray[np.float64],
    metric_trace: NDArray[np.float64],
    zone: NDArray[np.float64],
    title: str = '',
    save_fig: bool = False,
    path: str = 'geometry_maps.pdf',
) -> None:
    """Berry curvature F, Tr g and the trace-condition violation Tr g - |F|, side by side.

    All maps have shape (len(ky), len(kx)) and are densities (per unit area of k space).
    """
    _check_map(kx, ky, curvature, 'curvature')
    _check_map(kx, ky, metric_trace, 'metric_trace')
    panels = [(curvature, r'$F(\mathbf{k})$'), (metric_trace, r'Tr $g(\mathbf{k})$'),
              (metric_trace - np.abs(curvature), r'Tr $g - |F|$')]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, (values, label) in zip(axes, panels):
        image = ax.pcolormesh(kx, ky, values, cmap='turbo', shading='auto')
        fig.colorbar(image, ax=ax, label=label)
        ax.plot(zone[:, 0], zone[:, 1], 'w--', lw=1.2)
        ax.set_aspect('equal')
        ax.set_xlabel(r'$k_x$')
        ax.set_ylabel(r'$k_y$')
    fig.suptitle(title)
    fig.tight_layout()
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_chern_phase_diagram(
    phi: NDArray[np.float64],
    mass: NDArray[np.float64],
    chern: NDArray[np.float64],
    boundary: NDArray[np.float64],
    save_fig: bool = False,
    path: str = 'chern_phase_diagram.pdf',
) -> None:
    """Chern number of the lower Haldane band. chern: (len(mass), len(phi));
    boundary: (len(phi),), the analytic phase boundary M / t2 = 3 sqrt(3) |sin(phi)|."""
    _check_map(phi, mass, chern, 'chern')
    plt.figure(figsize=(5.5, 4.2))
    plt.pcolormesh(phi / np.pi, mass, chern, cmap='coolwarm', vmin=-1, vmax=1, shading='auto')
    plt.colorbar(label='Chern number', ticks=[-1, 0, 1])
    plt.plot(phi / np.pi, boundary, 'k--', lw=1.2, label=r'$\pm 3\sqrt{3}\,\sin\phi$')
    plt.plot(phi / np.pi, -boundary, 'k--', lw=1.2)
    plt.xlabel(r'$\phi / \pi$')
    plt.ylabel(r'$M / t_2$')
    plt.legend(frameon=False, loc='upper right')
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_dirac_geometry(
    k: NDArray[np.float64],
    curvature: NDArray[np.float64],
    metric_trace: NDArray[np.float64],
    masses: list[float],
    save_fig: bool = False,
    path: str = 'dirac_geometry.pdf',
) -> None:
    """|F| (solid) and Tr g (dashed) of the massive Dirac fermion along k_y = 0, and their
    relative difference. curvature, metric_trace: (len(masses), len(k))."""
    if curvature.shape != (len(masses), len(k)) or metric_trace.shape != curvature.shape:
        raise ValueError(f"curvature and metric_trace must have shape ({len(masses)}, {len(k)}), "
                         f"got {curvature.shape} and {metric_trace.shape}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for n, mass in enumerate(masses):
        color = LEVEL_COLORS[n % len(LEVEL_COLORS)]
        axes[0].semilogy(k, np.abs(curvature[n]), color=color, lw=1.5, label=f'$m = {mass:g}$')
        axes[0].semilogy(k, metric_trace[n], color=color, lw=1.5, ls='--')
        axes[1].plot(k, metric_trace[n] / np.abs(curvature[n]) - 1, color=color, lw=1.5)
    axes[0].set_ylabel(r'$|F|$ (solid),  Tr $g$ (dashed)')
    axes[1].set_ylabel(r'Tr $g\, /\, |F| - 1$')
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel(r'$k_x$')
        ax.set_xlim(k[0], k[-1])
    fig.tight_layout()
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


# ------------------------------------------------------------- exact diagonalisation
def plot_energy_levels(
    levels: list[list[tuple[float, int]]],
    labels: list[str],
    max_levels: int = 4,
    save_fig: bool = False,
    path: str = 'energy_levels.pdf',
) -> None:
    """Lowest levels, zero-energy level and highest level of several systems, one column each.

    levels[i]: [(energy, multiplicity), ...] sorted by energy (`chain.degeneracies`).
    """
    if len(levels) != len(labels):
        raise ValueError(f"need one label per system, got {len(levels)} systems, {len(labels)} labels")
    plt.figure(figsize=(1.6 + 1.8 * len(levels), 5))
    for column, system in enumerate(levels):
        zero = [level for level in system if abs(level[0]) < 1e-7]
        shown = sorted(set(system[:max_levels] + zero + system[-1:]))
        color = LEVEL_COLORS[column % len(LEVEL_COLORS)]
        for energy, multiplicity in shown:
            plt.plot([column - 0.3, column + 0.3], [energy, energy], color=color, lw=3)
            text = f'{energy:.2f}' + (rf' ($\times${multiplicity})' if multiplicity > 1 else '')
            plt.text(column + 0.35, energy, text, va='center', fontsize=8)
    plt.xticks(range(len(labels)), labels)
    plt.xlim(-0.6, len(labels) - 0.1)
    plt.ylabel(r'Energy ($t$)')
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_sector_dimensions(
    dimensions: NDArray[np.int64],
    labels: list[str],
    save_fig: bool = False,
    path: str = 'sector_dimensions.pdf',
) -> None:
    """Number of basis states in each total-momentum sector."""
    if len(dimensions) != len(labels):
        raise ValueError(f"need one label per sector, got {len(dimensions)} sectors, {len(labels)} labels")
    plt.figure(figsize=(max(5, 0.45 * len(labels)), 3.5))
    plt.plot(dimensions, 'o--', color='tab:blue', ms=7)
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.xlabel(r'Momentum sector $(K_1, K_2)$')
    plt.ylabel('Number of states')
    plt.title(f'{int(np.sum(dimensions))} states in {len(labels)} sectors')
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_spectrum(
    energies: NDArray[np.float64],
    labels: list[str],
    title: str = '',
    relative: bool = True,
    save_fig: bool = False,
    path: str = 'spectrum.pdf',
) -> None:
    """Lowest levels of every momentum sector, drawn side by side so degeneracies stay visible.

    energies: (n_sectors, n_levels), NaN where a sector has fewer states.
    """
    if energies.ndim != 2 or energies.shape[0] != len(labels):
        raise ValueError(f"energies must have shape ({len(labels)}, n_levels), got {energies.shape}")
    values = energies - np.nanmin(energies) if relative else energies
    n_levels = values.shape[1]
    slot = 0.8 / n_levels
    plt.figure(figsize=(max(6, 0.5 * len(labels)), 4))
    for level in range(n_levels):
        left = -0.4 + level * slot
        for sector, value in enumerate(values[:, level]):
            plt.plot([sector + left + 0.1 * slot, sector + left + 0.9 * slot], [value, value],
                     color=LEVEL_COLORS[level % len(LEVEL_COLORS)], lw=3, solid_capstyle='butt',
                     label=f'level {level + 1} in sector' if sector == 0 else None)
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.xlabel(r'Momentum sector $(K_1, K_2)$')
    plt.ylabel(r'$E - E_0$' if relative else 'Energy')
    plt.title(title)
    plt.legend(fontsize=8, frameon=False)
    plt.grid(axis='y', alpha=0.3)
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()


def plot_spectral_flow(
    flux: NDArray[np.float64],
    energies: NDArray[np.float64],
    n_ground: int = 3,
    ymax: float | None = None,
    title: str = '',
    save_fig: bool = False,
    path: str = 'spectral_flow.pdf',
) -> None:
    """All computed levels against the threaded flux; the n_ground lowest at each flux in red.

    flux: (n_steps,) in radians; energies: (n_steps, n_sectors, n_levels).
    """
    if energies.ndim != 3 or energies.shape[0] != len(flux):
        raise ValueError(f"energies must have shape ({len(flux)}, n_sectors, n_levels), "
                         f"got {energies.shape}")
    flat = np.sort((energies - np.nanmin(energies)).reshape(len(flux), -1), axis=1)
    plt.figure(figsize=(6, 4))
    plt.plot(flux / (2 * np.pi), flat[:, n_ground:], '.', color='gray', ms=4)
    plt.plot(flux / (2 * np.pi), flat[:, :n_ground], 'o', color='tab:red', ms=4)
    plt.xlim(flux[0] / (2 * np.pi), flux[-1] / (2 * np.pi))
    if ymax is not None:
        plt.ylim(-0.02 * ymax, ymax)
    plt.xlabel(r'flux $\theta / 2\pi$')
    plt.ylabel(r'$E - E_0$')
    plt.title(title)
    if save_fig:
        plt.savefig(path, transparent=True, bbox_inches='tight')
    plt.show()
