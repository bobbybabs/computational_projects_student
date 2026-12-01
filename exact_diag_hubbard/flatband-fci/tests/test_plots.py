"""Smoke tests: every figure function runs on small arrays and rejects mismatched shapes."""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from flatband import plots
from flatband.bands import Haldane, band_path, box_grid
from flatband.chain import chain_spectrum, degeneracies
from flatband.geometry import quantum_geometry, zone_outline

MODEL = Haldane.optimal_flatness()


@pytest.fixture(autouse=True)
def no_windows(monkeypatch):
    monkeypatch.setattr(plots.plt, "show", lambda: plots.plt.close("all"))


def test_band_figures(tmp_path):
    pts = MODEL.high_symmetry_points()
    k, dist, ticks, labels = band_path(pts, ["G", "K", "M", "G"], 10)
    plots.plot_band_path(dist, MODEL.bands(k), ticks, labels, save_fig=True,
                         path=str(tmp_path / "bands.png"))
    assert (tmp_path / "bands.png").stat().st_size > 0
    kx, ky, kk = box_grid(2.0, 9)
    plots.plot_band_surface(kx, ky, MODEL.bands(kk))
    plots.plot_band_cuts(kx, [MODEL.bands(kk[4])] * 2, ["a", "b"])
    plots.plot_flatness_scan(kx, [np.abs(kx)], ["a"], "x")
    plots.plot_flatness_vs_range(["2", "3"], {"a": np.array([0.2, 0.1])})
    with pytest.raises(ValueError):
        plots.plot_band_path(dist[:-1], MODEL.bands(k), ticks, labels)
    with pytest.raises(ValueError):
        plots.plot_flatness_vs_range(["2", "3"], {"a": np.array([0.2])})


def test_geometry_figures():
    kx, ky, kk = box_grid(2.5, 11)
    g, F = quantum_geometry(MODEL, kk)
    trace, zone = g[..., 0, 0] + g[..., 1, 1], zone_outline(MODEL)
    plots.plot_geometry_maps(kx, ky, F, trace, zone)
    plots.plot_zone_map(kx, ky, F, zone, "F")
    plots.plot_chern_phase_diagram(kx, ky, np.sign(F), np.abs(kx))
    plots.plot_dirac_geometry(kx, np.abs(F[:2]) + 1, trace[:2] + 1, [0.5, 2.0])
    with pytest.raises(ValueError):
        plots.plot_zone_map(kx, ky[:-1], F, zone)
    with pytest.raises(ValueError):
        plots.plot_dirac_geometry(kx, F[:2], trace[:3], [0.5, 2.0])


def test_exact_diagonalisation_figures():
    plots.plot_energy_levels([degeneracies(chain_spectrum(n)) for n in (2, 4)], ["2", "4"])
    e = np.sort(np.random.default_rng(0).random((6, 3)), axis=1)
    labels = [f"({i},{j})" for i in range(2) for j in range(3)]
    plots.plot_sector_dimensions(np.arange(6) + 1, labels)
    plots.plot_spectrum(e, labels)
    plots.plot_spectral_flow(np.linspace(0, 2 * np.pi, 4), np.stack([e] * 4), ymax=0.5)
    with pytest.raises(ValueError):
        plots.plot_spectrum(e[:-1], labels)
    with pytest.raises(ValueError):
        plots.plot_spectral_flow(np.linspace(0, 1, 3), np.stack([e] * 4))
