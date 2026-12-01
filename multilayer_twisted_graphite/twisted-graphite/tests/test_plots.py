"""Smoke tests: every figure function runs on small arrays and rejects mismatched shapes."""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from twisted_graphite import TwistedGraphiteB0, plots


@pytest.fixture(autouse=True)
def no_windows(monkeypatch):
    monkeypatch.setattr(plots.plt, "show", lambda: plots.plt.close("all"))


def test_all_figures(tmp_path):
    model = TwistedGraphiteB0(theta=2.1).init_mesh(ecut=0.6)
    e, x, ticks, labels = model.bands_inplane(npoints=12)
    plots.plot_inplane_bands(x, e, ticks, labels, save_fig=True, path=str(tmp_path / "bands.png"))
    assert (tmp_path / "bands.png").stat().st_size > 0
    kz, e_kz = model.bands_kz(npoints=9)
    plots.plot_kz_bands(kz, [e_kz, e_kz], ["a", "b"], [0.2, 0.2], fermi_levels=[0.0, 0.0])
    plots.plot_butterfly(np.array([0.5, 1.0]), [e_kz[0], e_kz[1]])
    plots.plot_meshes([model.G, model.G[:3]], ["a", "b"])
    plots.plot_convergence(np.array([1.0, 2.0]), np.array([1e-2, 1e-4]), "x", "y")
    kx = np.linspace(-0.04, 0.04, 7)
    bands = model.bands_at(np.stack(np.meshgrid(kx, kx), -1))[None]
    mid = model.n_pw
    plots.plot_fermi_slices(kx, kx, bands[..., mid - 1], bands[..., mid], [0.0], model.zone_outline())
    with pytest.raises(ValueError):
        plots.plot_kz_bands(kz[:-1], [e_kz], ["a"], [0.2])
    with pytest.raises(ValueError):
        plots.plot_fermi_slices(kx, kx[:-1], bands[..., mid - 1], bands[..., mid], [0.0], model.zone_outline())
    with pytest.raises(ValueError):
        plots.plot_meshes([model.G], ["a", "b"])
