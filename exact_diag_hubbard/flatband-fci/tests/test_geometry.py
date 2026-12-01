import numpy as np
import pytest

from flatband.bands import ChiralPi, DiracContinuum, ExtendedHaldane, Haldane, bz_grid
from flatband.geometry import (chern_number, d_vector_geometry, fhs_berry_flux,
                               quantum_geometry, trace_condition)

MODELS = [Haldane.optimal_flatness(), ChiralPi.optimal_flatness()]
RNG = np.random.default_rng(2)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("band", [0, 1])
def test_projector_and_d_vector_methods_agree(model, band):
    k = RNG.normal(size=(40, 2))
    g1, F1 = quantum_geometry(model, k, band)
    g2, F2 = d_vector_geometry(model, k, band)
    assert np.allclose(g1, g2, atol=1e-8) and np.allclose(F1, F2, atol=1e-8)


@pytest.mark.parametrize("model", MODELS)
def test_fhs_flux_matches_local_curvature(model):
    centers, flux, _, area = fhs_berry_flux(model, 80)
    _, F = quantum_geometry(model, centers)
    assert np.allclose(flux / area, F, atol=0.02 * np.abs(F).max())


@pytest.mark.parametrize("model", MODELS)
def test_fhs_is_gauge_invariant(model):
    _, flux, _, _ = fhs_berry_flux(model, 30)

    class RandomGauge:
        reciprocal = model.reciprocal
        def eigenvectors(self, k):
            v = model.eigenvectors(k)
            return v * np.exp(2j * np.pi * RNG.random(v.shape[:-2] + (1, 2)))

    assert np.allclose(fhs_berry_flux(RandomGauge(), 30)[1], flux)


@pytest.mark.parametrize("model,expected", [(Haldane.optimal_flatness(), 1),
                                            (Haldane(1.0, 0.2, -np.pi / 2), -1),
                                            (ChiralPi.optimal_flatness(), -1)])
def test_chern_numbers(model, expected):
    assert chern_number(model, 40, 0) == expected
    assert chern_number(model, 40, 1) == -expected


@pytest.mark.parametrize("mass,expected", [(0.0, 1), (4.0, 1), (6.0, 0), (-6.0, 0)])
def test_haldane_phase_diagram(mass, expected):
    """Topological for |M| < 3 sqrt(3) t2 sin(phi) = 5.196 at t2 = 1, phi = pi/2."""
    assert chern_number(Haldane(1.0, 1.0, np.pi / 2, mass), 60) == expected


@pytest.mark.parametrize("model", MODELS)
def test_trace_inequality_pointwise(model):
    k, _ = bz_grid(model, 50, centered=True)
    g, F = quantum_geometry(model, k)
    assert np.all(g[..., 0, 0] + g[..., 1, 1] - np.abs(F) >= -1e-8)


@pytest.mark.parametrize("model,T", [(Haldane.optimal_flatness(), 0.066),
                                     (ChiralPi.optimal_flatness(), 0.078)])
def test_trace_condition(model, T):
    r = trace_condition(model, 150)
    assert abs(r["chern"]) == pytest.approx(1.0, abs=1e-4)
    assert r["T"] == pytest.approx(T, abs=2e-3)


def test_longer_range_hoppings_bring_the_band_closer_to_ideal():
    """A flatter extended-Haldane band (full-zone ratio 0.005) also has a smaller T."""
    flat = ExtendedHaldane(3.1827, 1.0, 0.5578, t3=-0.0275, t4=0.1534)
    r = trace_condition(flat, 150)
    assert chern_number(flat, 60) == 1
    assert r["T"] == pytest.approx(0.021, abs=2e-3) and r["min_pointwise"] >= -1e-8


# --------------------------------------------------------- continuum Dirac fermion
@pytest.mark.parametrize("mass", [0.5, -2.0])
@pytest.mark.parametrize("band", [0, 1])
def test_dirac_geometry_matches_closed_form(mass, band):
    model, k = DiracContinuum(mass), RNG.normal(size=(40, 2))
    g, F = quantum_geometry(model, k, band)
    trace, F_exact = model.analytic_geometry(k, band)
    assert np.allclose(g[..., 0, 0] + g[..., 1, 1], trace, atol=1e-7)
    assert np.allclose(F, F_exact, atol=1e-7)


def test_dirac_half_integer_chern_number():
    """(1 / 2 pi) int F d^2k = sgn(m) / 2 for the lower band (radial integral to k = 2000 m)."""
    model = DiracContinuum(0.5)
    k = np.geomspace(1e-6, 1e3, 20001)
    _, F = model.analytic_geometry(np.stack([k, 0 * k], -1), band=0)
    assert np.trapezoid(F * k, k) == pytest.approx(0.5, abs=1e-3)
    with pytest.raises(ValueError):
        DiracContinuum(0.0).analytic_geometry(np.zeros(2))


# ------------------------------------------------------- old report, Figs. 6, 7, 12
# The MATLAB maps were per-plaquette quantities (density x dk^2) on these grids; their
# colour bars (contourf levels, slightly below the true maxima) topped out at:
OLD = [
    (Haldane.optimal_flatness(), 4 * np.pi / (3 * np.sqrt(3)), 100, 3.0e-3, 3.0e-3, 2.5e-4),
    (ChiralPi.optimal_flatness(), np.pi, 101, 1.4e-3, 1.2e-3, 1.0e-4),
]


@pytest.mark.parametrize("model,w,n,trg,f,viol", OLD)
def test_reproduces_report_maps_in_old_units(model, w, n, trg, f, viol):
    kx = np.linspace(-w, w, n)
    dk2 = (kx[1] - kx[0]) ** 2
    g, F = quantum_geometry(model, np.stack(np.meshgrid(kx, kx), -1))
    tr = g[..., 0, 0] + g[..., 1, 1]
    for ours, old in [(tr.max() * dk2, trg), (np.abs(F).max() * dk2, f),
                      ((tr - np.abs(F)).max() * dk2, viol)]:
        assert old * 0.85 <= ours <= old * 1.2
