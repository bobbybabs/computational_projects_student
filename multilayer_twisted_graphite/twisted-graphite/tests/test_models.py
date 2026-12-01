from pathlib import Path

import numpy as np
import pytest
from scipy.special import eval_genlaguerre, gammaln

from twisted_graphite import (TwistedGraphiteB0, TwistedGraphiteLL, chemical_potential,
                              fermi_dirac, form_factors, minus_dfermi_de, rational_fluxes,
                              total_occupation)
from twisted_graphite.constants import HBAR_VF

REF = np.load(Path(__file__).parent / "data" / "reference_original_code.npz")


@pytest.fixture(scope="module")
def b0():
    return TwistedGraphiteB0(theta=1.1).init_mesh(ecut=1.0)


# --------------------------------------------------------------- B = 0 model
def test_b0_hamiltonian_is_hermitian(b0):
    h = b0.hamiltonian(k=(0.003, -0.002), kz=0.17)
    assert np.allclose(h, h.conj().T)


def test_b0_mesh_is_symmetric(b0):
    """Kinetic-energy cutoff keeps the mesh invariant under G -> -G."""
    G = {tuple(np.round(g, 10)) for g in b0.G}
    assert all(tuple(np.round(-g, 10)) in G for g in b0.G)


def test_b0_decoupled_layers_give_graphene_dirac_cones():
    model = TwistedGraphiteB0(theta=1.1, w_aa=0.0, w_ab=0.0).init_mesh(ecut=1.0)
    k = np.array([0.002, 0.001])
    e = np.linalg.eigvalsh(model.hamiltonian(k=k, kz=0.3))
    cones = HBAR_VF * np.linalg.norm(k + model.G, axis=1)
    assert np.allclose(e, np.sort(np.concatenate([-cones, cones])))


def test_b0_velocity_is_hermitian_derivative(b0):
    kz, dkz = 0.21, 1e-6
    v = b0.velocity_z(kz)
    assert np.allclose(v, v.conj().T)
    dh = (b0.hamiltonian(kz=kz + dkz) - b0.hamiltonian(kz=kz - dkz)) / (2 * dkz)
    assert np.allclose(v, dh / (2 * np.pi), atol=1e-6)


def test_b0_matches_original_code(b0):
    e_in, *_ = b0.bands_inplane(npoints=30)
    _, e_kz = b0.bands_kz(npoints=11)
    assert np.allclose(e_in, REF["b0_inplane"], atol=1e-10)
    assert np.allclose(e_kz, REF["b0_kz"], atol=1e-10)


def test_b0_zak_phase_in_range(b0):
    phase, eig = b0.zak_phase(np.linspace(-0.5, 0.5, 21))
    assert 0 <= phase <= np.pi
    assert eig.shape == (b0.n_pw,)


def test_b0_bands_at_matches_hamiltonian(b0):
    k = np.array([[0.003, -0.002], [0.0, 0.0], [-0.004, 0.001]])
    e = b0.bands_at(k.reshape(3, 1, 2), kz=0.17)
    assert e.shape == (3, 1, 2 * b0.n_pw)
    for point, row in zip(k, e[:, 0]):
        assert np.allclose(row, np.linalg.eigvalsh(b0.hamiltonian(k=point, kz=0.17)))
    with pytest.raises(ValueError):
        b0.bands_at(np.zeros((4, 3)))


def test_b0_zone_outline_passes_through_the_k_point(b0):
    """The corner K = -(kappa_+ + kappa_-) / 3 of the special-point list is a vertex of the zone."""
    K = -(b0.recip_basis[0] + b0.recip_basis[1]) / 3
    outline = b0.zone_outline()
    assert outline.shape == (7, 2) and np.allclose(outline[0], outline[-1])
    assert np.min(np.linalg.norm(outline - K, axis=1)) < 1e-12


def test_b0_spectrum_is_symmetric_so_the_fermi_level_is_zero():
    """E_n(k, kz) and -E_n(-k, kz + 1/2) pair up, so charge neutrality sits at E = 0."""
    model = TwistedGraphiteB0(theta=2.1).init_mesh(ecut=1.0)
    u = (np.arange(6) + 0.5) / 6 - 0.5
    k = u[:, None, None] * model.recip_basis[0] + u[None, :, None] * model.recip_basis[1]
    e = np.array([model.bands_at(k, kz) for kz in (np.arange(6) + 0.5) / 6 - 0.5])
    assert np.allclose(np.sort(e.ravel()), np.sort(-e.ravel()), atol=1e-10)
    assert chemical_potential(e, e.size / 2, temperature=4.0) == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------- Landau-level model
def _fnm_scalar(zx, zy, n, m):
    """Original scalar form factor, used as a reference."""
    z2 = zx ** 2 + zy ** 2
    if n >= m:
        return np.exp((gammaln(m + 1) - gammaln(n + 1)) / 2 + np.log(-zx + 1j * zy) * (n - m)
                      - z2 / 2) * eval_genlaguerre(m, n - m, z2)
    return np.exp((gammaln(n + 1) - gammaln(m + 1)) / 2 + np.log(zx + 1j * zy) * (m - n)
                  - z2 / 2) * eval_genlaguerre(n, m - n, z2)


def test_form_factors_match_scalar_formula():
    F = form_factors(0.4, -0.7, 8)
    ref = np.array([[_fnm_scalar(0.4, -0.7, n, m) for m in range(9)] for n in range(9)])
    assert np.allclose(F, ref)


def test_field_matches_report_values():
    # Report: B = 8.84 T at 2.1 deg and B = 2.42 T at 1.1 deg, for p/q = 2/1.
    assert TwistedGraphiteLL(2.1).field_tesla(2, 1) == pytest.approx(8.84, abs=0.01)
    assert TwistedGraphiteLL(1.1).field_tesla(2, 1) == pytest.approx(2.42, abs=0.01)


def test_cyclotron_energy_and_level_cutoff():
    """Graphene: E_1 = v sqrt(2 hbar e B) = 36.3 meV sqrt(B / T) at v = 1e6 m/s."""
    model = TwistedGraphiteLL(2.1)
    expected = 36.28 * 0.92 * np.sqrt(model.field_tesla(2, 1))
    assert model.cyclotron_energy(2, 1) == pytest.approx(expected, rel=2e-3)
    n = model.levels_for_cutoff(2, 1, 1000.0)
    assert model.cyclotron_energy(2, 1) * np.sqrt(n) >= 1000.0 > model.cyclotron_energy(2, 1) * np.sqrt(n - 1)
    # the number of levels needed grows as 1 / B
    assert TwistedGraphiteLL(1.1).levels_for_cutoff(2, 1) > 3 * n
    with pytest.raises(ValueError):
        model.levels_for_cutoff(2, 1, -1.0)


def test_ll_spectrum_converges_with_the_energy_cutoff():
    """Levels within 100 meV at 2.1 deg, 8.8 T: a 1 eV cutoff is within 1.5 meV of a 2 eV one,
    while levels keep moving by more than 2 meV at 60 Landau levels."""
    model = TwistedGraphiteLL(2.1)
    def spectrum(max_l):
        return np.linalg.eigvalsh(model.hamiltonian(2, 1, kz=0.1, max_l=max_l))
    reference = spectrum(model.levels_for_cutoff(2, 1, 2000.0))
    window = reference[np.abs(reference) < 100]
    def error(max_l):
        return np.abs(window[:, None] - spectrum(max_l)[None, :]).min(axis=1).max()
    assert error(model.levels_for_cutoff(2, 1, 1000.0)) < 1.5
    assert error(60) > 2.0


@pytest.mark.parametrize("p,q", [(2, 1), (1, 3), (3, 5)])
def test_ll_hamiltonian_is_hermitian(p, q):
    h = TwistedGraphiteLL(2.1).hamiltonian(p, q, kz=0.1, max_l=8, kx=0.01, ky=0.02)
    assert np.allclose(h, h.conj().T)


def test_ll_velocity_is_hermitian_derivative():
    model, kz, dkz = TwistedGraphiteLL(2.1), 0.13, 1e-6
    v = model.velocity_z(1, 3, kz, max_l=6)          # eV
    assert np.allclose(v, v.conj().T)
    dh = (model.hamiltonian(1, 3, kz + dkz, max_l=6)
          - model.hamiltonian(1, 3, kz - dkz, max_l=6)) / (2 * dkz)   # meV
    assert np.allclose(v, dh / (2 * np.pi) / 1000, atol=1e-6)


def test_ll_matches_original_code():
    model = TwistedGraphiteLL(2.1)
    e = np.linalg.eigvalsh(model.hamiltonian(2, 1, 0.13, max_l=15))
    assert np.allclose(e, REF["ll_p2q1"], atol=1e-8)
    e = np.linalg.eigvalsh(model.hamiltonian(1, 3, 0.0, max_l=6, kx=0.01, ky=0.02))
    assert np.allclose(e, REF["ll_p1q3"], atol=1e-8)


# ------------------------------------------------------------- helpers
def test_rational_fluxes_are_coprime_and_sorted():
    p, q, r = rational_fluxes(10)
    assert np.all(np.gcd(p, q) == 1)
    assert np.all(np.diff(r) > 0)
    assert r.min() > 0 and r.max() <= 1


def test_fermi_dirac():
    assert fermi_dirac(0.0, 0.0) == pytest.approx(0.5)
    e = np.linspace(-0.01, 0.01, 20001)
    weight = minus_dfermi_de(e, 0.0, temperature=10.0)
    # -df/dE integrates to 1 over a window much wider than k_B T.
    assert np.trapezoid(weight, e) == pytest.approx(1.0, rel=1e-3)


def test_chemical_potential():
    e = np.array([-1.0, -0.2, 0.3, 2.0])
    mu = chemical_potential(e, 2, temperature=10.0)
    assert -0.2 < mu < 0.3
    assert total_occupation(e, mu, temperature=10.0) == pytest.approx(2.0, abs=1e-9)
    # one electron in two levels 2 meV apart at 300 K: mu is the midpoint
    assert chemical_potential(np.array([0.0, 2.0]), 1, 300.0, "meV") == pytest.approx(1.0, abs=1e-9)
    for bad in [lambda: chemical_potential(e, 0), lambda: chemical_potential(e, 4),
                lambda: chemical_potential(e, 2, temperature=0.0),
                lambda: chemical_potential(e, 2, energy_unit="J"),
                lambda: chemical_potential(np.array([]), 1)]:
        with pytest.raises(ValueError):
            bad()
