import numpy as np
import pytest

from flatband.bands import (ChiralPi, DiracContinuum, ExtendedHaldane, FormFactorTable, Haldane,
                            bandwidth_and_gap, bz_grid, flatness_ratio, form_factor_norm,
                            line_flatness_ratio, neighbour_vectors, optimize_flatness)

EXTENDED = ExtendedHaldane(3.18, 1.0, 0.56, t3=-0.03, t4=0.15, t5=0.01, phi3=0.2)
MODELS = [Haldane.optimal_flatness(), ChiralPi.optimal_flatness(), EXTENDED]
RNG = np.random.default_rng(1)


@pytest.mark.parametrize("model", MODELS)
def test_hermitian_and_analytic_bands(model):
    k = RNG.normal(size=(30, 2))
    H = model.hamiltonian(k)
    assert np.allclose(H, np.swapaxes(H.conj(), -1, -2))
    assert np.allclose(model.bands(k), np.linalg.eigvalsh(H))


@pytest.mark.parametrize("model", MODELS)
def test_reciprocal_lattice(model):
    assert np.allclose(model.reciprocal @ model.bravais.T, 2 * np.pi * np.eye(2))


@pytest.mark.parametrize("model", MODELS)
def test_periodicity_up_to_embedding(model):
    """H(k + G) = D^dagger H(k) D, so bands are periodic and u(k + G) = D^dagger u(k)."""
    k = RNG.normal(size=(10, 2))
    for G in model.reciprocal:
        D = np.diag(model.embedding(G))
        assert np.allclose(model.hamiltonian(k + G), D.conj().T @ model.hamiltonian(k) @ D)
        assert np.allclose(model.bands(k + G), model.bands(k))


def test_haldane_gapless_without_time_reversal_breaking():
    model = Haldane(t1=1.0, t2=0.0, phi=0.0)
    e = model.bands(model.high_symmetry_points()["K"])
    assert e[1] - e[0] == pytest.approx(0.0, abs=1e-12)


# --------------------------------------------------- results of the old reports
def test_flatness_ratios():
    # chiral-pi: 0.207 as in the report; Haldane: 0.166 over the full zone (report: 0.155 on a line)
    assert flatness_ratio(ChiralPi.optimal_flatness(), 200) == pytest.approx(0.207, abs=1e-3)
    assert flatness_ratio(Haldane.optimal_flatness(), 200) == pytest.approx(0.166, abs=1e-3)


@pytest.mark.parametrize("model,lo,hi", [(Haldane.optimal_flatness(), 0.55, 1.0),
                                         (ChiralPi.optimal_flatness(), 0.85, 1.0)])
def test_form_factor_norm_matches_report_fig8(model, lo, hi):
    """|<u(k+q)|u(k)>| for q = (1, 1) over the report's plotting window."""
    w = 4 * np.pi / (3 * np.sqrt(3)) if isinstance(model, Haldane) else np.pi
    kx = np.linspace(-w, w, 100)
    k = np.stack(np.meshgrid(kx, kx), -1)
    ff = form_factor_norm(model, k, np.array([1.0, 1.0]))
    assert ff.min() == pytest.approx(lo, abs=0.01) and ff.max() == pytest.approx(hi, abs=1e-3)


# ---------------------------------------------------------- longer-range hoppings
def test_neighbour_shells_of_the_honeycomb_lattice():
    """3, 6, 3, 6, 6 neighbours at distances 1, sqrt 3, 2, sqrt 7, 3."""
    ab = Haldane.orbital_positions[1] - Haldane.orbital_positions[0]
    counts = [len(neighbour_vectors(Haldane.bravais, off, d))
              for off, d in [(ab, 1.0), (np.zeros(2), np.sqrt(3)), (ab, 2.0), (ab, np.sqrt(7)),
                             (np.zeros(2), 3.0)]]
    assert counts == [3, 6, 3, 6, 6]
    assert np.allclose(sorted(map(tuple, neighbour_vectors(Haldane.bravais, ab, 1.0))),
                       sorted(map(tuple, -Haldane.a)))
    with pytest.raises(ValueError):
        neighbour_vectors(Haldane.bravais, ab, 1.5)


def test_extended_haldane_reduces_to_haldane():
    h = Haldane.optimal_flatness()
    k = RNG.normal(size=(20, 2))
    assert np.allclose(ExtendedHaldane(h.t1, h.t2, h.phi).hamiltonian(k), h.hamiltonian(k))


def test_extended_haldane_matches_literature_flat_band():
    """Wang, Gu, Gong & Sheng, PRL 107, 146803 (2011): H = -sum t c+c with t = 1, t' = 0.6,
    t'' = -0.58, phi = 0.4 pi has a band with gap / width of about 50."""
    width, gap = bandwidth_and_gap(ExtendedHaldane(-1.0, -0.6, 0.4 * np.pi, t3=0.58), 200)
    assert gap / width == pytest.approx(50.5, abs=1.0)


REPORT_TABLE = [(Haldane.optimal_flatness(), 0.1550, 0.166),
                (ExtendedHaldane(5.94, 1.94, 0.634, t3=0.374), 0.0817, 0.294),
                (ExtendedHaldane(7.72, 2.48, 0.554, t3=0.246, t4=0.232), 0.0403, 0.119)]


@pytest.mark.parametrize("model,reported,full_zone", REPORT_TABLE)
def test_report_table_holds_on_a_cut_only(model, reported, full_zone):
    """TPIVa, Table 1: the quoted ratios are those of the cut k_y = 0, |k_x| <= 2 pi / 3
    (to the precision of the rounded parameters). Over the whole zone they are larger."""
    on_cut = line_flatness_ratio(model, (1.0, 0.0), 2 * np.pi / 3)
    assert on_cut == pytest.approx(reported, abs=0.012)
    assert flatness_ratio(model, 200) == pytest.approx(full_zone, abs=2e-3)
    assert on_cut < flatness_ratio(model, 200)


def test_flatness_objective_rejects_small_gaps():
    """At t1 = -t3 = t2, phi = 2 pi / 3 an exactly flat band touches the upper band."""
    touching = ExtendedHaldane(1.0, 1.0, 2 * np.pi / 3, t3=-1.0)
    width, gap = bandwidth_and_gap(touching, 60)
    assert width < 1e-9 and gap < 1e-2
    assert flatness_ratio(touching, 60, min_gap=1.0) == np.inf
    with pytest.raises(ValueError):
        line_flatness_ratio(touching, (0.0, 0.0), 1.0)


def test_optimize_flatness_recovers_haldane_optimum():
    result = optimize_flatness(lambda x: Haldane(x[0], 1.0, x[1]), [3.0, 0.7], n=48, min_gap=1.0)
    assert result.fun == pytest.approx(0.166, abs=2e-3)
    assert result.x == pytest.approx([3.11, 0.68], abs=0.05)


def test_dirac_continuum_bands():
    k = RNG.normal(size=(10, 2))
    e = DiracContinuum(0.5).bands(k)
    assert np.allclose(e[:, 1], np.sqrt(np.sum(k ** 2, -1) + 0.25)) and np.allclose(e[:, 0], -e[:, 1])


# ------------------------------------------------------------------ form factors
@pytest.mark.parametrize("model", MODELS)
def test_form_factor_table(model):
    t = FormFactorTable(model, 6, 5)
    assert np.allclose(t.lam(0, 0), 1.0)
    for qi, qj in [(1, 0), (2, 3), (-1, 4), (5, -2), (7, 9)]:     # incl. umklapp transfers
        lam = t.lam(qi, qj)
        q = qi / 6 * model.reciprocal[0] + qj / 5 * model.reciprocal[1]
        assert np.allclose(np.abs(lam), form_factor_norm(model, t.k, q))
        back = np.roll(np.roll(t.lam(-qi, -qj), -qi, axis=0), -qj, axis=1)
        assert np.allclose(back, lam.conj())          # lambda_{-q}(k+q) = lambda_q(k)^*


@pytest.mark.parametrize("model", MODELS)
def test_umklapp_form_factors(model):
    """With orbital positions in the Bloch phases, lambda_{q+G}(k) != lambda_q(k): the
    embedding adds sublattice-dependent phases. The table must agree with a direct
    evaluation at k + q + G (through the gauge-invariant norm)."""
    t = FormFactorTable(model, 4)
    G1 = model.reciprocal[0]
    q = 1 / 4 * model.reciprocal[0] + 2 / 4 * model.reciprocal[1]
    lam_q, lam_qG = t.lam(1, 2), t.lam(1 + 4, 2)
    assert np.allclose(np.abs(lam_qG), form_factor_norm(model, t.k, q + G1))
    assert not np.allclose(np.abs(lam_qG), np.abs(lam_q))


@pytest.mark.parametrize("model", MODELS)
def test_closed_loop_is_gauge_invariant(model):
    t1, t2 = FormFactorTable(model, 6), FormFactorTable(model, 6)
    t2.u = t2.u * np.exp(2j * np.pi * RNG.random(t2.u.shape[:-1] + (1,)))
    def loop(t):
        return (t.lam(1, 0) * np.roll(t.lam(0, 2), -1, 0)
                * np.roll(np.roll(t.lam(-1, -2), -1, 0), -2, 1))
    assert np.allclose(loop(t1), loop(t2))
    assert not np.allclose(t1.lam(1, 0), t2.lam(1, 0))
