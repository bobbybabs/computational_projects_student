import numpy as np
import pytest

from flatband.chain import (bonds, chain_hamiltonian, chain_spectrum, configurations,
                            degeneracies, hopping_matrix)


def test_two_sites_analytic():
    """Report, eq. 5: E = (U -/+ sqrt(U^2 + 16 t^2)) / 2, 0 (x3), U."""
    levels = degeneracies(chain_spectrum(2, t=1.0, U=1.0))
    assert [m for _, m in levels] == [1, 3, 1, 1]
    assert [e for e, _ in levels] == pytest.approx([(1 - np.sqrt(17)) / 2, 0.0, 1.0,
                                                    (1 + np.sqrt(17)) / 2], abs=1e-12)


def test_report_fig1_four_and_eight_sites():
    """Open chains at half filling, U = t = 1 (report, Fig. 1)."""
    four = degeneracies(chain_spectrum(4))
    assert four[0] == (pytest.approx(-3.58, abs=5e-3), 1)
    assert four[1] == (pytest.approx(-2.60, abs=5e-3), 3)
    assert four[-1][0] == pytest.approx(5.58, abs=5e-3)
    assert [m for e, m in four if abs(e) < 1e-9] == [10]
    # 8 sites: ground state in the S_z = 0 sector, triplet also visible in S_z = 1
    e0 = np.linalg.eigvalsh(chain_hamiltonian(8, 4, 4).toarray())[0]
    e1 = np.linalg.eigvalsh(chain_hamiltonian(8, 5, 3).toarray())[0]
    assert e0 == pytest.approx(-7.69, abs=5e-3) and e1 == pytest.approx(-7.14, abs=5e-3)


@pytest.mark.parametrize("n_sites,periodic", [(5, False), (6, True), (6, False)])
def test_free_fermions(n_sites, periodic):
    """U = 0: the ground state fills the lowest one-particle levels for each spin."""
    one_particle = np.linalg.eigvalsh(hopping_matrix(configurations(n_sites, 1), n_sites,
                                                     periodic=periodic).toarray())
    n_up, n_down = n_sites // 2, n_sites - n_sites // 2
    e0 = np.linalg.eigvalsh(chain_hamiltonian(n_sites, n_up, n_down, U=0.0,
                                              periodic=periodic).toarray())[0]
    assert e0 == pytest.approx(one_particle[:n_up].sum() + one_particle[:n_down].sum())


def test_ring_dispersion_and_bonds():
    e = np.linalg.eigvalsh(hopping_matrix(configurations(6, 1), 6, periodic=True).toarray())
    assert np.allclose(e, np.sort(-2 * np.cos(2 * np.pi * np.arange(6) / 6)))
    assert bonds(2, periodic=True) == [(0, 1)]            # no double bond for two sites
    assert len(bonds(6, periodic=True)) == 6 and len(bonds(6)) == 5


@pytest.mark.parametrize("periodic", [True, False])
def test_hermitian_and_particle_hole_symmetric(periodic):
    """On a bipartite chain the N_up = N_down = L / 2 sector is symmetric about U L / 4
    (Shiba transformation combined with the sublattice sign change)."""
    H = chain_hamiltonian(6, 3, 3, U=2.5, periodic=periodic)
    assert abs(H - H.T).max() < 1e-14
    e = np.linalg.eigvalsh(H.toarray())
    assert np.allclose(e + e[::-1], 2.5 * 6 / 2)


def test_sector_sizes_and_validation():
    assert len(chain_spectrum(4)) == 70 and len(chain_spectrum(3, 2)) == 15
    for bad in [lambda: configurations(4, 5), lambda: configurations(40, 2),
                lambda: chain_spectrum(3, 7), lambda: degeneracies(np.array([])),
                lambda: hopping_matrix(np.array([2, 1]), 2)]:
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(TypeError):
        configurations(4.0, 2)
