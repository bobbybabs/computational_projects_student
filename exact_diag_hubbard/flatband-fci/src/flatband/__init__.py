"""Flat Chern bands, their quantum geometry, and interacting electrons projected onto them.

Modules
-------
bands     Haldane, extended Haldane, chiral-pi and Dirac models, Brillouin-zone grids,
          flatness, form factors
geometry  Berry curvature, quantum metric, Chern number, trace condition
hubbard   momentum-sector exact diagonalisation of the projected interaction
chain     real-space exact diagonalisation of the one-dimensional Hubbard chain
plots     figures (arrays in, one figure out)
"""

from .bands import (ChiralPi, DiracContinuum, ExtendedHaldane, FormFactorTable, Haldane,
                    band_path, bandwidth_and_gap, box_grid, bz_grid, flatness_ratio,
                    form_factor_norm, line_flatness_ratio, neighbour_vectors, optimize_flatness)
from .chain import chain_hamiltonian, chain_spectrum, degeneracies
from .geometry import (berry_curvature, chern_number, fhs_berry_flux, metric_trace,
                       quantum_geometry, trace_condition, zone_outline)
from .hubbard import (Spectrum, Torus, build_sectors, coulomb, diagonalize, ground_manifold,
                      laughlin_sectors, nearest_neighbour, sector_labels, spectral_flow,
                      zhang_das_sarma)

__version__ = "0.1.0"
