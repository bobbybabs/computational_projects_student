# flatband-fci

Flat Chern bands on the honeycomb (Haldane) and square (chiral-π) lattices: how flat they can be made, their quantum geometry, and exact diagonalisation of interacting electrons projected onto them.

Fractional Chern insulators are lattice analogues of the fractional quantum Hall effect at zero magnetic field. They need a band that is nearly flat, topological, and geometrically close to a Landau level. This package computes those three properties for simple two-band models and then diagonalises the interacting problem at filling 1/3.

![Quantum geometry of the Haldane flat band](docs/figures/geometry_honeycomb.png)

## What it computes

| Module | Contents |
|---|---|
| `flatband.bands` | `Haldane`, `ExtendedHaldane` (third- to fifth-neighbour hoppings), `ChiralPi` and `DiracContinuum` models; Brillouin-zone grids; flatness ratio over the full zone or on a cut; flatness optimisation; form factors in a fixed gauge |
| `flatband.geometry` | Berry curvature and quantum metric from the band projector (gauge invariant); Chern numbers (Fukui–Hatsugai–Suzuki); trace condition |
| `flatband.hubbard` | Exact diagonalisation of a pair interaction projected onto the flat band: momentum sectors, bit-encoded basis, Coulomb, Zhang–Das Sarma and nearest-neighbour potentials, flux insertion for spectral flow |
| `flatband.chain` | Real-space exact diagonalisation of the one-dimensional Hubbard chain |
| `flatband.plots` | One function per figure: arrays in, figure out |

## Results

The notebooks are stored with their outputs, so everything below can be read on GitHub without running anything.

### [`01_flat_bands.ipynb`](notebooks/01_flat_bands.ipynb): how flat can the band be?

- Haldane model at the parameters of Neupert *et al.*: bandwidth/gap = 0.166 over the full Brillouin zone, Chern number 1. Chiral-π model at t₁/t₂ = √2: 0.207.
- Longer-range hoppings, optimised over the full zone: 0.166 (t₁, t₂) → 0.086 (+t₃) → 0.006 (+t₄) → 0.004 (+t₅), with the gap and the Chern number unchanged.
- Continuum Dirac fermion: closed-form curvature and metric, half-integer Chern number.

<p>
<img src="docs/figures/extended_haldane_bands.png" width="45%">
<img src="docs/figures/flatness_vs_range.png" width="45%">
</p>

### [`02_quantum_geometry.ipynb`](notebooks/02_quantum_geometry.ipynb): how close to a Landau level?

- Maps of the Berry curvature F, the quantum metric Tr g and the violation Tr g − |F| of the trace condition for both lattices.
- Integrated violation T = 0.066 (Haldane) and 0.078 (chiral-π), against |C| = 1. The band with t₃ and t₄ is both flatter and closer to ideal (T = 0.023).
- Phase diagram of the Haldane model from the numerical Chern number, matching |M| < 3√3 t₂ |sin φ| at every grid point.

<p>
<img src="docs/figures/haldane_phase_diagram.png" width="45%">
</p>

### [`03_exact_diagonalisation.ipynb`](notebooks/03_exact_diagonalisation.ipynb): is there a fractional Chern insulator?

- One-dimensional Hubbard chain with 2, 4 and 8 sites at half filling.
- 4 electrons on a 3 × 4 torus with Coulomb and Zhang–Das Sarma interactions, with and without the band dispersion.
- Nearest-neighbour repulsion V₁ at filling 1/3 for 6 electrons (3 × 6) and 8 electrons (4 × 6, 735 471 states): interaction scan and spectral flow under flux insertion.

Result for 8 electrons: at V₁ = 5 (several times the bandwidth) the three lowest states sit in the momentum sectors expected for Laughlin-like states, (0,0), (0,2), (0,4), and stay separated from all other states while a flux quantum is threaded through the torus in either direction. This holds for the Haldane band (gap 3 times the splitting of the triplet) and more clearly for the chiral-π band (10 times). At weaker interaction the low-energy states sit at half-zone momenta instead, as a charge-density wave would. The 6-electron torus is too narrow to decide. Caveats (two sizes, single-band projection at an interaction comparable to the band gap, no many-body Chern number) are listed at the end of the notebook.

<p>
<img src="docs/figures/spectrum_8e_V5.png" width="50%">
<img src="docs/figures/spectral_flow_8e_direction2.png" width="38%">
</p>

## Installation

```bash
git clone https://github.com/bobbybabs/computational_projects_student.git
cd computational_projects_student/exact_diag_hubbard/flatband-fci
pip install -e ".[dev]"
pytest
```

Requires Python ≥ 3.10 with NumPy ≥ 2.0, SciPy and Matplotlib.

## Quick start

```python
import numpy as np
from flatband import (Haldane, ExtendedHaldane, flatness_ratio, chern_number, trace_condition,
                      diagonalize, nearest_neighbour)

model = Haldane.optimal_flatness()                  # t2 = 1, t1 = 12 sqrt(3/43), cos(phi) = 3 sqrt(3/43)
flatness_ratio(model)                               # 0.166
chern_number(model)                                 # 1
trace_condition(model)                              # {'T': 0.066, 'chern': 1.0, 'min_pointwise': ...}

flat = ExtendedHaldane(3.166, 1.0, 0.540, t3=-0.010, t4=0.154)
flatness_ratio(flat)                                # 0.006

# 6 electrons in the flat band on a 3 x 6 torus, nearest-neighbour repulsion V1 = 5
spectrum = diagonalize(model, n_elec=6, n1=3, n2=6, potential=nearest_neighbour(5.0), n_eig=4)
spectrum.ground_manifold(3)                         # sectors, energies, spread, gap
```

The larger exact-diagonalisation runs are scripted:

```bash
python scripts/fci_study.py --model haldane --electrons 8 --size 4 6 --jobs 6
```

## How it works

**Geometry without a gauge.** The quantum geometric tensor is evaluated as Tr[P ∂ᵢP ∂ⱼP] from finite differences of the band projector P(**k**), and Chern numbers from normalised overlaps around plaquettes. Neither needs a smooth phase for the Bloch vectors.

**Projected interaction.** The Hamiltonian is the exact projection of ½ Σ V(r_ij) n_i n_j onto the lower band. The potential enters through its lattice Fourier transform V_αβ(**q**) between sublattices, and the Bloch vectors through orbital-resolved form factors. When **k** + **q** leaves the Brillouin zone, the Bloch vector is obtained from u(**k** + **G**) = D†(**G**) u(**k**), so all phases come from one diagonalisation and the spectrum does not depend on the gauge.

**Exact diagonalisation.** Many-body states are 64-bit integers (one bit per momentum), grouped by total momentum. Each sector Hamiltonian is assembled with vectorised bit operations, including the fermionic signs, and its lowest levels are found with Lanczos. Sectors run in parallel.

## Tests

```bash
pytest
```

The suite checks, among other things:

- The momentum-space Hamiltonian equals an independent real-space calculation with Slater determinants, for three potentials and with flux.
- Spectra are unchanged by a random phase on every Bloch vector; threading one flux quantum returns the spectrum.
- The projector and d-vector formulas for the curvature and the metric agree; Tr g ≥ |F| at every **k**; Chern numbers reproduce the Haldane phase diagram.
- The extended Haldane model reproduces the flat band of Wang *et al.* (gap/width ≈ 50).
- The Hubbard chain reproduces the two-site closed form and the report's 4- and 8-site energies.
- Numbers quoted in the two reports (flatness ratios, colour scales of the geometry maps, form-factor ranges).

## What changed with respect to the reports

This code replaces the MATLAB scripts written for the two semester projects. Results that changed:

- **Flatness of the Haldane band.** The report's 0.155 is the ratio along the cut k_y = 0. Over the full zone it is 0.166.
- **Longer-range hoppings.** The report's table (0.155 → 0.082 → 0.040) was also minimised along that cut. Over the full zone those parameters give 0.166, 0.294 and 0.119. A full-zone optimisation finds much flatter bands at different parameters (see above).
- **Geometry maps.** The report's maps are per plaquette of the plotting grid; here they are densities. Converted to the old units they agree. The divergences found with the angle-based formulas came from the branch cut of the azimuthal angle, not from the model.
- **Interacting model.** The MATLAB code used the integer grid indices as momenta and ignored reciprocal-lattice vectors in the form factors. The exact three-fold degeneracy of the model without form factors follows from a momentum-shift symmetry of that Hamiltonian. The present code projects a real-space interaction exactly.
- **Speed.** 8 electrons on 4 × 6: 342 s in MATLAB on 4 cores for a simpler Hamiltonian, about 60 s per spectrum on 5 cores here, for the full projected Hamiltonian with form factors.

## Background and acknowledgements

Written for two semester projects at the Chair of Computational Condensed Matter Physics (C3MP), EPFL, under Prof. Oleg Yazyev:

- *Designing topological bands with controllable flatness* (TPIVa, January 2024), supervised by Alex Kruchkov.
- *Effects of geometry on flat electronic bands using a Hubbard model with interactions* (TPIVb, August 2024), supervised by Yifei Guan and Alex Kruchkov.

Key references:

- F. D. M. Haldane, *Model for a quantum Hall effect without Landau levels*, PRL 61, 2015 (1988)
- T. Neupert, L. Santos, C. Chamon, C. Mudry, *Fractional quantum Hall states at zero magnetic field*, PRL 106, 236804 (2011)
- N. Regnault, B. A. Bernevig, *Fractional Chern insulator*, PRX 1, 021014 (2011)
- Y.-F. Wang, Z.-C. Gu, C.-D. Gong, D. N. Sheng, *Fractional quantum Hall effect of hard-core bosons in topological flat bands*, PRL 107, 146803 (2011)
- T. Fukui, Y. Hatsugai, H. Suzuki, *Chern numbers in discretized Brillouin zone*, JPSJ 74, 1674 (2005)
- R. Roy, *Band geometry of fractional topological insulators*, PRB 90, 165139 (2014)

## License

MIT, see [LICENSE](LICENSE).
