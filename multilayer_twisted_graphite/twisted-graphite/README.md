# twisted-graphite

Electronic structure of **chiral twisted graphite**, an infinite stack of graphene layers each rotated by the same small angle θ, with and without an out-of-plane magnetic field.

Twisted bilayer graphene made "twistronics" famous; this model extends the idea to three dimensions ([Wu, Zhang & Das Sarma, PRR 2, 022010 (2020)](https://doi.org/10.1103/PhysRevResearch.2.022010)). The screw symmetry of the stack turns the out-of-plane direction into a momentum k_z, and the bands host type-I and type-II Weyl points along it.

![In-plane bands](docs/figures/inplane_bands_B0_1.1deg.png)

## What it computes

| | Model | Method |
|---|---|---|
| **B = 0** | `TwistedGraphiteB0` | Plane-wave expansion of the continuum Hamiltonian, with a symmetric kinetic-energy cutoff ħv_F\|𝒢\| < E_cut |
| **B ≠ 0** | `TwistedGraphiteLL` | Bistritzer–MacDonald Landau-level basis \|n, α, j⟩ for rational flux Φ₀/Φ = p/q |

For both models you can compute:

- band structures along in-plane paths and along k_z
- the k_z velocity operator ∂H/∂k_z (input for Kubo-formula transport)
- Zak phases from a discrete Wilson loop along k_z

The `TwistedGraphiteB0` model also gives energies on arbitrary in-plane grids (Fermi-surface cross-sections), and `chemical_potential` finds the Fermi level. The `TwistedGraphiteLL` model gives the magnetic field in tesla for each p/q, the number of Landau levels needed for a given energy cutoff, and Hofstadter butterflies.

<p>
<img src="docs/figures/kz_bands_landau_levels.png" width="100%">
</p>
<p>
<img src="docs/figures/hofstadter_butterfly_2.1deg.png" width="48%">
<img src="docs/figures/kz_bands_B0.png" width="48%">
</p>

Fermi-surface cross-sections at θ = 2.1° (hole pockets in blue, electron pockets in red):

<p>
<img src="docs/figures/fermi_surface_slices.png" width="100%">
</p>

## Installation

```bash
git clone https://github.com/bobbybabs/computational_projects_student.git
cd computational_projects_student/multilayer_twisted_graphite/twisted-graphite
pip install -e ".[dev]"
```

Requires Python ≥ 3.10 with NumPy ≥ 2.0, SciPy, Matplotlib and ASE (for band paths).

## Quick start

```python
import numpy as np
from twisted_graphite import TwistedGraphiteB0, TwistedGraphiteLL

# Zero field: plane-wave model at 1.1 degrees
model = TwistedGraphiteB0(theta=1.1).init_mesh(ecut=1.0)       # energies in eV
energies, x, ticks, labels = model.bands_inplane(path="KGBAK")
kz, e_kz = model.bands_kz(npoints=301)                          # k_z in units of 2π/c

# Magnetic field: flux ratio p/q = 2, Landau levels up to 1 eV
ll = TwistedGraphiteLL(theta=2.1)                               # energies in meV
print(f"B = {ll.field_tesla(2, 1):.2f} T")                      # 8.84 T
max_l = ll.levels_for_cutoff(2, 1, cutoff_mev=1000)             # 102 levels
kz, e_ll = ll.bands_kz(p=2, q=1, max_l=max_l)
```

[`examples/reproduce_report_figures.ipynb`](examples/reproduce_report_figures.ipynb) regenerates every figure shown here. It is stored with its outputs, so the figures and convergence checks can be read on GitHub without running anything.

## Convergence

Both models are truncated in energy, and the notebook measures the error of the levels near charge neutrality:

| | Truncation | Converged to about 1 meV with |
|---|---|---|
| B = 0, θ = 1.1° | ħv_F\|𝒢\| < E_cut | E_cut = 1 eV (85 plane waves) |
| B = 0, θ = 2.1° | | E_cut = 1.25 eV; at 1 eV (19 plane waves) some levels are off by 11 meV |
| B ≠ 0 | ħω_c √N_LL | a 1 eV cutoff: 102 levels at 8.84 T (2.1°), 371 levels at 2.42 T (1.1°) |

The number of Landau levels needed grows as 1/B. The report used 60 levels at both angles. That is adequate at 2.1° (errors of 3 meV) but not at 1.1°, where 60 levels reach only 0.4 eV: half of the states within 100 meV of charge neutrality are missing. The Landau-level figure above uses the 1 eV cutoff.

## How it works

**Zero field.** In the gauge where the Dirac cones of every layer sit at Γ, the Bloch Hamiltonian (valley +K) is

$$H(\mathbf{k}, k_z) = \hbar v_F\, \mathbf{k}\cdot\boldsymbol{\sigma} + e^{ik_z}\,T(\mathbf{r}) + e^{-ik_z}\,T^\dagger(\mathbf{r}), \qquad T(\mathbf{r}) = \sum_{j} T_j\, e^{i\mathbf{g}_j\cdot\mathbf{r}}.$$

Expanding in plane waves **k** + 𝒢, with 𝒢 = mκ₊ + nκ₋, the kinetic term is block-diagonal and tunnelling only couples 𝒢 − 𝒢′ = ±**g**_j. That gives a sparse 2N × 2N matrix. Cutting off on kinetic energy rather than on |m|, |n| keeps the C₃/C₆ symmetry of the basis, which a square cutoff breaks.

**Finite field.** For rational flux the Hamiltonian is periodic on a "magnetic hopping" chain of q guiding centres. Tunnelling between Landau levels n, m enters through form factors F_nm(z) built from associated Laguerre polynomials, giving matrices of size 2q(N_LL + 1).

**Performance.** The form factors depend only on (n, m), so they are computed once per Hamiltonian as a vectorised (N_LL + 1)² array instead of inside the sublattice and guiding-centre loops. At 60 Landau levels this builds the Hamiltonian about **140× faster** than the original research code, with identical results.

## Tests

```bash
pytest
```

The suite checks:

- Hamiltonians are Hermitian, and the plane-wave mesh is symmetric under 𝒢 → −𝒢.
- With zero tunnelling, the spectrum reduces exactly to decoupled graphene Dirac cones.
- The velocity operators match a finite-difference derivative of H.
- The Landau-level form factors match the closed-form expression.
- The magnetic fields reproduce the report's values (8.84 T at 2.1°, 2.42 T at 1.1°).
- Band energies agree with stored outputs of the original research code to 10⁻¹⁰.
- The spectrum obeys E_n(**k**, k_z) = −E_{−n}(−**k**, k_z + ½), so the Fermi level at charge neutrality is zero.
- The Landau-level spectrum converges with the energy cutoff, and 60 levels are measurably short of it.

## Units and conventions

- Lengths in Å, momenta in Å⁻¹; k_z is dimensionless, in units of 2π/c (BZ: k_z ∈ [−0.5, 0.5]).
- `TwistedGraphiteB0` uses eV; `TwistedGraphiteLL` uses meV; `velocity_z` returns ∂H/∂(2πk_z) in eV. Multiply by c/ħ for a physical velocity.
- Parameters: w_AA = 90 meV, w_AB = 117 meV, a₀ = 2.46 Å.

## Status

The band-structure, Landau-level and Hofstadter parts are complete. A magnetoresistance calculation (Kubo formula for σ_zz with tetrahedron Brillouin-zone integration) was developed in the same project and is not yet included here. See [CHANGELOG.md](CHANGELOG.md) for the corrections made when this code was cleaned up.

## Background and acknowledgements

This code was written for a Master's specialisation project, *Magnetoresistance calculation in multilayer twisted graphite*, at the Chair of Computational Condensed Matter Physics (C3MP), EPFL, under Prof. Oleg Yazyev, supervised by Yifei Guan and Yaroslav Zhumagulov.

Key references:

- F. Wu, R.-X. Zhang, S. Das Sarma, *Three-dimensional topological twistronics*, PRR 2, 022010 (2020)
- R. Bistritzer, A. H. MacDonald, *Moiré butterflies in twisted bilayer graphene*, PRB 84, 035440 (2011)
- Y. Sheffer, A. Stern, *Chiral magic-angle twisted bilayer graphene in a magnetic field*, PRB 104, L121405 (2021)

## License

MIT, see [LICENSE](LICENSE).
