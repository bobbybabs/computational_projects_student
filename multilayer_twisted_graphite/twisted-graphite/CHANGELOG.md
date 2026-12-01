# Changelog

## 0.1.0: cleanup of the original research code

### Unchanged results
Band energies (B = 0 in-plane and k_z bands, Landau-level spectra) agree with the original
`twistedGraphite_revised3.py` to machine precision. Reference outputs from the original code are stored
in `tests/data/` and checked by the test suite.

### Corrections
- **Zak phase**: the Wilson-loop product was initialised with a matrix of ones
  (`np.ones((N, N))`) instead of the identity. Because that matrix has rank 1, the
  phase always came out as 0. Now uses `np.eye(N)`. The Landau-level version also
  started the loop at `kz = 0` instead of `kz_values[0]`; fixed.
- **Velocity operator**: `get_vZ` / `get_Vz` returned the anti-Hermitian matrix
  `A - A†`. The derivative of `exp(i kz) T + h.c.` is `i (A - A†)`, which is
  Hermitian, so a factor `i` was added. It is checked against a finite-difference derivative.
- **Fermi-Dirac occupation**: removed a spurious `- 0.5` inside the Fermi function.
- **-df/dE**: corrected `beta / (16 cosh²)` to `beta / (4 cosh²(beta (E - mu) / 2))`,
  written in an overflow-free form with physical k_B (the old `k_B = 1` workaround is removed).
  Temperature is now a parameter.
- **Diagonal potentials** in the Landau-level model (`sublattice_potential`, `layer_potential`) were
  added before Hermitisation and therefore doubled; they are now added once. The default
  (zero) potentials and the truncated-level cutoff energy (2·10⁴ meV) are unchanged.

### Refactoring
- Split into a package: `bzero.py`, `landau.py`, `hofstadter.py`, `topology.py`, `statistics.py`, `constants.py`.
- Vectorised Landau-level form factors and Hamiltonian assembly (~140× faster at 60 Landau levels).
- Vectorised the plane-wave kinetic term and mesh construction.
- Removed unused code (`fft`, `ifft`, real-space grid, duplicated plotting routines) and plotting from the models.
- Documented units and conventions; the twist angle is in degrees everywhere.

### Added
- `TwistedGraphiteB0.bands_at` (energies on arbitrary in-plane grids) and `zone_outline`;
  Fermi-surface cross-sections in the notebook.
- `chemical_potential` (Fermi level from the occupations). At charge neutrality it is zero, by the
  exact symmetry E_n(k, kz) = -E_-n(-k, kz + 1/2).
- `TwistedGraphiteLL.cyclotron_energy` and `levels_for_cutoff`: the Landau-level truncation as an
  energy cutoff.
- `plots.py`: one function per figure (arrays in, figure out). The notebook no longer builds
  figures inline.
- Convergence checks in the notebook, and tests for all of the above.

### Findings about the report's figures
- **Landau levels at 1.1 degrees (Fig. 5a) are not converged.** 60 levels at 2.42 T reach 0.4 eV:
  13 of the 25 levels within 100 meV of charge neutrality are present, shifted by up to 14 meV.
  A 1 eV cutoff needs 371 levels. At 2.1 degrees (8.84 T) 60 levels are within 3.5 meV.
- **Plane waves at 2.1 degrees.** A 1 eV cutoff keeps 19 plane waves and leaves errors of 11 meV in
  the bands within 0.2 eV; the notebook uses 2 eV there. At 1.1 degrees 1 eV is fine (1.3 meV).
- **Zak phase.** With half of the bands occupied, the Wilson loop at Gamma is undefined because the
  two bands at charge neutrality touch along kz: its value changes with the kz grid. It converges
  at in-plane momenta where the gap is open, which is what the notebook now shows.
