# Study log: do flat Chern bands at filling 1/3 host a fractional Chern insulator?

Models: Haldane band at Neupert's flattest parameters (t2 = 1, t1 = 12 sqrt(3/43) = 3.17,
cos(phi) = 3 sqrt(3/43); bandwidth 0.92, gap 5.55) and the chiral-pi band at t1/t2 = sqrt(2)
(bandwidth 1.17, gap 5.66). Lower band projected, band dispersion included (kinetic = 1).
Interaction: nearest-neighbour repulsion V1. "Spread" = energy range of the three lowest states,
"gap" = distance from the third to the fourth lowest state over all momentum sectors.
All numbers are in `data/*.npz` (written by `scripts/fci_study.py`) and shown in
`notebooks/03_exact_diagonalisation.ipynb`.

## Haldane, 6 electrons on 3 x 6 (18 564 states)

Laughlin counting: all three states in sector (0,3).

| V1 | three lowest sectors | spread | gap |
|---|---|---|---|
| 1.5 | (1,4) (2,2) (0,0) | 0.0084 | 0.0186 |
| 2.0 | (0,0) (2,2) (1,4) | 0.0013 | 0.0127 |
| 3.17 | (0,3) (0,3) (0,3) | 0.0274 | 0.0012 |
| 5.0 | (0,3) (0,3) (0,3) | 0.0352 | 0.0917 |
| 8.0 | (0,3) (0,3) (0,3) | 0.0812 | 0.1742 |

Spectral flow at V1 = 5: flux along direction 2 (N2 = 6) leaves the triplet isolated (gap 0.09
throughout). Flux along direction 1 (N1 = 3) does not: the gap closes and other sectors come
down. Three cells across are too few; inconclusive at this size.

## Haldane, 8 electrons on 4 x 6 (735 471 states, ~1 min per spectrum on 5 cores)

Laughlin counting: (0,0), (0,2), (0,4).

| V1 | three lowest sectors | spread | gap |
|---|---|---|---|
| 1.5 | (0,0) (2,3) (0,3) | 0.0029 | 0.0018 |
| 3.17 (= t1) | (0,3) (0,0) (2,0) | 0.0121 | 0.0473 |
| 5.0 | (0,2) (0,4) (0,0) | 0.0100 | 0.0296 |
| 8.0 | (0,2) (0,4) (0,0) | 0.0173 | 0.1355 |

- V1 = 1.5 and 3.17: low states at half-zone momenta -> consistent with a charge-density wave.
- V1 = 5 and 8: Laughlin sectors, gap growing with V1.
- Spectral flow at V1 = 5, both directions, 7 flux values in [0, 2 pi]: the three lowest states
  stay in (0,0), (0,2), (0,4) and the gap above them stays open (minimum 0.027, spread at most
  0.020). **The candidate FCI of the previous entry passes the spectral-flow test.**

## Chiral-pi

- 6 electrons on 3 x 6: no triplet for V1 = 1.5 ... 8 (a single state in (0,3) far below the rest).
- 8 electrons on 4 x 6, V1 = 5: Laughlin sectors, spread 0.046, gap 0.440; under flux in both
  directions the gap stays above 0.33. Clearer than the Haldane band.
- 8 electrons, V1 = 1.5: three lowest states all in (0,0), no gap.

## Open

- Projected limit (kinetic = 0) and a finer V1 scan between 3 and 5 on 4 x 6.
- 10 electrons on 5 x 6 (30 045 015 states): needs a matrix-free Lanczos.
- Many-body Chern number / entanglement spectrum to separate FCI from CDW.
- Same study for the flatter band with t3 and t4 (bandwidth/gap = 0.006).
