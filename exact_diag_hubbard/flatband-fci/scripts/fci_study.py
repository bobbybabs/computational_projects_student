"""Exact-diagonalisation study at filling 1/3: interaction scan and spectral flow.

Writes one .npz file per (model, system size) into data/. The 6-electron systems take
seconds; 8 electrons on 4 x 6 (735 471 states) take a few minutes per spectrum, which is
why the notebook reads these files instead of recomputing them.

    python scripts/fci_study.py --model haldane --electrons 8 --size 4 6 --jobs 6
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from flatband import ChiralPi, Haldane, diagonalize, nearest_neighbour

MODELS = {"haldane": Haldane.optimal_flatness, "chiral_pi": ChiralPi.optimal_flatness}
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def interaction_scan(model: object, n_elec: int, n1: int, n2: int, strengths: list[float],
                     n_eig: int, n_jobs: int) -> NDArray[np.float64]:
    """Lowest n_eig energies per sector for each V1, shape (len(strengths), n1 * n2, n_eig)."""
    if not strengths:
        raise ValueError("strengths is empty")
    return np.array([diagonalize(model, n_elec, n1, n2, nearest_neighbour(v), n_eig=n_eig,
                                 n_jobs=n_jobs).energies for v in strengths])


def flux_scan(model: object, n_elec: int, n1: int, n2: int, strength: float, direction: int,
              fluxes: NDArray[np.float64], n_eig: int, n_jobs: int) -> NDArray[np.float64]:
    """Lowest n_eig energies per sector for each flux threaded along `direction` (0 or 1),
    shape (len(fluxes), n1 * n2, n_eig)."""
    if direction not in (0, 1):
        raise ValueError(f"direction must be 0 or 1, got {direction}")
    out = []
    for theta in fluxes:
        flux = (theta, 0.0) if direction == 0 else (0.0, theta)
        out.append(diagonalize(model, n_elec, n1, n2, nearest_neighbour(strength), n_eig=n_eig,
                               flux=flux, n_jobs=n_jobs).energies)
    return np.array(out)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(MODELS), default="haldane")
    parser.add_argument("--electrons", type=int, default=6)
    parser.add_argument("--size", type=int, nargs=2, default=[3, 6], metavar=("N1", "N2"))
    parser.add_argument("--strengths", type=float, nargs="+", default=[1.5, 3.17, 5.0, 8.0])
    parser.add_argument("--flow-strength", type=float, default=5.0)
    parser.add_argument("--flow-steps", type=int, default=9)
    parser.add_argument("--levels", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    n1, n2 = args.size
    if 3 * args.electrons != n1 * n2:
        raise ValueError(f"filling 1/3 needs 3 * electrons = N1 * N2, got {args.electrons}, {n1} x {n2}")
    model = MODELS[args.model]()
    fluxes = np.linspace(0.0, 2 * np.pi, args.flow_steps)
    start = perf_counter()
    scan = interaction_scan(model, args.electrons, n1, n2, args.strengths, args.levels, args.jobs)
    print(f"interaction scan done after {perf_counter() - start:.0f} s", flush=True)
    flows = []
    for direction in (0, 1):
        flows.append(flux_scan(model, args.electrons, n1, n2, args.flow_strength, direction,
                               fluxes, args.levels, args.jobs))
        print(f"flux scan {direction} done after {perf_counter() - start:.0f} s", flush=True)
    path = DATA_DIR / f"{args.model}_{args.electrons}e_{n1}x{n2}.npz"
    DATA_DIR.mkdir(exist_ok=True)
    np.savez_compressed(path, strengths=np.array(args.strengths), scan=scan, fluxes=fluxes,
                        flow_direction_0=flows[0], flow_direction_1=flows[1],
                        flow_strength=args.flow_strength, runtime_seconds=perf_counter() - start,
                        n_jobs=args.jobs)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
