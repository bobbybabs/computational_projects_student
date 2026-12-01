# Computational condensed-matter projects (EPFL)

[![tests](https://github.com/bobbybabs/computational_projects_student/actions/workflows/tests.yml/badge.svg)](https://github.com/bobbybabs/computational_projects_student/actions/workflows/tests.yml)

Code and reports from three student projects at the Chair of Computational Condensed Matter Physics (C3MP), EPFL, under Prof. Oleg Yazyev. Each project has a cleaned-up Python package with tests and notebooks, next to the original reports and research code.

| Project | Package | Reports |
|---|---|---|
| **Flat Chern bands and fractional Chern insulators.** How flat the Haldane and chiral-π bands can be made, their quantum geometry, and exact diagonalisation of interacting electrons at filling 1/3. | [`flatband-fci`](exact_diag_hubbard/flatband-fci) | [TPIVa](exact_diag_hubbard/TPIVa_report_Corto_Aubry.pdf) (January 2024), [TPIVb](exact_diag_hubbard/TPIVb_Spring_CortoAubry.pdf) (August 2024) |
| **Multilayer twisted graphite.** Band structures of chiral twisted graphite with and without a magnetic field: plane waves, Landau levels, Hofstadter butterflies, Zak phases. | [`twisted-graphite`](multilayer_twisted_graphite/twisted-graphite) | [Master's specialisation project](multilayer_twisted_graphite/TwistedGraphiteProject2.pdf) |

The notebooks are stored with their outputs, so the results can be read on GitHub without running anything. Start with each package's README.

## Layout

```
exact_diag_hubbard/
├── flatband-fci/            Python package: models, quantum geometry, exact diagonalisation
├── TPIVa_report_*.pdf       report: topological bands with controllable flatness
├── TPIVb_*.pdf              report: geometry of flat bands, Hubbard model with interactions
└── old source hubbard/      original MATLAB code, replaced by flatband-fci
multilayer_twisted_graphite/
├── twisted-graphite/        Python package: plane-wave and Landau-level models
├── TwistedGraphiteProject2.pdf
└── old code/                original Python code, including the tetrahedron Brillouin-zone
                             integration (recursive_tetra_V1) not yet ported to the package
```

Some numbers in the reports were corrected when the code was cleaned up. The corrections are listed in [What changed with respect to the reports](exact_diag_hubbard/flatband-fci/README.md#what-changed-with-respect-to-the-reports) for flatband-fci and in the [CHANGELOG](multilayer_twisted_graphite/twisted-graphite/CHANGELOG.md) for twisted-graphite. The old code is kept for reference and is not maintained.

## Installation

Each package installs on its own (Python ≥ 3.10):

```bash
git clone https://github.com/bobbybabs/computational_projects_student.git
cd computational_projects_student/exact_diag_hubbard/flatband-fci     # or multilayer_twisted_graphite/twisted-graphite
pip install -e ".[dev]"
pytest
```

## License

The two packages are under the MIT license, see the `LICENSE` file in each.
