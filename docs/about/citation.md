# Citation and attribution

## Citing `galax`

WIP

## Agama

The spline-interpolated multipole machinery
(`galax.potential.MultipoleProfilePotential` and the `galax.potential.harmonic`
support it is built on) follows
[Agama](https://github.com/GalacticDynamics-Oxford/Agama) closely. In places it
is a direct port of Agama's algorithms from C++. If you use these potentials,
please cite Agama alongside `galax`:

> Vasiliev, E. 2019, _AGAMA: action-based galaxy modelling architecture_, MNRAS,
> 482, 1525. [arXiv:1802.08239](https://arxiv.org/abs/1802.08239)

What derives from Agama:

| `galax`                                                                                                                                                                                                            | Agama                                                                                |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ |
| `galax.potential.harmonic` asymptotic continuation — the $W x^v + U x^s + Q x^2$ form, the inward and outward exponents, the convergence guards and fallback slopes, and the four-parameter inner-monopole bracket | `PowerLawMultipole` and `computeExtrapolationCoefs` in `src/potential_multipole.cpp` |
| `galax.potential.Symmetry` — the symmetry vocabulary                                                                                                                                                               | `SymmetryType` in `src/coord.h`                                                      |
| the real spherical-harmonic basis convention                                                                                                                                                                       | Agama's convention, shared with [`scipy`][scipy]                                     |
| `galax.dynamics` Milky-Way/LMC interaction example                                                                                                                                                                 | `py/example_lmc_mw_interaction.py`                                                   |
| `galax.potential.papers.doi_10_1093_mnrasl_slac046` — the parameter values of the Sormani et al. (2022) bar, at full precision (they round to the paper's Table 1)                                                 | `makeBarDensity` in `py/example_mw_bar_potential.py`                                 |

Agama was also the numerical reference while this machinery was developed: it is
what established that the boundary tail was the dominant error source, and that
an earlier interior quadrature was only second order. Agama is **not** a
dependency of `galax`. The tests that compare against it are skipped unless
`--run-agama` is passed; see
[Running the tests](https://github.com/GalacticDynamics/galax/blob/main/.github/CONTRIBUTING.md#running-the-tests).

### Where `galax` differs

The port is not bit-compatible with Agama, by design:

- The radial Poisson solve is the textbook Green's-function solution rather than
  a port, and uses a Hermite-corrected quadrature that is fourth order in
  $\ln r$ where Agama's is second.
- The radial grid is padded beyond the requested bracket before the solve, so
  the asymptotic fit is read off an interior region rather than the boundary.
- The inner and outer continuations are merged into the same evaluation path.

### License

Agama's `LICENSE` states that the library as distributed is GPL _because it
links GSL_, but that

> the original source code of Agama itself is not subject to GPL and is provided
> under the less restrictive BSD or MIT licenses

and grants permission "to anyone to use this software for any purpose, and to
alter it and redistribute it freely", asking that acknowledgement of the
original author be given. `galax` ports algorithm source and does not link GSL,
which is compatible with `galax`'s MIT license. The full text is reproduced in
`licences/Agama.txt`.

GitHub's license auto-detection reports `NOASSERTION` for the Agama repository,
so this is recorded here rather than left to be re-derived.
