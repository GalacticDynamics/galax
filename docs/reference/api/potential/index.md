---
description:
  The reference for galax.potential, with links to every page about potentials.
---

# galax.potential

`galax.potential` holds the gravitational potentials and mass densities of
`galax`, the functions that evaluate them, and the parameters, operators and
transforms they are built from. This page links every page of the docs that is
about potentials.

## Reference

- [Mass models and densities](mass-models.md): the base classes and symmetry.
- [Functions of a potential](functions.md): `potential`, `gradient`, `density`,
  `hessian` and the rest.
- [Spherical potentials](spherical.md), [disk potentials](disks.md),
  [bar potentials](bars.md),
  [flattened and triaxial potentials](flattened-and-triaxial.md) and
  [potentials for tests and teaching](test-potentials.md).
- [Expansions](expansions.md): multipole, SCF, spherical basis and cylindrical
  basis expansions.
- [Densities](densities.md).
- [Milky Way models](milky-way-models.md).
- [Composites and transforms](composites-and-transforms.md).
- [Solvers](solvers.md): `solve`, which turns a density into a potential, and
  the numerical methods it uses.
- [Operators](ops.md), [parameters](params.md), [converting potentials](io.md),
  [plotting](plot.md), [spherical harmonics](harmonic.md) and
  [float range checks](precision.md).
- [Paper functions](papers.md), with the
  [table of papers](../../potential/papers.md).
- [Kernel module contract](../../potential/kernel-contract.md): the plain
  functions next to each potential class. The modules are listed at the end of
  this page.

## Tutorials

- [A Milky Way model from a disk, a bulge and a halo](../../../tutorials/a-first-potential.md)
- [The density of a Milky Way model](../../../tutorials/density-of-a-potential.md)
- [A star cluster in its host's tide](../../../tutorials/star-cluster-in-a-tide.md)
- [Build your own parameter](../../../tutorials/build-your-own-parameter.md)
- [An orbit in a rotating bar](../../../tutorials/an-orbit-in-a-rotating-bar.md)
- [Orbits around a flattened galaxy, with its far field](../../../tutorials/orbits-with-a-far-field.md)
- [A potential from tables on an (R, z) grid](../../../tutorials/tabulate-a-potential.md)

## How-to guides

- [How to combine potentials](../../../how-to/combine-potentials.md)
- [How to give a potential time-dependent parameters](../../../how-to/time-dependent-parameters.md)
- [How to call a potential's functions in `jax.jit` and `jax.vmap`](../../../how-to/call-potential-functions.md)
- [How to define your own density](../../../how-to/define-a-density.md)
- [How to define your own potential](../../../how-to/define-a-potential.md)
- [How to plot the contours of a potential](../../../how-to/plot-potential-contours.md)
- [How to convert potentials to and from gala and galpy](../../../how-to/convert-potentials.md)
- [How to add a tidal field](../../../how-to/add-a-tidal-field.md)
- [How to add a far field](../../../how-to/add-a-far-field.md)
- [How to expand a density in multipoles](../../../how-to/expand-a-density-in-multipoles.md)
- [How to rotate a tabulated bar](../../../how-to/rotate-a-tabulated-bar.md)
- [How to load an EXP expansion](../../../how-to/load-an-exp-expansion.md)
- [How to choose the quadrature order of a Gaussian potential](../../../how-to/choose-a-quadrature-order.md)

## Explanation

- [How a potential is built](../../../explanation/how-a-potential-is-built.md)
- [Parameters as callables of time](../../../explanation/parameters-as-callables.md)
- [Precision](../../../explanation/precision.md)
- [Tidal and far-field expansions](../../../explanation/tidal-and-far-field-expansions.md)
- [The multipole expansion](../../../explanation/multipole-expansion.md)
- [How the Milky Way models were fit](../../../explanation/how-the-milky-way-models-were-fit.md)
- [EXP expansions in galax](../../../explanation/exp-conventions.md)

## Not yet written

- A tutorial on a potential from a density.
- How to place and rotate a potential; how to solve a density for its potential;
  how to check that a model fits float32.
- Densities and solvers; transforms and symmetry.
- A comparison figure on each area page, which lands as each area moves to
  Markdown docstrings.

## Kernel modules

<!-- api-table:start -->
<!-- prettier-ignore-start -->
| Name | Summary |
| --- | --- |
| `galax.potential.axisymmetricgaussian` | |
| `galax.potential.burkert` | |
| `galax.potential.gaussian` | |
| `galax.potential.gnfw` | |
| `galax.potential.hardcutoffnfw` | |
| [`harmonicoscillator`][galax.potential.harmonicoscillator] | Harmonic oscillator potential. |
| [`henonheiles`][galax.potential.henonheiles] | Henon-Heiles potential. |
| `galax.potential.hernquist` | |
| `galax.potential.isochrone` | |
| `galax.potential.jaffe` | |
| `galax.potential.kepler` | |
| `galax.potential.kuzmin` | |
| `galax.potential.kuzminkutuzov` | |
| `galax.potential.leesutotriaxialnfw` | |
| [`lmj09logarithmic`][galax.potential.lmj09logarithmic] | Triaxial logarithmic potential of Law, Majewski & Johnston (2009). |
| [`logarithmic`][galax.potential.logarithmic] | Logarithmic potential. |
| `galax.potential.longmuralibar` | |
| `galax.potential.miyamotonagai` | |
| [`mn3exponential`][galax.potential.mn3exponential] | MN3 disk potential, an exponential vertical profile. |
| [`mn3sech2`][galax.potential.mn3sech2] | MN3 disk potential, a $\mathrm{sech}^2$ vertical profile. |
| `galax.potential.monarietal2016bar` | |
| `galax.potential.nfw` | |
| [`null`][galax.potential.null] | Null potential. |
| `galax.potential.plummer` | |
| `galax.potential.powerlawcutoff` | |
| `galax.potential.satoh` | |
| `galax.potential.stoneostriker15` | |
| `galax.potential.triaxialgaussian` | |
| [`triaxialhernquist`][galax.potential.triaxialhernquist] | Triaxial Hernquist potential. |
| `galax.potential.triaxialnfw` | |
| [`uniformacceleration`][galax.potential.uniformacceleration] | Uniform acceleration. |
| `galax.potential.zhao` | |
<!-- prettier-ignore-end -->
<!-- api-table:end -->
