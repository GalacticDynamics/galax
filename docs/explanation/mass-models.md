---
description:
  Why galax has densities as well as potentials, and why both share one base
  class.
---

# Densities and potentials

A distribution of mass can be described by its gravitational potential $\Phi$ or
by its mass density $\rho$. Most of the time we work with potentials, since
integrating an orbit only needs the force, $-\nabla \Phi$. But many models start
life as a density, like a halo profile fit to cosmological simulations or the
stellar density of a disk, and we often want to know the density of a potential
we already have. This page describes how `galax` handles the two and why they
are separate classes with a common parent.

## From a potential to a density, and back

For Newtonian gravity, the potential and the density are related through
Poisson's equation,

$$
\nabla^2 \Phi = 4 \pi G \rho .
$$

Going from a potential to its density only takes derivatives, so every potential
in `galax` has a `density` method. Most of the built-in potentials have a
closed-form density; for the rest, `galax` computes the Laplacian of the
potential with automatic differentiation and divides by $4 \pi G$.

Going the other way is harder. To get $\Phi$ from $\rho$ we have to integrate
over the whole mass distribution, and the result depends on the force law: the
same density gives a different potential under Newtonian gravity than under a
softened or a Yukawa force. A density on its own does not pick out a potential.

## Why a density is not a potential

Because of this asymmetry, `galax` keeps densities and potentials as sibling
classes, `AbstractDensity` and `AbstractPotential`, rather than making one a
subclass of the other. If every density were a potential, we could not write
down a density without also choosing a force law and solving for its potential.
If every potential were a density, the density it carried would quietly assume
Newtonian gravity.

`DensityOf` connects the two in the direction that always works. Wrap any
potential in it and you get that potential's density, with the same units and
the same symmetry. Going from a density to a potential needs a solver, which
`galax` does not have yet.

## What they share

Densities and potentials still behave alike in most ways. Both are functions of
position and time, both carry a unit system, and both accept the same kinds of
positions: Quantities, coordinax vectors, phase-space coordinates, or bare
arrays in their units. These shared pieces live on a common base class,
`AbstractMassModel`, so code that needs only them works with either kind of
model.

The base class also holds the model's symmetry. This matters for an input like
`coordinax.vecs.RadialPos`, which gives only a radius. A radius is enough to
locate a point in a spherical model but not in a flattened one, so `galax` only
accepts a `RadialPos` for a model that declares `Symmetry.SPHERICAL`. Since the
symmetry is on the shared base, a density is checked the same way as a
potential.

## Further reading

- [The density of a Milky Way model](../tutorials/density-of-a-potential.md), a
  tutorial on `DensityOf`.
- [How to define your own density](../how-to/define-a-density.md).
- The [mass models reference](../reference/api/potential/mass-models.md).
