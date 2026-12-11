---
description:
  Why galax has densities as well as potentials, and why both share one base
  class.
---

# About mass models: densities and potentials

`galax.potential` describes a distribution of mass in two ways: as a
gravitational potential $\Phi(\mathbf{x}, t)$ or as a mass density
$\rho(\mathbf{x}, t)$. This page is about why these are two separate kinds of
object, and why they still share a base class, `AbstractMassModel`.

## Two descriptions of the same mass

Under Newtonian gravity the two are tied together by Poisson's equation,

$$
\nabla^2 \Phi = 4 \pi G \rho .
$$

Going from a potential to its density needs only derivatives. Every potential in
`galax` has a `density` method: classes with a closed-form density use it, and
the rest return $\nabla^2 \Phi / (4 \pi G)$, the density that would produce the
potential under Newtonian gravity.

Going from a density to its potential is harder. It needs an integral over the
whole distribution, and the answer depends on the force law. The same density
gives a different potential under Newtonian gravity, under a softened force, or
under a Yukawa force. A density on its own therefore does not determine a
potential: it needs a force law and a method to solve for $\Phi$.

## Why neither is a subclass of the other

If a density were a kind of potential, every density would have to carry a
potential, and so a force law and a solver, before it could be used at all. A
profile that someone writes down as $\rho(r)$ would then not be a valid density
until it was solved.

If a potential were a kind of density, it would inherit a density whose meaning
depends on Newtonian gravity, the one assumption that a density alone avoids.

So `AbstractPotential` and `AbstractDensity` are siblings. `DensityOf` connects
them in the direction that always works: it takes any potential and gives its
density, with the potential's units and symmetry. The other direction waits for
solvers, which take a density and a force law and return a potential.

## Why they share a base

Even as separate kinds, a potential and a density have the same shape as
objects. Each is a function of position and time, each holds a unit system, and
each can assert a symmetry. They take the same position inputs, too: Quantities,
coordinax vectors, phase-space coordinates and bare arrays in the unit system.

`AbstractMassModel` holds exactly that shared part: evaluation, `units` and
`symmetry`. Code that needs only those, such as reading a position into
Cartesian coordinates, works on either kind of model without knowing which it
has.

The symmetry matters more than it might seem. A radius alone, given as a
`coordinax.vecs.RadialPos`, fixes a point only in a spherical model, so a
density and a potential accept one only if they declare `Symmetry.SPHERICAL`.
Putting `symmetry` on the base means a density gets the same check, and the same
conversion of a declared string to a `Symmetry`, as a potential.

The base lives in `galax.potential`, next to the potentials and densities that
use it. `galax.fields` also has fields, but those are the right-hand sides of
differential equations, $dy/dt = f(t, y)$, which is a different idea, so the two
are kept apart.

## Further reading

- [The density of a Milky Way model](../tutorials/density-of-a-potential.md), a
  tutorial on `DensityOf`.
- [How to define your own density](../how-to/define-a-density.md).
- The [mass models reference](../reference/api/potential/mass-models.md).
