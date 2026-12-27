---
description:
  Take the mass density of a Milky Way potential and evaluate it near the Sun.
---

# The density of a Milky Way model

In this tutorial we will take a Milky Way potential, turn it into a density, and
evaluate that density at the Sun and at heights above the Galactic disk. At the
end we will do the same for a spherical model, using only a radius.

We start with the imports:

```pycon
>>> import coordinax as cx
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
```

## Build the potential

First, build the `MilkyWayPotential2022` model with its default parameters:

```pycon
>>> mw = gp.MilkyWayPotential2022()
>>> mw
MilkyWayPotential2022(
  disk=MN3Sech2Potential(...),
  halo=NFWPotential(...),
  bulge=HernquistPotential(...),
  nucleus=HernquistPotential(...),
  units=...,
  constants=...
)
```

## Turn it into a density

Now wrap the potential in `DensityOf`. This direction always works, since
Poisson's equation, $\nabla^2 \Phi = 4 \pi G \rho$, gives the density from
derivatives of the potential. Going back from a density to a potential needs a
force law and a solver. [`gp.solve`](../reference/api/potential/solvers.md) does
this for a stretched spherical density, though not yet for a Milky Way model
like this one.

```pycon
>>> rho = gp.DensityOf(mw)
>>> rho.units
unitsystem(['kpc', 'Myr', 'solMass', 'rad', 'K'])
```

Notice that the density has the same unit system as the potential. It also has
the potential's symmetry, which says the model is unchanged by a rotation about
the $z$ axis and by a reflection $z \to -z$:

```pycon
>>> rho.spatial_symmetry
<SpatialSymmetry.ZROTATION_ZREFLECTION: 'zrotation_zreflection'>
```

## Evaluate it at the Sun

Put the Sun 8 kpc from the Galactic center, in the disk plane, and evaluate the
density there at time zero:

```pycon
>>> sun = u.Q([8.0, 0.0, 0.0], "kpc")
>>> t = u.Q(0.0, "Gyr")
>>> rho.density(sun, t)
Q(1.36588298e+08, 'solMass / kpc3')
```

The answer comes in the unit system of the model, solar masses per cubic
kiloparsec. In solar masses per cubic parsec it reads:

```pycon
>>> rho.density(sun, t).uconvert("Msun / pc3")
Q(0.1365883, 'solMass / pc3')
```

## Move above the disk

Next, evaluate the density at four heights above the Sun's position at once, by
giving an array of positions:

```pycon
>>> above = u.Q([[8.0, 0.0, 0.0], [8.0, 0.0, 0.5], [8.0, 0.0, 1.0], [8.0, 0.0, 2.0]], "kpc")
>>> rho.density(above, t).uconvert("Msun / pc3")
Q([0.1365883 , 0.01712278, 0.01098207, 0.009669  ], 'solMass / pc3')
```

Notice how fast the density falls: half a kiloparsec above the plane it is about
an eighth of its value in the plane. In the plane most of the density comes from
the disk, which thins out quickly with height.

These are the same numbers that the potential's own `density` method gives:

```pycon
>>> bool(jnp.all(rho.density(above, t) == mw.density(above, t)))
True
```

## Use a radius for a spherical model

A spherical model needs only a radius. Build a Hernquist potential and its
density:

```pycon
>>> hern = gp.HernquistPotential(
...     m_tot=u.Q(1e10, "Msun"), r_s=u.Q(1.0, "kpc"), units="galactic"
... )
>>> rho_hern = gp.DensityOf(hern)
>>> rho_hern.spatial_symmetry
<SpatialSymmetry.SPHERICAL: 'spherical'>
```

Give it a radius of 2 kpc as a `RadialPos`:

```pycon
>>> rho_hern.density(cx.vecs.RadialPos(r=u.Q(2.0, "kpc")), t)
Q(29473137.60961025, 'solMass / kpc3')
```

This is the density at any point 2 kpc from the center, for example on the $y$
axis:

```pycon
>>> rho_hern.density(u.Q([0.0, 2.0, 0.0], "kpc"), t)
Q(29473137.60961025, 'solMass / kpc3')
```

The Milky Way model is not spherical, so a radius alone does not fix a point in
it, and it refuses one:

```pycon
>>> rho.density(cx.vecs.RadialPos(r=u.Q(8.0, "kpc")), t)
Traceback (most recent call last):
...
TypeError: DensityOf declares symmetry 'zrotation_zreflection'; a RadialPos
needs 'spherical'. Pass a 3D position instead, e.g. coordinax.vecs.SphericalPos.
```

We have built a Milky Way potential, taken its density, and evaluated it in the
disk, above the disk, and for a spherical model from a radius alone.

## Next steps

- [How to define your own density](../how-to/define-a-density.md) shows how to
  write a density of your own and check it against a potential.
- The [mass models reference](../reference/api/potential/mass-models.md)
  describes `DensityOf`, `AbstractDensity` and `SpatialSymmetry`.
