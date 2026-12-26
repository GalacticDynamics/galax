---
description:
  Write your own density class in galax and check it against a potential.
---

# How to define your own density

This guide shows how to write a density class of your own by subclassing
`AbstractDensity`, and how to check it against the density of a potential. The
example is the Hernquist profile,

$$
\rho(r) = \frac{M a}{2 \pi r (r + a)^3},
$$

from
[Hernquist (1990, ApJ, 356, 359)](https://ui.adsabs.harvard.edu/abs/1990ApJ...356..359H).

```pycon
>>> import equinox as eqx
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
```

## Write the class

Subclass [`gp.AbstractDensity`][galax.potential.AbstractDensity]. Give it a
`units` field, the parameters of the profile, and a `_density` method:

```pycon
>>> class MyHernquistDensity(gp.AbstractDensity):
...     m: float
...     a: float
...     units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
...     spatial_symmetry = gp.SpatialSymmetry.SPHERICAL
...     time_symmetry = gp.TimeSymmetry.STATIC
...     def _density(self, xyz, t, /):
...         r = jnp.linalg.norm(xyz, axis=-1)
...         return self.m * self.a / (2 * jnp.pi * r * (r + self.a) ** 3)
...
```

`_density` receives bare arrays in the unit system of the density: `xyz` of
shape `(..., 3)` and `t` of shape `(...)`. It returns bare numbers in the same
system. Here the parameters are plain numbers too, so give them in that system:
with `units="galactic"`, masses are in solar masses and lengths in kiloparsecs.

If the profile has a symmetry, declare it as a class attribute with a member of
[`gp.SpatialSymmetry`][galax.potential.SpatialSymmetry]. The equivalent string,
such as `"spherical"`, also works, but the enum lets your editor and type
checker catch a misspelling. Declare `SpatialSymmetry.SPHERICAL` only for a
profile that depends on $r$ alone. Leave `spatial_symmetry` out if the profile
has none; it then defaults to `SpatialSymmetry.NONE`.

If the profile doesn't depend on time, declare
`time_symmetry = gp.TimeSymmetry.STATIC` too. A static density may be called
without a time, which is then 0. Leave it out and every call needs a time.

## Evaluate it

Build the density and evaluate it with Quantities. The result comes back in the
unit system of the density:

```pycon
>>> rho = MyHernquistDensity(m=1e10, a=1.0, units="galactic")
>>> rho(u.Q([2.0, 0.0, 0.0], "kpc"), u.Q(0.0, "Gyr"))
Q(29473137.60961025, 'solMass / kpc3')
```

`rho.density(...)` takes the same inputs as a potential's `density` method,
including bare arrays, coordinax vectors and phase-space coordinates. A
`coordinax.vecs.RadialPos` works only if the density declares
`spatial_symmetry = gp.SpatialSymmetry.SPHERICAL`, and leaving out the time only
if it declares `time_symmetry = gp.TimeSymmetry.STATIC`.

## Check it against a potential

If a potential in `galax` has the same profile, wrap it in
[`gp.DensityOf`][galax.potential.DensityOf] and compare the two at a set of
points, in the same units:

```pycon
>>> pot = gp.HernquistPotential(
...     m_tot=u.Q(1e10, "Msun"), r_s=u.Q(1.0, "kpc"), units="galactic"
... )
>>> xyz = u.Q([[0.1, 0.0, 0.0], [1.0, 2.0, 3.0], [-4.0, 5.0, 0.5]], "kpc")
>>> t = u.Q(0.0, "Gyr")
>>> got = rho(xyz, t).ustrip("Msun / kpc3")
>>> want = gp.DensityOf(pot)(xyz, t).ustrip("Msun / kpc3")
>>> bool(jnp.allclose(got, want, rtol=1e-12, atol=0))
True
```

Compare at several radii, and in several directions if the profile is not
spherical; if your formula differs from the potential's, loosen `rtol`.

## See also

- [The density of a Milky Way model](../tutorials/density-of-a-potential.md), a
  tutorial on `DensityOf`.
- The [mass models reference](../reference/api/potential/mass-models.md) for
  `AbstractDensity`, `DensityOf` and `SpatialSymmetry`.
