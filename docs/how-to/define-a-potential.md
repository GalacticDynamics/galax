---
description:
  Write your own potential class in galax, evaluate it, and check it against a
  closed form and a built-in potential.
---

# How to define your own potential

This guide shows how to write a potential class of your own by subclassing
[`AbstractSinglePotential`][galax.potential.AbstractSinglePotential]. You write
the potential, and `galax` gets the gradient, the Hessian and the density from
it by autodiff. The example is the Hernquist profile,

$$
\Phi(r) = -\frac{G M}{r + a},
\qquad
\rho(r) = \frac{M a}{2 \pi r (r + a)^3},
$$

from
[Hernquist (1990, ApJ, 356, 359)](https://ui.adsabs.harvard.edu/abs/1990ApJ...356..359H).
The examples switch on 64-bit floats, which
[Precision](../explanation/precision.md) explains.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import coordinax as cx
>>> import galax.potential as gp
>>> from galax.potential.utils import safe_vector_norm
```

## Write the class

Subclass `gp.AbstractSinglePotential`. Declare each parameter as a
[`ParameterField`][galax.potential.params.ParameterField] with its dimensions,
and write a `_potential` method:

```pycon
>>> class MyHernquistPotential(gp.AbstractSinglePotential):
...     m_tot: gp.params.AbstractParameter = gp.params.ParameterField(dimensions="mass")
...     r_s: gp.params.AbstractParameter = gp.params.ParameterField(dimensions="length")
...     spatial_symmetry = gp.SpatialSymmetry.SPHERICAL
...     def _potential(self, xyz, t, /):
...         p = self.params(t)
...         r = safe_vector_norm(xyz)
...         return -p["G"] * p["m_tot"] / (r + p["r_s"])
...
```

`_potential` receives bare arrays in the unit system of the potential: the
positions `xyz`, of shape `(..., 3)`, and the time `t`. It returns the potential
as bare numbers in the same system. `self.params(t)` evaluates every parameter
at `t` and returns a dictionary of bare arrays in that system, with the
gravitational constant under `"G"`.

The base class supplies the `units` and `constants` fields, so the class needs
nothing else. If the profile has a symmetry, declare it with a member of
[`gp.SpatialSymmetry`][galax.potential.SpatialSymmetry]. Without one, the
symmetry is `SpatialSymmetry.NONE`. Declare `SpatialSymmetry.SPHERICAL` only for
a profile that depends on $r$ alone. The time symmetry follows from the
parameters: the potential is static when every parameter is a constant. If
`_potential` uses `t` directly, and not only through `self.params(t)`, declare
`time_symmetry = gp.TimeSymmetry.NONE`.

## Evaluate it

Build the potential with quantities for its parameters and a unit system. Each
parameter is converted to that system and becomes a
`galax.potential.params.Constant`:

```pycon
>>> pot = MyHernquistPotential(
...     m_tot=u.Q(1e10, "Msun"), r_s=u.Q(1.0, "kpc"), units="galactic"
... )
```

It takes the same inputs as a built-in potential:

=== "Arrays"

    ```pycon
    >>> x = jnp.array([2.0, 0, 0])
    >>> pot.potential(x, 0.0).round(6)
    Array(-0.014995, dtype=float64)
    ```

    An array is read in the potential's unit system, so this is in kpc²/Myr².

=== "Quantities"

    ```pycon
    >>> x = u.Q([2.0, 0, 0], "kpc")
    >>> pot.potential(x, u.Q(0.0, "Myr")).round(6)
    Q(-0.014995, 'kpc2 / Myr2')
    ```

=== "Coordinates"

    ```pycon
    >>> x = cx.CartesianPos3D.from_([2.0, 0, 0], "kpc")
    >>> pot.potential(x, u.Q(0.0, "Myr")).round(6)
    Q(-0.014995, 'kpc2 / Myr2')
    ```

The gradient, the acceleration, the Hessian, the Laplacian and the density come
from `_potential` by autodiff, so they work without more code:

```pycon
>>> x = u.Q([2.0, 0, 0], "kpc")
>>> t = u.Q(0.0, "Myr")
>>> pot.gradient(x, t).round(6)
Q([0.004998, 0.      , 0.      ], 'kpc / Myr2')
```

The radius comes from `safe_vector_norm`, the norm over the last axis with a
finite derivative at the origin. With `jnp.linalg.norm` the gradient at the
origin would be NaN. If you know the density in closed form, override
`_density(self, xyz, t, /)` too, as `HernquistPotential` does. It takes and
returns bare arrays like `_potential`.

## Check it against a closed form

The density comes from the Laplacian of `_potential` through Poisson's equation.
Compare it with the closed form at a few points:

```pycon
>>> xyz = u.Q([[0.1, 0.0, 0.0], [1.0, 2.0, 3.0], [-4.0, 5.0, 0.5]], "kpc")
>>> r = jnp.linalg.norm(xyz.ustrip("kpc"), axis=-1)
>>> want = 1e10 * 1.0 / (2 * jnp.pi * r * (r + 1.0) ** 3)
>>> got = pot.density(xyz, t).ustrip("Msun / kpc3")
>>> bool(jnp.allclose(got, want, rtol=1e-10, atol=0))
True
```

If a potential in `galax` has the same profile, compare against it too, here the
gradient:

```pycon
>>> ref = gp.HernquistPotential(
...     m_tot=u.Q(1e10, "Msun"), r_s=u.Q(1.0, "kpc"), units="galactic"
... )
>>> got = pot.gradient(xyz, t).ustrip("kpc / Myr2")
>>> want = ref.gradient(xyz, t).ustrip("kpc / Myr2")
>>> bool(jnp.allclose(got, want, rtol=1e-12, atol=0))
True
```

## Use it like a built-in

Add your class to other potentials, and the sum is a
[`CompositePotential`][galax.potential.CompositePotential]:

```pycon
>>> halo = gp.NFWPotential(m=u.Q(6e11, "Msun"), r_s=u.Q(16.0, "kpc"), units="galactic")
>>> model = pot + halo
>>> type(model).__name__
'CompositePotential'
```

Its parameters can depend on time, as for a built-in. Pass a time-dependent
parameter instead of a quantity, and the potential is no longer static:

```pycon
>>> losing = MyHernquistPotential(
...     m_tot=gp.params.Linear(slope=u.Q(-1e9, "Msun/Gyr"), point_value=u.Q(1e10, "Msun")),
...     r_s=u.Q(1.0, "kpc"),
...     units="galactic",
... )
>>> losing.time_symmetry
<TimeSymmetry.NONE: 'none'>
>>> losing.potential(x, u.Q([0.0, 5.0], "Gyr")).round(6)
Q([-0.014995, -0.007498], 'kpc2 / Myr2')
```

## Keep the formula in a function

Many built-in potentials keep each formula in a module-level function of the
parameters `p` and the radius or position, and the class method calls it (see
the [kernel module contract](../reference/potential/kernel-contract.md)). Your
class can do the same:

```pycon
>>> def my_hernquist_potential(p, r, /):
...     return -p["G"] * p["m_tot"] / (r + p["r_s"])
...
>>> class MyHernquistPotential2(MyHernquistPotential):
...     def _potential(self, xyz, t, /):
...         r = safe_vector_norm(xyz)
...         return my_hernquist_potential(self.params(t), r)
...
>>> pot2 = MyHernquistPotential2(
...     m_tot=u.Q(1e10, "Msun"), r_s=u.Q(1.0, "kpc"), units="galactic"
... )
>>> bool(pot2.potential(x, t) == pot.potential(x, t))
True
```

[How to call a potential's functions in `jax.jit` and `jax.vmap`](call-potential-functions.md)
shows how to call such a function on bare arrays.

## See also

- [How to define your own density](define-a-density.md), the same task for a
  density.
- [How to combine potentials](combine-potentials.md) and
  [How to give a potential time-dependent parameters](time-dependent-parameters.md).
- The [mass models reference](../reference/api/potential/mass-models.md) for
  `AbstractSinglePotential` and `SpatialSymmetry`.
