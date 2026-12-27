---
description:
  Turn a bar tabulated with CylindricalBasisPotential through time-dependent
  coefficients, at a constant or a changing pattern speed, or with a rotation
  operator, and let the bar grow as it turns.
---

# How to rotate a tabulated bar

A [`CylindricalBasisPotential`][galax.potential.CylindricalBasisPotential] holds
its tables fixed and multiplies them by the coefficients $S_{nm}$ and $T_{nm}$.
Turning the potential about the $z$ axis by an angle $\alpha$ only mixes the two
sets:

$$
S'_{nm} = S_{nm} \cos m\alpha - T_{nm} \sin m\alpha, \qquad
T'_{nm} = S_{nm} \sin m\alpha + T_{nm} \cos m\alpha .
$$

So a bar turns when its coefficients follow the bar angle $\alpha(t)$, and the
tables are never fitted again. The rotation is exact: it adds only round-off to
the error of the tables.

For these examples:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import coordinax as cx
>>> import dataclassish
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import galax.coordinates as gc
>>> import galax.potential as gp
```

## Tabulate the bar at rest

This is the barred disk of the tutorial
[A potential from tables on an (R, z) grid](../tutorials/tabulate-a-potential.md),
on a coarser grid. Its long axis lies along the $x$ axis:

```pycon
>>> mn = gp.MiyamotoNagaiPotential(
...     m_tot=u.Q(1e11, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
... )
>>> R = z = jnp.concat([jnp.zeros(1), jnp.geomspace(0.01, 100.0, 40)])
>>> RR, zz = jnp.meshgrid(R, z, indexing="ij")
>>> disk = mn.potential(jnp.stack([RR, 0 * RR, zz], axis=-1), 0.0)
>>> bar = 0.3 * disk * (RR / 3.0) ** 2 * jnp.exp(-RR / 3.0)
>>> cos_tables = jnp.stack([disk, 0 * disk, bar], axis=-1)  # m = 0, 1, 2
>>> barred = gp.CylindricalBasisPotential.from_grid(
...     u.Q(R, "kpc"),
...     u.Q(z, "kpc"),
...     jnp.stack([cos_tables, 0 * cos_tables], axis=2),  # n = cos, sin
...     R_scale=u.Q(1.0, "kpc"),
...     z_scale=u.Q(0.3, "kpc"),
...     units="galactic",
... )
```

## Turn the coefficients

Write the two rules as functions of time. They take the bar angle and the
coefficients at rest, which are all parameters, and call each at `t`:

```pycon
>>> def turned_S(t, angle, S, T):
...     m_angle = jnp.arange(S(t).shape[-1]) * angle(t)
...     return S(t) * jnp.cos(m_angle) - T(t) * jnp.sin(m_angle)
...
>>> def turned_T(t, angle, S, T):
...     m_angle = jnp.arange(S(t).shape[-1]) * angle(t)
...     return S(t) * jnp.sin(m_angle) + T(t) * jnp.cos(m_angle)
...
```

[`Custom`][galax.potential.params.Custom] makes a parameter of each, and
`dataclassish.replace` puts them in the potential:

```pycon
>>> def rotate(pot, angle):
...     args = (angle, pot.Snm, pot.Tnm)
...     return dataclassish.replace(
...         pot,
...         Snm=gp.params.Custom(turned_S, args=args),
...         Tnm=gp.params.Custom(turned_T, args=args),
...     )
...
```

These functions work for any tables and coefficients, with cos and sin terms,
for every $m$. A positive angle turns the bar counterclockwise, from $x$ towards
$y$.

## A constant pattern speed

The angle of a bar with a constant pattern speed is a straight line in time,
`galax.potential.params.Linear`. Pattern speeds are usually given in km/s/kpc,
which is a frequency, so write the slope as an angle per time:

```pycon
>>> Omega = u.Q(30.0, "km/(s kpc)").ustrip("1/Myr")
>>> angle = gp.params.Linear(slope=u.Q(Omega, "rad/Myr"), point_value=u.Q(25.0, "deg"))
>>> rotating = rotate(barred, angle)
```

The bar is at 25° at $t = 0$. At a later time, the potential at a point that
turns with the bar is the potential of the bar at rest:

=== "Arrays"

    ```pycon
    >>> t = 100.0
    >>> alpha = angle(u.Q(t, "Myr")).ustrip("rad")
    >>> x = 4.0 * jnp.array([jnp.cos(alpha), jnp.sin(alpha), 0.0])
    >>> at_rest = barred.potential(jnp.array([4.0, 0.0, 0.0]), 0.0)
    >>> bool(abs(rotating.potential(x, t) / at_rest - 1) < 1e-12)
    True
    ```

=== "Quantities"

    ```pycon
    >>> t = u.Q(100.0, "Myr")
    >>> alpha = angle(t)
    >>> x = u.Q(4.0, "kpc") * jnp.stack([jnp.cos(alpha), jnp.sin(alpha), u.Q(0.0, "")])
    >>> at_rest = barred.potential(u.Q([4.0, 0.0, 0.0], "kpc"), t)
    >>> bool(abs(rotating.potential(x, t) / at_rest - 1) < 1e-12)
    True
    ```

=== "Coordinates"

    ```pycon
    >>> t = u.Q(100.0, "Myr")
    >>> x = cx.vecs.CylindricalPos(
    ...     rho=u.Q(4.0, "kpc"), phi=angle(t), z=u.Q(0.0, "kpc")
    ... ).vconvert(cx.CartesianPos3D)
    >>> at_rest = barred.potential(cx.CartesianPos3D.from_([4.0, 0.0, 0.0], "kpc"), t)
    >>> bool(abs(rotating.potential(x, t) / at_rest - 1) < 1e-12)
    True
    ```

The potential takes the place of any other in an orbit integration.
[An orbit in a rotating bar](../tutorials/an-orbit-in-a-rotating-bar.md) shows
one, with the Jacobi integral as a check.

## The same rotation with a transform

At a constant pattern speed, a rotation operator gives the same potential.
`galax.potential.TransformedPotential` applies an operator to any potential,
tabulated or not. Here the first operator sets the angle at $t = 0$ and the
second one turns the bar:

```pycon
>>> turn = cx.ops.GalileanRotation.from_euler(
...     "z", u.Q(25.0, "deg")
... ) | gc.ops.ConstantRotationZOperator(Omega_z=u.Q(Omega, "rad/Myr"))
>>> transformed = gp.TransformedPotential(barred, turn)
>>> x, t = u.Q([4.0, 1.0, 0.2], "kpc"), u.Q(100.0, "Myr")
>>> bool(abs(transformed.potential(x, t) / rotating.potential(x, t) - 1) < 1e-12)
True
```

This is the shorter way when a constant pattern speed is all you need. The
operator has one fixed rate, and it takes a single time per call, so evaluate it
under `jax.vmap` when every position has its own time.

A rotation turns the potential as a whole and can't change the bar itself. For a
bar whose size changes with time, use the coefficients, as
[below](#a-bar-that-grows-as-it-turns).

## A pattern speed that changes

When the pattern speed changes, the bar angle is its integral,
$\alpha(t) = \alpha_0 + \int \Omega_b\, dt$, and not $\Omega_b(t)\, t$.
`galax.potential.params.Integrated` does the integral for a rate that is
constant or linear in time. This bar starts at the pattern speed above and slows
down at a steady rate, to half of it after 2 Gyr. It would stop at 4 Gyr and
then turn backwards, so use it only before that:

```pycon
>>> rate = gp.params.Linear(
...     slope=u.Q(-0.5 * Omega / 2000.0, "rad/Myr2"), point_value=u.Q(Omega, "rad/Myr")
... )
>>> round(float(rate(u.Q(2.0, "Gyr")).ustrip("rad/Myr") / Omega), 6)
0.5
>>> slowing = rotate(barred, gp.params.Integrated(rate=rate, value=u.Q(25.0, "deg")))
```

For any other $\Omega_b(t)$, integrate it yourself and give the angle as a
`Custom` parameter, in closed form or
[from a table](time-dependent-parameters.md#tabulated-values). The table must
cover the whole integration, and its angles must be continuous, without a wrap
at 360°.

## A bar that grows as it turns

The coefficients can also blend several sets of tables, one per $n$. This bar
starts with the scale length of 3 kpc used above and ends with one of 5 kpc. The
second set of tables holds the long bar, and the coefficients move the weight
from the first set to the second over 2 Gyr:

```pycon
>>> long_bar = 0.3 * disk * (RR / 5.0) ** 2 * jnp.exp(-RR / 5.0)
>>> long_tables = jnp.stack([disk, 0 * disk, long_bar], axis=-1)
>>> def growing_S(t):
...     w = jnp.clip(u.ustrip("Gyr", t) / 2.0, 0.0, 1.0)
...     return u.Q(jnp.stack([1 - w, w])[:, None] * jnp.ones(3), "")
...
>>> growing = gp.CylindricalBasisPotential.from_grid(
...     u.Q(R, "kpc"),
...     u.Q(z, "kpc"),
...     jnp.stack([cos_tables, long_tables], axis=2),  # n = short, long
...     gp.params.Custom(growing_S),
...     jnp.zeros((2, 3)),
...     R_scale=u.Q(1.0, "kpc"),
...     z_scale=u.Q(0.3, "kpc"),
...     units="galactic",
... )
```

As the bar grows, its part of the potential moves outwards. It gets weaker near
the centre and stronger 10 kpc from it:

```pycon
>>> def bar_strength(t):
...     along, across = u.Q([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], "kpc")
...     return growing.potential(across, t) - growing.potential(along, t)
...
>>> bool(bar_strength(u.Q(2.0, "Gyr")) > bar_strength(u.Q(0.0, "Gyr")))
True
```

`rotate` turns it like any other:

```pycon
>>> growing_and_turning = rotate(growing, angle)
```

Between the two ends the potential is a weighted mean of the short and the long
bar. To follow a growing bar more closely, add tables at more lengths and, at
each time, blend the one before with the one after. This bar has only cos terms.
A bar with sin terms needs one more $n$ per length for the sin tables, weighted
the same way through `Tnm`.

## Gradients with respect to the pattern speed

To differentiate with respect to the pattern speed or the starting angle, build
the potential inside the function. `Snm` and `Tnm` each hold a copy of the
angle, so a gradient with respect to the potential itself would be split between
the two copies:

```pycon
>>> def phi_at_star(Omega):
...     angle = gp.params.Linear(slope=u.Q(Omega, "rad/Myr"), point_value=u.Q(25.0, "deg"))
...     return rotate(barred, angle).potential(jnp.array([4.0, 1.0, 0.2]), 100.0)
...
>>> bool(jnp.isfinite(jax.grad(phi_at_star)(Omega)))
True
```
