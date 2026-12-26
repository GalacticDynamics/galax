# How to give a potential time-dependent parameters

Every parameter of a `galax` potential is a _callable of time_. A mass you pass
as a plain [`Quantity`][unxt.quantity.Quantity] is wrapped into one that ignores
its argument; anything that varies is the same thing with a different rule
inside. That one idea covers all the cases below, and it is why a potential
whose mass grows needs no special potential class.

`galax` has built-in parameters for a few common shapes. Anything else you write
yourself, either as a function passed to
[`galax.potential.params.Custom`][galax.potential.params.Custom] or as a class
of your own. The tutorial
[Build your own parameter](../tutorials/build-your-own-parameter.md) does both
for a growing halo and integrates an orbit in it.

For these examples:

```pycon
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
```

## A constant

The common case needs no ceremony: pass a [`Quantity`][unxt.quantity.Quantity]
and it becomes a `galax.potential.params.Constant`.

```pycon
>>> pot = gp.HernquistPotential(
...     m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5.0, "kpc"), units="galactic"
... )
>>> type(pot.m_tot).__name__
'Constant'
```

Being a callable of time is not a fiction even here -- it answers, and gives the
same answer at every time:

```pycon
>>> pot.m_tot(u.Q(0.0, "Gyr"))
Q(1.e+12, 'solMass')
```

```pycon
>>> pot.m_tot(u.Q(5.0, "Gyr"))
Q(1.e+12, 'solMass')
```

## A function of time

For a parameter you can write in closed form, use
`galax.potential.params.Custom`. The straight line used here is also built in,
as `galax.potential.params.Linear` (below); it serves as an example of a rule
you write yourself. The function takes the time first, and any data it needs
after that:

```pycon
>>> def growing(t, m0, rate):
...     return m0 + rate * t
...
```

```pycon
>>> m_of_t = gp.params.Custom(func=growing, args=(u.Q(1e12, "Msun"), u.Q(1e11, "Msun/Gyr")))
```

```pycon
>>> m_of_t(u.Q(2.0, "Gyr"))
Q(1.2e+12, 'solMass')
```

It drops into a potential like any other parameter, and the potential is now
time-dependent:

```pycon
>>> pot = gp.HernquistPotential(m_tot=m_of_t, r_s=u.Q(5.0, "kpc"), units="galactic")
>>> pot.m_tot(u.Q(2.0, "Gyr"))
Q(1.2e+12, 'solMass')
```

### Why the data goes in `args`

You could have closed over `m0` and `rate` instead:

```py
def growing(t):  # don't
    return u.Q(1e12, "Msun") + u.Q(1e11, "Msun/Gyr") * t
```

It gives the same numbers, and it is worse in two ways that do not announce
themselves. `Custom.func` is a _static_ field -- it is hashed, not traced -- so
arrays captured in a closure are invisible to JAX. They are not leaves of the
parameter's pytree.

That costs a recompile: a closure is hashed by identity, so rebuilding one over
the _same_ data is a fresh [`jax.jit`][jax.jit] cache entry. And it loses data:
[`equinox.tree_serialise_leaves`][equinox.tree_serialise_leaves] writes nothing
for a closed-over array, so saving a potential silently drops it. Put data in
`args` (positionally) or `kwargs` (by name) and both work, because both are
ordinary fields.

Keywords given at the call site override stored ones, so `kwargs` is a way to
supply defaults:

```pycon
>>> def ramp(t, *, m0, rate):
...     return m0 + rate * t
...
```

```pycon
>>> p = gp.params.Custom(
...     func=ramp, kwargs={"m0": u.Q(1e12, "Msun"), "rate": u.Q(1e11, "Msun/Gyr")}
... )
>>> p(u.Q(2.0, "Gyr"))
Q(1.2e+12, 'solMass')
```

```pycon
>>> p(u.Q(2.0, "Gyr"), rate=u.Q(0.0, "Msun/Gyr"))
Q(1.e+12, 'solMass')
```

Everything in `args` and `kwargs` passes through JAX, so it must be a JAX type:
arrays, [`Quantity`][unxt.quantity.Quantity], `None`, Python scalars, and nested
tuples or dicts of those. A string, a function, or a unit object belongs in a
closure over `func` instead -- which is what the static field is still for.

## Linear in time, integrated rates, and ramps

Five classes cover time dependence of a known shape.

`galax.potential.params.Linear` is a straight line in point-slope form. The
`point_time` defaults to 0:

```pycon
>>> m_of_t = gp.params.Linear(slope=u.Q(-1e10, "Msun/Gyr"), point_value=u.Q(1e12, "Msun"))
>>> m_of_t(u.Q(2.0, "Gyr")).uconvert("Msun")
Q(9.8e+11, 'solMass')
```

When the value is an angle, the slope is an angular rate with the angle's units
spelled out, so a bar angle that grows with a pattern speed is a `Linear`:

```pycon
>>> bar = gp.params.Linear(slope=u.Q(3.0, "deg/Myr"), point_value=u.Q(25.0, "deg"))
>>> bar(u.Q(100.0, "Myr")).uconvert("deg")
Q(325., 'deg')
```

A frequency such as `km/(s kpc)` is not an angular rate, so building the
parameter raises a `ValueError`; write the slope in `deg/Myr` or `rad/Myr`.

`galax.potential.params.Integrated` is a quantity defined by its rate. It
returns the starting value plus the integral of the rate, in closed form. Here a
bar angle comes from a pattern speed:

```pycon
>>> angle = gp.params.Integrated(rate=u.Q(10.0, "deg/Myr"), value=u.Q(5.0, "deg"))
>>> angle(u.Q(3.0, "Myr"))
Q(35., 'deg')
```

The rate can be a `Linear` as well, which is a bar slowing down at a steady
rate. Here the pattern speed is 10 deg/Myr at 1 Myr and falls by 2 deg/Myr each
Myr:

```pycon
>>> rate = gp.params.Linear(
...     slope=u.Q(-2.0, "deg/Myr2"),
...     point_time=u.Q(1.0, "Myr"),
...     point_value=u.Q(10.0, "deg/Myr"),
... )
>>> angle = gp.params.Integrated(rate=rate, value=u.Q(0.0, "deg"))
>>> angle(u.Q(3.0, "Myr"))
Q(27., 'deg')
```

Only `Constant` and `Linear` rates are accepted; for any other rate, write the
quantity itself as a `galax.potential.params.Custom`.

`galax.potential.params.QuinticRamp` is a dimensionless ramp from 0 to 1 between
two times, with a vanishing first and second derivative at both ends (Dehnen
2000). Multiplying a mass by it switches the mass on smoothly:

```pycon
>>> quintic = gp.params.QuinticRamp(t_start=u.Q(1.0, "Gyr"), t_end=u.Q(3.0, "Gyr"))
>>> m_of_t = gp.params.Custom(
...     func=lambda t, m, s: m * s(t), args=(u.Q(1e12, "Msun"), quintic)
... )
>>> [float(u.ustrip("Msun", m_of_t(u.Q(t, "Gyr")))) / 1e12 for t in (0.0, 2.0, 4.0)]
[0.0, 0.5, 1.0]
```

`galax.potential.params.LogisticRamp` is a dimensionless step from 0 to 1 that
is 0.5 at `t_mid` and goes from 0.12 to 0.88 over four widths. A negative width
gives a step from 1 to 0, which switches a parameter off:

```pycon
>>> off = gp.params.LogisticRamp(t_mid=u.Q(5.0, "Gyr"), width=u.Q(-0.1, "Gyr"))
>>> [round(float(u.ustrip("", off(u.Q(t, "Gyr")))), 3) for t in (0.0, 5.0, 10.0)]
[1.0, 0.5, 0.0]
```

`galax.potential.params.PiecewiseConstant` holds one value on each bin between a
set of edges. Before the first edge and after the last it keeps the first and
last values. A mass that changes in steps is one:

```pycon
>>> steps = gp.params.PiecewiseConstant(
...     edges=u.Q(jnp.asarray([0.0, 1.0, 3.0]), "Gyr"),
...     values=u.Q(jnp.asarray([1e11, 3e11]), "Msun"),
... )
>>> steps(u.Q(2.0, "Gyr"))
Q(3.e+11, 'solMass')
```

For a smooth curve through a table of values instead, see
[Tabulated values](#tabulated-values).

## Tabulated values

When the parameter is known at a set of times rather than in closed form --
measurements, or the output of another simulation -- interpolate between them.
The grid and the table are _data_, so they go in `args` exactly like anything
else; nothing about this case is special.

[`interpax`](https://interpax.readthedocs.io) provides the interpolators, and
which one you want is your choice rather than `galax`'s. A natural cubic spline
(`"cubic2"`) is the usual answer because it is $C^2$, so an integrator sees no
kink at a knot:

```pycon
>>> import interpax
```

```pycon
>>> def tabulated(t, ts, values):
...     tq = u.ustrip("Gyr", t)
...     grid, table = u.ustrip("Gyr", ts), u.ustrip("Msun", values)
...     return u.Q(
...         interpax.interp1d(
...             tq, grid, table, method="cubic2", extrap=(table[0], table[-1])
...         ),
...         "Msun",
...     )
...
```

```pycon
>>> ts = u.Q(jnp.asarray([0.0, 1.0, 2.0, 3.0]), "Gyr")
>>> ms = u.Q(jnp.asarray([1.0, 1.4, 1.9, 2.1]) * 1e12, "Msun")
>>> m_of_t = gp.params.Custom(func=tabulated, args=(ts, ms))
```

On a knot it returns that knot's value:

```pycon
>>> m_of_t(u.Q(1.0, "Gyr"))
Q(1.4e+12, 'solMass')
```

and between knots it interpolates:

```pycon
>>> m_of_t(u.Q(1.5, "Gyr"))
Q(1.6625e+12, 'solMass')
```

The `extrap` pair above _clamps_ to the end values rather than continuing the
edge cubic. That is a choice worth making deliberately: a table says nothing
about what happens beyond its last entry, and an extrapolated cubic will invent
something -- for a quantity feeding a potential, fast and silently.

```pycon
>>> m_of_t(u.Q(99.0, "Gyr"))
Q(2.1e+12, 'solMass')
```

Swap `method` for a different rule -- `"monotonic"` when the table should not
overshoot between knots, `"akima"` for fewer wiggles than a cubic, though it can
still overshoot near a peak, `"linear"` when a kink is acceptable -- or pass
`extrap=True` to extrapolate. Without `extrap`, times past the table give NaN.
Because the table travels in `args` it stays a pytree leaf throughout, so the
parameter still serialises, still avoids a recompile per rebuild, and is still
differentiable with respect to the tabulated values:

```pycon
>>> import jax
>>> g = jax.grad(
...     lambda v: u.ustrip(
...         "Msun", gp.params.Custom(func=tabulated, args=(ts, v))(u.Q(1.5, "Gyr"))
...     )
... )
>>> bool(jnp.any(jnp.abs(u.ustrip("Msun", g(ms))) > 0))
True
```

## Writing your own

`galax.potential.params.Custom` is the quick route. When a parameter has its own
named quantities, its own validation, or is something you will reuse, a small
class of your own is clearer -- and it is no harder, because a parameter is just
a callable of time with typed fields.

```pycon
>>> import functools as ft
>>> import equinox as eqx
>>> import jax
>>> from unxt.quantity import AllowValue
>>> from galax.potential.params import AbstractParameter
```

```pycon
>>> class ExponentialParameter(AbstractParameter):
...     """A quantity growing as exp(t / t_grow)."""
...     m0: u.AbstractQuantity = eqx.field(converter=u.Q.from_)
...     t_grow: u.AbstractQuantity = eqx.field(converter=u.Q.from_)
...     @ft.partial(jax.jit, static_argnames=("ustrip",))
...     def __call__(self, t, *, ustrip=None, **_):
...         out = self.m0 * jnp.exp(u.ustrip("Gyr", t) / u.ustrip("Gyr", self.t_grow))
...         return out if ustrip is None else u.ustrip(AllowValue, ustrip, out)
...
```

```pycon
>>> m_of_t = ExponentialParameter(m0=u.Q(1e12, "Msun"), t_grow=u.Q(5.0, "Gyr"))
>>> m_of_t(u.Q(5.0, "Gyr"))
Q(2.71828183e+12, 'solMass')
```

`pot.params(t)` calls each parameter with the time as a quantity in the
potential's time unit, and with `ustrip` set to the unit the potential wants the
value in. `ustrip` is part of the contract every parameter honours -- a caller
can ask for a bare number in a unit of their choosing, and the `AllowValue`
overload is what lets the same line work whether `out` carries units or is
already a plain array:

```pycon
>>> round(float(m_of_t(u.Q(5.0, "Gyr"), ustrip=u.unit("Msun"))) / 1e12, 6)
2.718282
```

The fields are ordinary `equinox` fields, so they are pytree leaves with all the
properties `args` buys above -- and they are _named_, which `args[1]` is not:

```pycon
>>> m_of_t.t_grow
Q(5., 'Gyr')
```

A class also gives you a type to check for, which a factory does not:

```pycon
>>> isinstance(m_of_t, ExponentialParameter)
True
```

Use whichever fits. A one-off rule is a `galax.potential.params.Custom`;
something with a name, invariants, and a second user is a class.

## Evaluating every parameter at once

A potential keeps its parameters as the objects described above, and
`param_objs` maps each name to its object:

```pycon
>>> pot = gp.HernquistPotential(
...     m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5.0, "kpc"), units="galactic"
... )
>>> list(pot.param_objs)
['m_tot', 'r_s']
```

To get the values at a time, call `params`. It evaluates every parameter at that
time and returns a dictionary with one entry per parameter, plus `"G"` from the
potential's constants:

```pycon
>>> sorted(pot.params(u.Q(0.0, "Gyr")))
['G', 'm_tot', 'r_s']
```

By default each value is a plain array in the potential's unit system, which is
the form the potential's own jitted functions take, so this dictionary is also
the quickest way to see the numbers a potential is using at a given time. Pass
`ustrip=False` to keep the units:

```pycon
>>> pot.params(u.Q(0.0, "Gyr"), ustrip=False)["m_tot"]
Q(1.e+12, 'solMass')
```

A bare number is read as a time in the potential's time unit, which is Myr in
the `"galactic"` unit system used here.

For a time-dependent parameter the value follows the time. Here the mass is the
growing `galax.potential.params.Custom` from above:

```pycon
>>> pot = gp.HernquistPotential(
...     m_tot=gp.params.Custom(
...         func=growing, args=(u.Q(1e12, "Msun"), u.Q(1e11, "Msun/Gyr"))
...     ),
...     r_s=u.Q(5.0, "kpc"),
...     units="galactic",
... )
>>> [round(float(pot.params(u.Q(t, "Gyr"))["m_tot"]) / 1e12, 3) for t in (0.0, 2.0)]
[1.0, 1.2]
```

For a composite potential the result holds one such dictionary per component,
keyed by the component's name:

```pycon
>>> bulge = gp.KeplerPotential(m_tot=u.Q(1e10, "Msun"), units="galactic")
>>> comp = gp.CompositePotential(halo=pot, bulge=bulge)
>>> {name: sorted(values) for name, values in comp.params(u.Q(0.0, "Gyr")).items()}
{'halo': ['G', 'm_tot', 'r_s'], 'bulge': ['G', 'm_tot']}
```

## An orbit in a changing potential

A time-dependent parameter changes the orbits too. Here a triaxial NFW halo
flattens along $y$: its `q1` goes from 1 to 0.6 over 0.7 Gyr, a
`galax.potential.params.Custom` carrying its end value and duration in `args`:

```pycon
>>> import galax.coordinates as gc
>>> import galax.dynamics as gd
```

```pycon
>>> def flattening(t, q_end, t_end):
...     frac = jnp.clip(u.ustrip("Gyr", t) / u.ustrip("Gyr", t_end), 0.0, 1.0)
...     return u.Q(1.0 + (q_end - 1.0) * frac, "")
...
```

```pycon
>>> q1 = gp.params.Custom(func=flattening, args=(0.6, u.Q(0.7, "Gyr")))
>>> q1(u.Q(0.35, "Gyr"))
Q(0.8, '')
```

```pycon
>>> def halo(q1):
...     return gp.TriaxialNFWPotential(
...         m=u.Q(5.4e11, "Msun"),
...         r_s=u.Q(15.0, "kpc"),
...         q1=q1,
...         q2=u.Q(1.0, ""),
...         units="galactic",
...     )
...
```

The same starting point, integrated in the static halo and in the flattening
one:

```pycon
>>> w0 = gc.PhaseSpacePosition(q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0, 135, 0], "km/s"))
>>> ts = u.Q(jnp.linspace(0.0, 0.7, 400), "Gyr")
>>> orbit_static = gd.evaluate_orbit(halo(u.Q(1.0, "")), w0, ts)
>>> orbit_flat = gd.evaluate_orbit(halo(q1), w0, ts)
```

```pycon
>>> round(float(u.ustrip("kpc", orbit_flat.q.y[-1] - orbit_static.q.y[-1])), 1)
-0.9
```

Drawn as they are integrated, the static orbit is blue and the flattening one is
dotted red; the shaded ellipses sketch the halo's shape at that time.

<iframe src="../assets/flattening_orbit.html" loading="lazy"
        title="An orbit in a static triaxial NFW halo (blue) and in the same halo flattening with time (dotted red)"
        style="display:block; width:100%; max-width:560px; aspect-ratio:1000/840; border:0; margin:1em auto;"></iframe>

The animation is made by `scripts/make_flattening_orbit.py`, which runs this
example.
