---
description:
  Why every parameter of a galax potential is an object called at a time, how
  values become parameters, and what that means for units, JAX transforms and
  time symmetry.
---

# Parameters as callables of time

A `galax` potential holds each of its parameters, such as its mass or its scale
radius, as an object, and it gets the value by calling the object at a time,
`p(t)`. This page explains why, what happens to a value when it becomes a
parameter, and what the design means for units, for `jax.jit`, `jax.vmap` and
`jax.grad`, and for the time symmetry of a potential. For the steps, see
[How to give a potential time-dependent parameters](../how-to/time-dependent-parameters.md);
for a worked example, see
[Build your own parameter](../tutorials/build-your-own-parameter.md).

The examples switch on 64-bit floats, which [Precision](precision.md) explains.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
```

## One kind of object

Every parameter is a subclass of
[`AbstractParameter`][galax.potential.params.AbstractParameter]. That is an
[`equinox.Module`][equinox.Module] with one abstract method,
`__call__(t, *, ustrip=None, **kwargs)`, which returns the value at the time
`t`. The code of a potential only ever asks for its parameters this way. The
Hernquist potential, for example, calls `self.params(t)` and passes the result
to a function of the radius. It never looks at what kind of parameter it holds.

That is why a potential whose mass grows needs no special potential class. A
mass fixed at $10^{12}\,M_\odot$, a mass that grows along a straight line, and a
mass read from a table are three parameter objects with different rules inside,
and the same `galax.potential.HernquistPotential` evaluates all three. The time
dependence lives in the parameter, so the potential's own code stays the same.

## A constant is a parameter too

A fixed value becomes a `galax.potential.params.Constant`:

```pycon
>>> pot = gp.HernquistPotential(
...     m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5.0, "kpc"), units="galactic"
... )
>>> type(pot.m_tot).__name__
'Constant'
```

It is called at a time like any other parameter, and it gives the same answer at
every time:

```pycon
>>> pot.m_tot(u.Q(0.0, "Gyr"))
Q(1.e+12, 'solMass')
>>> pot.m_tot(u.Q(5.0, "Gyr"))
Q(1.e+12, 'solMass')
```

A `Constant` ignores the time, so for a `Constant` alone the time is optional:

```pycon
>>> pot.m_tot()
Q(1.e+12, 'solMass')
```

At each call a `Constant` returns its stored value, converted to the unit it is
asked for. What sets it apart from the other parameters is its type, which is
how a potential knows it is static (see [Time symmetry](#time-symmetry)).

## What a value becomes

Each parameter of a potential class is declared as a
[`ParameterField`][galax.potential.params.ParameterField] with a dimension, such
as `ParameterField(dimensions="mass")`. When a potential is built, the field
converts whatever it is given into a parameter:

- A parameter object, built in or your own, is kept as it is.
- A [`Quantity`][unxt.quantity.Quantity] becomes a `Constant`, in the unit the
  potential's unit system has for that dimension.
- A bare number becomes a `Constant` too, read in that same unit.
- A function becomes a [`Custom`][galax.potential.params.Custom], but only if
  its return annotation records a dimension, and that dimension must match the
  field's.

For example, a mass given in kilograms and a radius given as a bare number both
end up in the `"galactic"` units, solar masses and kpc:

```pycon
>>> pot = gp.HernquistPotential(m_tot=u.Q(2e42, "kg"), r_s=5.0, units="galactic")
>>> pot.m_tot
Constant(Q(1.00582884e+12, 'solMass'))
>>> pot.r_s
Constant(Q(5., 'kpc'))
```

A function passed straight to a potential has to say what it returns. One
annotation that records a dimension is `unxts.parametric.ParametricQuantity`;
without one, the potential raises a `TypeError`:

```pycon
>>> def mass(t):
...     return u.Q(1e12, "Msun")
...
>>> try:
...     gp.HernquistPotential(m_tot=mass, r_s=u.Q(5.0, "kpc"), units="galactic")
... except TypeError as e:
...     print(e)
...
Parameter function must have a return annotation
```

Wrapping the function in `Custom` yourself skips this check, and it is the usual
route, because `Custom` also carries the data the function needs (see
[Parameters and JAX](#parameters-and-jax)).

There is no built-in parameter that interpolates a table. A table is data for a
function that interpolates it, so it is a `Custom` whose `args` hold the grid
and the values. A rule that deserves a name and its own fields is a subclass of
`AbstractParameter`, and the field keeps it as it is.

## Units and the `ustrip` contract

A potential evaluates its parameters with `pot.params(t)`. That turns `t` into a
quantity in the potential's time unit, so a bare number is a time in that unit.
It then calls each parameter with that time, and with `ustrip` set to the unit
the potential's unit system has for the parameter's dimension. The result is a
dictionary of plain arrays, which is the form the potential's jitted functions
take:

```pycon
>>> pot.params(u.Q(0.0, "Gyr"))["m_tot"]
Array(1.00582884e+12, dtype=float64, weak_type=True)
```

So `ustrip` is part of what every parameter must do. When `ustrip` is a unit,
the parameter returns a plain array in that unit. When it is `None`, the
parameter returns a quantity. The built-in parameters end with
`out if ustrip is None else u.ustrip(AllowValue, ustrip, out)`, and `AllowValue`
lets that line work whether `out` carries units or is already a plain array. A
parameter you write yourself should do the same.

A parameter object you build yourself keeps its value in the unit you gave it,
and the conversion happens at each call. A `Constant` you build yourself in
kilograms stays in kilograms inside the potential, and `pot.params(t)` still
returns solar masses:

```pycon
>>> pot = gp.HernquistPotential(
...     m_tot=gp.params.Constant(u.Q(2e42, "kg")), r_s=5.0, units="galactic"
... )
>>> pot.m_tot
Constant(Q(2.e+42, 'kg'))
>>> pot.params(u.Q(0.0, "Gyr"))["m_tot"]
Array(1.00582884e+12, dtype=float64, weak_type=True)
```

## Parameters and JAX

A potential is an `equinox.Module`, and so is each of its parameters. To JAX,
the potential is a pytree, and the arrays inside its parameters are leaves. That
is what lets the JAX transforms see through a parameter. `jax.jit` traces the
arrays as data, `jax.vmap` maps over them, and `jax.grad` differentiates with
respect to them.

Here a mass grows along a straight line from `m0`. The potential at one point is
a function of `m0`, and the three transforms all apply to it:

```pycon
>>> def growing(t, m0, rate):
...     return m0 + rate * t
...
>>> def phi(m0):
...     m_tot = gp.params.Custom(
...         func=growing, args=(u.Q(m0, "Msun"), u.Q(1e11, "Msun/Gyr"))
...     )
...     pot = gp.HernquistPotential(m_tot=m_tot, r_s=u.Q(5.0, "kpc"), units="galactic")
...     return u.ustrip(
...         "kpc2/Myr2", pot.potential(u.Q([8.0, 0, 0], "kpc"), u.Q(1.0, "Gyr"))
...     )
...
>>> jax.jit(phi)(1e12)
Array(-0.38064249, dtype=float64)
>>> jax.vmap(phi)(jnp.asarray([1e12, 2e12]))
Array([-0.38064249, -0.72668112], dtype=float64)
>>> jax.grad(phi)(1e12)
Array(-3.46038627e-13, dtype=float64, weak_type=True)
```

The one part of a `Custom` that JAX does not trace is its `func`. It is a static
field: it is hashed, not traced. Data the function closes over is then invisible
to JAX, because it is not a leaf. Compare a `Custom` with its data in `args` and
the same rule written as a closure:

```pycon
>>> with_args = gp.params.Custom(
...     func=growing, args=(u.Q(1e12, "Msun"), u.Q(1e11, "Msun/Gyr"))
... )
>>> def closed(t):
...     return u.Q(1e12, "Msun") + u.Q(1e11, "Msun/Gyr") * t
...
>>> closure = gp.params.Custom(func=closed)
>>> len(jax.tree.leaves(with_args)), len(jax.tree.leaves(closure))
(2, 0)
```

Both give the same numbers, but the closure has three problems that the numbers
do not show. A closure is hashed by identity, so rebuilding one over the same
data makes a fresh [`jax.jit`][jax.jit] cache entry and recompiles. And
[`equinox.tree_serialise_leaves`][equinox.tree_serialise_leaves] writes only
leaves, so saving a potential silently drops data held in a closure. You cannot
differentiate with respect to it either. Data in `args` or `kwargs` has none of
these problems, because both are ordinary fields.

The fields of your own subclass are ordinary `equinox` fields, so they are
leaves in the same way, with names instead of positions.

## Time symmetry

Every potential reports a [`TimeSymmetry`][galax.potential.TimeSymmetry]. For a
single potential it is `STATIC` only when every parameter is a `Constant`. It is
read from the types of the parameters, never from their values. A `Custom` that
returns the same mass at every time, or a `galax.potential.params.Linear` with a
slope of zero, makes the potential `NONE`:

```pycon
>>> flat = gp.params.Linear(slope=u.Q(0.0, "Msun/Gyr"), point_value=u.Q(1e12, "Msun"))
>>> pot = gp.HernquistPotential(m_tot=flat, r_s=u.Q(5.0, "kpc"), units="galactic")
>>> pot.time_symmetry
<TimeSymmetry.NONE: 'none'>
```

When the types cannot show that a potential is static, the answer is `NONE`, so
a miss makes `galax` ask for a time and never gives a wrong answer. Only a
`STATIC` potential can be called without a time, and it is then evaluated at
$t = 0$:

```pycon
>>> try:
...     pot.potential(u.Q([8.0, 0, 0], "kpc"), None)
... except TypeError as e:
...     print(e)
...
HernquistPotential declares time symmetry 'none'; a call without a time
needs 'static'. Pass the time t.
```

Other parts of `galax` that need a potential fixed in time check the same thing.
Building a multipole profile at a single time needs a `STATIC` potential, and
exporting a potential to `gala` or `galpy` needs every parameter to be a
`Constant`. So use a `Constant` for a value that does not change, rather than a
rule that happens to return the same number.

## See also

- [How to give a potential time-dependent parameters](../how-to/time-dependent-parameters.md)
  for the built-in parameters, `Custom`, tables and your own classes.
- [Build your own parameter](../tutorials/build-your-own-parameter.md), which
  grows a halo with a `Custom` and then with a class.
- The [parameters reference](../reference/api/potential/params.md) for every
  parameter class.
