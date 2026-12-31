---
description:
  How a galax potential is put together, from the class and its parameters to
  the plain functions it calls, and why its methods take arrays, quantities and
  coordinates.
---

# How a potential is built

A `galax` potential such as `galax.potential.HernquistPotential` has three
layers. There is a class that holds the parameters, the unit system and the
constants. For many built-in potentials there is a module of plain functions,
here `galax.potential.hernquist`, that does the arithmetic on bare arrays. And
there are the functions of a potential, such as
[`galax.potential.potential`][galax.potential.potential], which take a position
in whatever form you have it and pass it on to the class. This page explains
what each layer does and why `galax` splits the work this way.

The examples switch on 64-bit floats, which [Precision](precision.md) explains.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import coordinax as cx
>>> from dataclassish import replace
>>> import galax.potential as gp
```

## The class

Every potential is an [Equinox](https://docs.kidger.site/equinox/) module, a
frozen dataclass that JAX treats as a pytree. The base class is
`galax.potential.AbstractPotential`. Most built-in potentials subclass
[`AbstractSinglePotential`][galax.potential.AbstractSinglePotential], which adds
two keyword-only fields to the parameters of the model: `units`, the unit
system, and `constants`, which holds `G`.

```pycon
>>> pot = gp.HernquistPotential(
...     m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5.0, "kpc"), units="galactic"
... )
>>> pot.m_tot
Constant(Q(1.e+12, 'solMass'))
>>> pot.constants["G"]
Q(4.49850215e-12, 'kpc3 / (solMass Myr2)')
```

The constructor converts each quantity you pass, and `G`, into the unit system
once, so for this potential the numbers are in kpc, Myr and Msun. The parameters
and the unit system play different roles under JAX. The arrays in the
parameters, and `G`, are leaves of the pytree, so `jax.jit` traces them and
`jax.grad` can differentiate with respect to them. The unit system is a static
field: it is part of the structure of the pytree, so a potential in a different
unit system compiles a new function.

```pycon
>>> jax.tree.leaves(pot)
[Array(4.49850215e-12, dtype=float64, weak_type=True),
 Array(1.e+12, dtype=float64, weak_type=True),
 Array(5., dtype=float64, weak_type=True)]
```

Because the class is frozen, a potential cannot be changed in place. To change a
parameter you make a new potential with `replace`, which runs the constructor
again, so a new quantity is converted to the unit system as well:

```pycon
>>> heavier = replace(pot, m_tot=u.Q(2e12, "Msun"))
>>> heavier.m_tot
Constant(Q(2.e+12, 'solMass'))
>>> pot.m_tot
Constant(Q(1.e+12, 'solMass'))
>>> replace(pot, r_s=u.Q(5000.0, "pc")).r_s
Constant(Q(5., 'kpc'))
```

Because a potential cannot change, a function that takes one as an argument
cannot change it behind your back. And because a potential is a pytree, it can
be passed to `jax.jit`, `jax.vmap` and `jax.grad` like an array.

A sum of potentials is a
[`CompositePotential`][galax.potential.CompositePotential], a subclass of
[`AbstractCompositePotential`][galax.potential.AbstractCompositePotential]. It
is also a mapping from names to potentials, and its potential, gradient, density
and Hessian are the sums of those of its components. All components must share
one unit system, which the composite checks when it is built. A
[`TransformedPotential`][galax.potential.TransformedPotential], such as the one
[`gp.translate`][galax.potential.translate] returns, wraps another potential and
changes the position before it reaches it.
[How to combine potentials](../how-to/combine-potentials.md) shows composites in
use, and the
[composites and transforms](../reference/api/potential/composites-and-transforms.md)
page lists the classes.

## Its parameters

Each parameter of a potential is an object that is called with a time and
returns the value at that time; a number or a quantity becomes a
`galax.potential.params.Constant`. `HernquistPotential` gets all its parameters
at once from `pot.params(t)`, which evaluates every parameter at `t` and returns
a dictionary of bare arrays in the unit system of the potential, with `G` in it:

```pycon
>>> p = pot.params(0.0)
>>> sorted(p)
['G', 'm_tot', 'r_s']
```

The kernel functions in the next section take this dictionary.

## Its kernel module

Many built-in potentials keep their formulas in plain functions, and the class
calls them, in most cases for its potential and density (the kernel module
contract lists the exceptions). For the Hernquist potential they are in the
public module `galax.potential.hernquist`, and the
[kernel module contract](../reference/potential/kernel-contract.md) lists the
functions and their arguments. The class method `_potential` of
`HernquistPotential` computes the radius, calls `pot.params(t)` and returns
`galax.potential.hernquist.potential(p, r)`. So the method and the function give
the same number:

```pycon
>>> r = jnp.array(8.0)
>>> gp.hernquist.potential(p, r)
Array(-0.34603863, dtype=float64, weak_type=True)
>>> pot.potential(jnp.array([8.0, 0, 0]), 0.0)
Array(-0.34603863, dtype=float64)
```

In `galax.potential.hernquist` only `potential` and `density` are written out by
hand. The radial derivatives come from `potential` by `jax.grad`, and the
module's gradient and Hessian are built from the radial derivatives. The
enclosed mass is $r^2\Phi'(r)/G$, and the Laplacian is $4\pi G\rho$ from
`density`. Other modules write out a different set of functions by hand. The
Hernquist class takes its gradient and Hessian from its own `_potential` by
autodiff in the base class, and away from the origin they agree with the module
functions to round-off.

The split keeps each formula in one place. It also gives you functions on bare
arrays for your own `jax.jit`, `jax.vmap` and `jax.grad` code, where nothing
checks the units, as the
[contract's units section](../reference/potential/kernel-contract.md#units)
explains.

## Why every method takes arrays, quantities and coordinates

The method `pot.potential(x, t)` only calls
[`galax.potential.potential(pot, x, t)`][galax.potential.potential], a different
function from `galax.potential.hernquist.potential`, and so do `gradient`,
`density`, `hessian` and the others. These functions are
[plum](https://github.com/beartype/plum) multiple-dispatch functions: each is
one name with several methods, and plum picks the method from the types of all
the arguments. For `potential`, `gradient`, `density`, `laplacian` and `hessian`
there is a method for bare arrays and a general method for every other input,
which covers `unxt` quantities and `coordinax` vectors. `gradient` also has a
method for quantities. A new kind of input needs one more method on the same
function, and the existing methods stay as they are. The same call works with
each kind of input:

=== "Arrays"

    ```pycon
    >>> x = jnp.array([8.0, 0, 0])
    >>> pot.potential(x, 0.0)
    Array(-0.34603863, dtype=float64)
    ```

    An array is read in the unit system of the potential, here kpc and Myr, and
    the result is a bare array in kpc²/Myr².

=== "Quantities"

    ```pycon
    >>> x = u.Q([8.0, 0, 0], "kpc")
    >>> pot.potential(x, u.Q(0.0, "Myr"))
    Q(-0.34603863, 'kpc2 / Myr2')
    ```

=== "Coordinates"

    ```pycon
    >>> x = cx.CartesianPos3D.from_([8.0, 0, 0], "kpc")
    >>> pot.potential(x, u.Q(0.0, "Myr"))
    Q(-0.34603863, 'kpc2 / Myr2')
    ```

The general method does three things. It converts the input to bare arrays of
Cartesian positions and times in the unit system of the potential, it calls the
class's private method (`_potential`, `_gradient` and so on), and it puts the
unit back on the result. So a quantity in other units gives the same answer, in
the units of the potential:

```pycon
>>> pot.potential(u.Q([8000.0, 0, 0], "pc"), u.Q(0.0, "Gyr"))
Q(-0.34603863, 'kpc2 / Myr2')
```

The array method skips the unit conversion, because it trusts that the numbers
are already in the unit system, and it returns a bare array.

A `coordinax` position in any representation that fixes a point is converted to
Cartesian first, and a coordinate in a reference frame is moved to the frame of
the simulation. The kind of the result follows the kind of the input. The
gradient of an array is an array, the gradient of a quantity at a quantity time,
or with no time argument at all (`pot.gradient(x)`), is a quantity, and the
gradient of a `coordinax` position is a `coordinax` acceleration:

```pycon
>>> type(pot.gradient(jnp.array([8.0, 0, 0]), 0.0)).__name__
'ArrayImpl'
>>> type(pot.gradient(u.Q([8.0, 0, 0], "kpc"), u.Q(0.0, "Myr"))).__name__
'Quantity'
>>> x = cx.vecs.SphericalPos(r=u.Q(8.0, "kpc"), theta=u.Q(90, "deg"), phi=u.Q(0, "deg"))
>>> type(pot.gradient(x, u.Q(0.0, "Myr"))).__name__
'CartesianAcc3D'
```

Units therefore cross the boundary twice, once on the way in and once on the way
out. Everything in between, the private methods, `pot.params(t)` and the kernel
functions, works on bare arrays in one unit system, which keeps the compiled
code free of unit bookkeeping.

The time is converted the same way as the position. It may be left out for a
static potential, such as one whose parameters are all
`galax.potential.params.Constant`, and it is then 0. Any other potential needs
one, even one whose parameters happen to return the same value at every time,
unless the input carries its own, as a `galax.coordinates.PhaseSpaceCoordinate`
does.

Positions may have any number of leading batch axes, and the result has the same
leading axes:

```pycon
>>> x = u.Q(jnp.ones((4, 2, 3)), "kpc")
>>> t = u.Q(0.0, "Myr")
>>> pot.potential(x, t).shape, pot.gradient(x, t).shape, pot.hessian(x, t).shape
((4, 2), (4, 2, 3), (4, 2, 3, 3))
```

## Where to look next

- [How to combine potentials](../how-to/combine-potentials.md) builds a model
  from several components.
- [How to call a potential's functions in `jax.jit` and `jax.vmap`](../how-to/call-potential-functions.md)
  uses the kernel functions in your own code.
- The [kernel module contract](../reference/potential/kernel-contract.md) is the
  reference for the module functions.
- The [functions of a potential](../reference/api/potential/functions.md) page
  lists the dispatched functions.
