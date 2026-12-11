---
description:
  Call the plain functions of a potential inside jax.jit and jax.vmap.
---

# How to call a potential's functions in `jax.jit` and `jax.vmap`

The potentials that have a
[kernel module](../reference/potential/kernel-contract.md) also have plain
functions that take bare arrays. They suit your own `jax.jit`, `jax.vmap` and
`jax.grad` code, because there are no units to carry through. This guide uses
the logarithmic and the harmonic oscillator potentials.

```pycon
>>> import jax
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
```

## Get the parameters

Build the potential as usual, and take its parameters at a time. The result is a
dictionary of bare arrays in the unit system of the potential, with `G` in it:

```pycon
>>> pot = gp.LogarithmicPotential(
...     v_c=u.Quantity(220.0, "km/s"), r_s=u.Quantity(5.0, "kpc"), units="galactic"
... )
>>> p = pot.params(0.0)
>>> sorted(p)
['G', 'r_s', 'v_c']
```

The numbers are in kpc, Myr and Msun, because the unit system is `"galactic"`.
Give the functions positions and times in that same system. Nothing checks it.

## Call a function at one point

A spherical potential takes one radius. The functions return a number:

```pycon
>>> round(float(gp.logarithmic.potential(p, 8.0)), 6)
0.113615
```

A potential that is not spherical takes one position of shape `(3,)`. The
harmonic oscillator is the potential
$\Phi = \tfrac{1}{2} \sum_i (\omega_i q_i)^2$:

```pycon
>>> ho = gp.HarmonicOscillatorPotential(
...     omega=u.Quantity([1.0, 2.0, 3.0], "1/Myr"), units="galactic"
... )
>>> p_ho = ho.params(0.0)
>>> xyz = jnp.array([1.0, 1.0, 1.0])
>>> float(gp.harmonicoscillator.potential(p_ho, xyz))
7.0
>>> gp.harmonicoscillator.gradient(p_ho, xyz).tolist()
[1.0, 4.0, 9.0]
```

## Map over many points

The functions work on one point. Use `jax.vmap` for many, with `None` for the
parameters, which are shared:

```pycon
>>> pos = jnp.array([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [4.0, 4.0, 4.0]])
>>> r = jnp.linalg.norm(pos, axis=-1)
>>> phis = jax.vmap(gp.logarithmic.potential, in_axes=(None, 0))(p, r)
>>> [round(float(v), 6) for v in phis]
[0.113615, 0.113615, 0.108599]
```

The gradient of a spherical potential takes the position, not the radius:

```pycon
>>> g = jax.vmap(gp.logarithmic.gradient, in_axes=(None, 0))(p, pos)
>>> g.shape
(3, 3)
```

These agree with the potential class on the same points:

```pycon
>>> bool(jnp.allclose(phis, pot.potential(u.Quantity(pos, "kpc"), 0.0).value))
True
```

## Compile and differentiate

The functions are already `jax.jit`-compiled. Wrap a whole `vmap` in `jax.jit`
to compile the loop too, and differentiate with respect to a parameter by
putting it into the dictionary:

```pycon
>>> mapped = jax.jit(jax.vmap(gp.logarithmic.potential, in_axes=(None, 0)))
>>> mapped(p, r).shape
(3,)
>>> def energy(v_c):
...     return gp.logarithmic.potential({**p, "v_c": v_c}, 8.0)
...
>>> round(float(jax.grad(energy)(p["v_c"])), 6)
1.009928
```

## Where to look next

- The [kernel module contract](../reference/potential/kernel-contract.md) states
  the arguments of every function, the rule at the origin and the float32
  limits.
- The reference pages of the
  [logarithmic](../reference/api/potential/logarithmic.md) and
  [harmonic oscillator](../reference/api/potential/harmonicoscillator.md)
  modules list their functions.
