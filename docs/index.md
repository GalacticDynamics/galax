---
description: galax is a JAX library for galactic dynamics.
---

# galax

`galax` is a library for galactic dynamics: gravitational potentials, and the
orbits of stars, star clusters and galaxies in them. It is written in
[JAX](https://docs.jax.dev), so everything in it can be differentiated,
compiled, batched, and run on a GPU. Every input and output carries its units,
through [unxt](https://unxt.readthedocs.io). And the models are built from parts
you can combine, give time-dependent parameters, or write yourself. `galax` is
planned as the successor to [gala](https://gala.adrian.pw/en/latest/).

[How to install galax](how-to/install.md) has the steps to install it. The
examples below show what it can do.

## An orbit in the Milky Way

Here is the orbit of a star near the Sun, integrated for 2 Gyr in a model of the
Milky Way:

```pycon
>>> import jax
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.coordinates as gc
>>> import galax.dynamics as gd
>>> import galax.potential as gp

>>> mw = gp.MilkyWayPotential()
>>> w0 = gc.PhaseSpacePosition(q=u.Q([-8.1, 0, 0.02], "kpc"), p=u.Q([13, 245, 8.0], "km/s"))
>>> t = u.Q(jnp.linspace(0, 2_000, 2_001), "Myr")
>>> orbit = gd.evaluate_orbit(mw, w0, t)
>>> orbit.q.x[-1].round(2)
Q(5.29, 'kpc')
```

```python exec="on" html="on"
import io

import jax.numpy as jnp
import matplotlib

matplotlib.use("agg")

import unxt as u
import galax.coordinates as gc
import galax.dynamics as gd
import galax.potential as gp

mw = gp.MilkyWayPotential()
w0 = gc.PhaseSpacePosition(q=u.Q([-8.1, 0, 0.02], "kpc"), p=u.Q([13, 245, 8.0], "km/s"))
t = u.Q(jnp.linspace(0, 2_000, 2_001), "Myr")
orbit = gd.evaluate_orbit(mw, w0, t)

ax = orbit.plot(x="x", y="y")
buffer = io.StringIO()
ax.figure.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
```

The positions and velocities go in with their units, and the orbit comes back
with them. `MilkyWayPotential` is a disk, a bulge, a nucleus and a dark matter
halo, added together.

## A thousand orbits in one call

Give `evaluate_orbit` a batch of starting points and it integrates all of them
at once. Here are 1,000 stars scattered around the Sun's position and velocity:

```pycon
>>> key1, key2 = jax.random.split(jax.random.key(0))
>>> q = u.Q([-8.1, 0, 0.02], "kpc") + u.Q(jax.random.normal(key1, (1_000, 3)), "kpc") * 0.5
>>> p = u.Q([13, 245, 8.0], "km/s") + u.Q(jax.random.normal(key2, (1_000, 3)), "km/s") * 20
>>> w0s = gc.PhaseSpacePosition(q=q, p=p)
>>> t = u.Q(jnp.linspace(0, 1_000, 1_001), "Myr")
>>> orbits = gd.evaluate_orbit(mw, w0s, t)
>>> orbits.shape
(1000, 1001)
```

```python exec="on" html="on"
import io

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt

import unxt as u
import galax.coordinates as gc
import galax.dynamics as gd
import galax.potential as gp

mw = gp.MilkyWayPotential()
key1, key2 = jax.random.split(jax.random.key(0))
q = u.Q([-8.1, 0, 0.02], "kpc") + u.Q(jax.random.normal(key1, (1_000, 3)), "kpc") * 0.5
p = u.Q([13, 245, 8.0], "km/s") + u.Q(jax.random.normal(key2, (1_000, 3)), "km/s") * 20
t = u.Q(jnp.linspace(0, 1_000, 1_001), "Myr")
orbits = gd.evaluate_orbit(mw, gc.PhaseSpacePosition(q=q, p=p), t)

x = u.ustrip("kpc", orbits.q.x)
y = u.ustrip("kpc", orbits.q.y)
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(x[:, -1], y[:, -1], s=2, alpha=0.5)
ax.set_xlabel("x [kpc]")
ax.set_ylabel("y [kpc]")
ax.set_aspect("equal")
ax.set_title("1,000 stars after 1 Gyr")
buffer = io.StringIO()
fig.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
```

The integration is compiled the first time it runs, and later calls reuse the
compiled code. On an Apple M2 Pro CPU in float64, the batch above takes under
1.5 s once compiled; we measured it over five repeated calls.

## Derivatives through potentials and orbits

Because `galax` is written in JAX, you can take derivatives of what it computes
with `jax.grad`. Here is how fast the circular velocity at 8 kpc changes with
the mass of an NFW halo:

```pycon
>>> x = u.Q([8.0, 0, 0], "kpc")
>>> def v_circ(log10_mass):
...     halo = gp.NFWPotential(
...         m=u.Q(10**log10_mass, "Msun"), r_s=u.Q(15, "kpc"), units="galactic"
...     )
...     return u.ustrip("km/s", halo.local_circular_velocity(x, u.Q(0, "Myr")))
...

>>> round(float(v_circ(12.0)), 1)
206.9
>>> round(float(jax.grad(v_circ)(12.0)), 1)
238.2
```

`jax.vmap` evaluates the same function for many halo masses at once:

```pycon
>>> jax.vmap(v_circ)(jnp.array([11.5, 12.0, 12.5])).round(1)
Array([116.3, 206.9, 367.9], dtype=float64)
```

The derivative also goes through an orbit integration. Here is how the star's
distance from the Galactic center after 1 Gyr depends on its starting velocity.
Reverse-mode `jax.grad` needs the solver to keep checkpoints, which
`diffrax.RecursiveCheckpointAdjoint` does:

```pycon
>>> import diffrax as dfx
>>> import galax.orbits as go

>>> solver = go.OrbitSolver(adjoint=dfx.RecursiveCheckpointAdjoint())
>>> def final_radius(v_y):
...     w0 = gc.PhaseSpacePosition(
...         q=u.Q([-8.1, 0, 0.02], "kpc"), p=u.Q(jnp.array([13.0, v_y, 8.0]), "km/s")
...     )
...     orbit = gd.evaluate_orbit(mw, w0, t, solver=solver)
...     x, y = u.ustrip("kpc", orbit.q.x[-1]), u.ustrip("kpc", orbit.q.y[-1])
...     return jnp.hypot(x, y)
...

>>> round(float(final_radius(245.0)), 3)
8.477
>>> round(float(jax.grad(final_radius)(245.0)), 3)
0.144
```

So a star starting 1 km/s faster ends about 0.14 kpc farther out. Derivatives
like these are what you need to fit a model to data with gradient-based
optimizers or Hamiltonian Monte Carlo.

## Models built from parts

Potentials add together, and any parameter can change with time. Here the Milky
Way gets a bar that turns at a fixed pattern speed:

```pycon
>>> bar = gp.LongMuraliBarPotential(
...     m_tot=u.Q(1e10, "Msun"),
...     a=u.Q(4, "kpc"),
...     b=u.Q(1, "kpc"),
...     c=u.Q(1, "kpc"),
...     alpha=gp.params.Linear(slope=u.Q(-2.3, "deg/Myr"), point_value=u.Q(25.0, "deg")),
...     units="galactic",
... )
>>> barred_mw = mw + bar
>>> orbit = gd.evaluate_orbit(barred_mw, w0, t)
>>> orbit.q.x[-1].round(2)
Q(-2.35, 'kpc')
```

`galax.potential` has more than 30 analytic potentials, multipole and SCF
expansions, and potentials published in papers. You can shift and rotate any of
them, or write your own. Each built-in potential also comes as
[plain functions](how-to/call-potential-functions.md) that you can call inside
your own JAX code.

## What else is in galax

- Orbits: adaptive [diffrax](https://docs.kidger.site/diffrax/) solvers by
  default, and any vector field you write yourself
  ([Integrating fields](tutorials/integrate-a-field.md)).
- Chaos indicators:
  [variational equations and Lyapunov exponents](how-to/variational-equations.md).
- Actions, angles and frequencies, from isochrone and harmonic-oscillator toy
  models and with the O2GF method, in `galax.actionangle`.
- Mock stellar streams from a progenitor cluster, in `galax.dynamics`.
- Direct N-body integration with softening, in `galax.nbody`.
- Conversion to and from [gala](https://gala.adrian.pw/en/latest/) and
  [galpy](https://docs.galpy.org) potentials, and to and from astropy
  coordinates.

## Where to start

- If you are new to galactic dynamics or to `galax`, start with the
  [tutorials](tutorials/index.md), beginning with
  [Your first orbit](tutorials/first-orbit.md).
- If you have a task in mind, the [how-to guides](how-to/index.md) give the
  steps for one task each, such as giving a potential
  [time-dependent parameters](how-to/time-dependent-parameters.md).
- If you want to know why `galax` works the way it does, read the
  [explanation](explanation/index.md) pages.
- If you are looking up a term, or the contracts and tables `galax` follows,
  they are in the [reference](reference/index.md). Its API pages are being added
  package by package.

If you have used gala, the [tutorials](tutorials/index.md) page lists the gala
lessons still to come.

## Contributing

`galax` is developed in
[a public repository on GitHub](https://github.com/GalacticDynamics/galax). If
you find a bug or a typo, or want a tutorial or a feature that is not here,
please [open an issue](https://github.com/GalacticDynamics/galax/issues). The
[contributing guide](https://github.com/GalacticDynamics/galax/blob/main/.github/CONTRIBUTING.md)
says how to work on `galax`, and [About](about/index.md) has the citation and
the authors.
