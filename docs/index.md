---
description: galax is a JAX library for galactic dynamics.
---

# galax

`galax` computes gravitational potentials and the orbits of stars, star clusters
and galaxies in them. Its classes and functions take quantities with units,
through [unxt](https://unxt.readthedocs.io). Because `galax` is written in
[JAX](https://docs.jax.dev), the same code runs on a CPU or a GPU, and you can
integrate a whole batch of orbits in one call.

[How to install galax](how-to/install.md) has the steps to install it.

Here is the orbit of a star near the Sun, integrated for 2 Gyr in the Milky Way
model:

```pycon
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

`galax` is planned as the successor to
[gala](https://gala.adrian.pw/en/latest/). If you have used gala, the
[tutorials](tutorials/index.md) page lists the gala lessons still to come.

## Contributing

`galax` is developed in
[a public repository on GitHub](https://github.com/GalacticDynamics/galax). If
you find a bug or a typo, or want a tutorial or a feature that is not here,
please [open an issue](https://github.com/GalacticDynamics/galax/issues). The
[contributing guide](https://github.com/GalacticDynamics/galax/blob/main/.github/CONTRIBUTING.md)
says how to work on `galax`, and [About](about/index.md) has the citation and
the authors.
