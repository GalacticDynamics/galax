---
description:
  Replace a flattened galaxy by its far field, see where the expansion works,
  integrate orbits in it, and build the same field from particles.
---

# Orbits around a flattened galaxy, with its far field

Far from a galaxy, its pull is close to that of a point mass. Closer in, but
still outside it, its shape matters: a flattened galaxy pulls harder along its
long axis than along its short one. The far field keeps that shape as a short
series of multipoles, and it is accurate everywhere outside a sphere that holds
the galaxy's mass.

In this tutorial we will build the far field of a flattened galaxy with
[`FarField`][galax.potential.ops.FarField], see where it works, integrate orbits
in it, and build the same far field from a sample of particles.

We start with the imports, and turn on 64-bit floats:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import numpy as np
>>> import unxt as u
>>> from plum import convert
>>> import galax.coordinates as gc
>>> import galax.dynamics as gd
>>> import galax.potential as gp
```

## The galaxy

Our galaxy has a triaxial Gaussian of $3 \times 10^{10}\,M_\odot$ for its stars,
with standard deviations of 3, 1.8 and 0.9 kpc along its axes, in a dark-matter
halo:

```pycon
>>> stars = gp.TriaxialGaussianPotential(
...     m_tot=u.Q(3e10, "Msun"), r_s=u.Q(3.0, "kpc"), q1=0.6, q2=0.3, units="galactic"
... )
>>> halo = gp.NFWPotential(m=u.Q(3e11, "Msun"), r_s=u.Q(15.0, "kpc"), units="galactic")
>>> galaxy = gp.CompositePotential(halo=halo, stars=stars)
```

The stars' potential has no closed form. Each evaluation is a numerical
integral, which makes it the slow part of the galaxy.

## The far field

We replace the stars by their far field, to degree 4. Almost all of their mass
lies within 18 kpc of the centre, so that is `r_max`:

```pycon
>>> far = gp.ops.FarField(stars, l_max=4, r_max=u.Q(18.0, "kpc"))
```

`far` is a potential like any other. At 25 kpc along the long axis it matches
the stars to within $10^{-4}$. A position can be a bare array in the potential's
units, a quantity or a coordinax position:

=== "Arrays"

    ```pycon
    >>> x, t = jnp.array([25.0, 0, 0]), 0.0
    >>> phi_far, phi_stars = far.potential(x, t), stars.potential(x, t)
    >>> bool(abs(phi_far / phi_stars - 1) < 1e-4)
    True
    ```

=== "Quantities"

    ```pycon
    >>> x, t = u.Q([25.0, 0, 0], "kpc"), u.Q(0.0, "Myr")
    >>> phi_far, phi_stars = far.potential(x, t), stars.potential(x, t)
    >>> bool(abs(phi_far / phi_stars - 1) < 1e-4)
    True
    ```

=== "Coordinates"

    ```pycon
    >>> import coordinax as cx
    >>> x, t = cx.CartesianPos3D.from_(u.Q([25.0, 0, 0], "kpc")), u.Q(0.0, "Myr")
    >>> phi_far, phi_stars = far.potential(x, t), stars.potential(x, t)
    >>> bool(abs(phi_far / phi_stars - 1) < 1e-4)
    True
    ```

The monopole alone, `l_max=0`, treats the stars as a point mass. At the same
point it is off by about 1%:

```pycon
>>> mono = gp.ops.FarField(stars, l_max=0, r_max=u.Q(18.0, "kpc"))
>>> x, t = u.Q([25.0, 0, 0], "kpc"), u.Q(0.0, "Myr")
>>> round(float(abs(mono.potential(x, t) / stars.potential(x, t) - 1)), 3)
0.011
```

## Where the far field works

The plot shows the relative error of the far field along the long axis, for four
degrees. Outside `r_max`, the dashed line, each degree brings the error down,
and most quickly far from the stars. Far out, the `l_max = 8` curve levels off
at a few times $10^{-9}$; part of that is the stars' mass beyond `r_max`, which
the far field leaves out. Inside `r_max` the expansion is not the stars'
potential, and near the centre it is far off whatever the degree:

```python exec="on" html="on" session="orbits-with-a-far-field"
import io

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib
import numpy as np

matplotlib.use("agg")
import matplotlib.pyplot as plt

import unxt as u

import galax.potential as gp

stars = gp.TriaxialGaussianPotential(
    m_tot=u.Q(3e10, "Msun"), r_s=u.Q(3.0, "kpc"), q1=0.6, q2=0.3, units="galactic"
)
t = u.Q(0.0, "Myr")
x = np.linspace(1.0, 60.0, 240)
points = u.Q(np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=-1), "kpc")
exact = stars.potential(points, t)

fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
for l_max in [0, 2, 4, 8]:
    far = gp.ops.FarField(stars, l_max=l_max, r_max=u.Q(18.0, "kpc"))
    error = np.abs(u.ustrip("", far.potential(points, t) / exact - 1))
    ax.plot(x, error, label=f"l_max = {l_max}")
ax.axvline(18.0, color="0.6", ls="--")
ax.set_yscale("log")
ax.set_ylim(1e-10, 10)
ax.set_xlabel("x [kpc]")
ax.set_ylabel("relative error of the potential")
ax.legend(frameon=False)
buffer = io.StringIO()
fig.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
plt.close(fig)
```

So we use the far field only for orbits that stay outside 18 kpc.

## Orbits in the far field

We put the far field in place of the stars, and make a second galaxy with only
the monopole:

```pycon
>>> galaxy_far = gp.CompositePotential(halo=halo, stars=far)
>>> galaxy_mono = gp.CompositePotential(halo=halo, stars=mono)
```

A star starts 25 kpc out on the long axis and 3 kpc above the plane. We
integrate its orbit for 2 Gyr in each of the three galaxies:

```pycon
>>> ts = u.Q(jnp.linspace(0.0, 2000.0, 1001), "Myr")
>>> w0 = gc.PhaseSpacePosition(
...     q=u.Q([25.0, 0, 3], "kpc"), p=u.Q([0, 0.17, 0.03], "kpc/Myr")
... )
>>> orbits = {
...     name: gd.evaluate_orbit(pot, w0.w(units=pot.units), t=ts)
...     for name, pot in [
...         ("full", galaxy),
...         ("far field", galaxy_far),
...         ("monopole", galaxy_mono),
...     ]
... }
>>> q = {name: convert(orbit.q, u.Q).ustrip("kpc") for name, orbit in orbits.items()}
```

The star stays between 25 and 32 kpc from the centre, outside `r_max`:

```pycon
>>> r = jnp.linalg.norm(q["full"], axis=-1)
>>> bool(r.min() > 25), bool(r.max() < 32)
(True, True)
```

After 2 Gyr the orbit in the far field is within 10 pc of the full orbit. In the
monopole galaxy the star has drifted by more than 1 kpc:

```pycon
>>> def drift(name):
...     return float(jnp.linalg.norm(q[name][-1] - q["full"][-1]))
...
>>> bool(drift("far field") < 0.01), bool(drift("monopole") > 1.0)
(True, True)
```

The left panel shows the orbit seen from above, with `r_max` as the dashed
circle. The right panel shows how far the far-field and monopole orbits are from
the full one over time:

```python exec="on" html="on" session="orbits-with-a-far-field"
import jax.numpy as jnp
from plum import convert

import galax.coordinates as gc
import galax.dynamics as gd

halo = gp.NFWPotential(m=u.Q(3e11, "Msun"), r_s=u.Q(15.0, "kpc"), units="galactic")
far = gp.ops.FarField(stars, l_max=4, r_max=u.Q(18.0, "kpc"))
mono = gp.ops.FarField(stars, l_max=0, r_max=u.Q(18.0, "kpc"))
galaxies = {
    "full": gp.CompositePotential(halo=halo, stars=stars),
    "far field": gp.CompositePotential(halo=halo, stars=far),
    "monopole": gp.CompositePotential(halo=halo, stars=mono),
}
ts = u.Q(jnp.linspace(0.0, 2000.0, 1001), "Myr")
w0 = gc.PhaseSpacePosition(
    q=u.Q([25.0, 0, 3], "kpc"), p=u.Q([0, 0.17, 0.03], "kpc/Myr")
)
q = {}
for name, pot in galaxies.items():
    orbit = gd.evaluate_orbit(pot, w0.w(units=pot.units), t=ts)
    q[name] = np.asarray(convert(orbit.q, u.Q).ustrip("kpc"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
ax1.plot(q["full"][:, 0], q["full"][:, 1], lw=0.8)
ax1.add_patch(plt.Circle((0, 0), 18.0, fill=False, color="0.6", ls="--"))
ax1.plot(0, 0, "k.")
ax1.set_aspect("equal")
ax1.set_xlabel("x [kpc]")
ax1.set_ylabel("y [kpc]")
time = u.ustrip("Gyr", ts)
for name in ["far field", "monopole"]:
    ax2.plot(time, np.linalg.norm(q[name] - q["full"], axis=-1), label=name)
ax2.set_yscale("log")
ax2.set_xlabel("t [Gyr]")
ax2.set_ylabel("distance from the full orbit [kpc]")
ax2.legend(frameon=False)
buffer = io.StringIO()
fig.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
plt.close(fig)
```

The monopole misses the stars' quadrupole, which pulls the star harder when it
is near the long axis. Degree 4 keeps it, and the far-field orbit stays on the
full one.

## The same far field from particles

A simulation gives a galaxy as particles, not as a density. `FarField` builds
the far field of point masses with
[`from_particles`][galax.potential.ops.FarField.from_particles]. We draw 20 000
stars of equal mass from the same Gaussian:

```pycon
>>> rng = np.random.default_rng(42)
>>> pos = rng.normal(size=(20_000, 3)) * np.array([3.0, 1.8, 0.9])
>>> m = u.Q(np.full(20_000, 3e10 / 20_000), "Msun")
```

=== "Arrays"

    ```pycon
    >>> far_p = gp.ops.FarField.from_particles(jnp.asarray(pos), m, l_max=4, units="galactic")
    ```

=== "Quantities"

    ```pycon
    >>> far_p = gp.ops.FarField.from_particles(u.Q(pos, "kpc"), m, l_max=4, units="galactic")
    ```

=== "Coordinates"

    ```pycon
    >>> far_p = gp.ops.FarField.from_particles(
    ...     cx.CartesianPos3D.from_(u.Q(pos, "kpc")), m, l_max=4, units="galactic"
    ... )
    ```

At 25 kpc it matches the stars' potential to within $10^{-3}$:

```pycon
>>> bool(abs(far_p.potential(x, t) / stars.potential(x, t) - 1) < 1e-3)
True
```

That is less close than the far field from the density, because a sample of 20
000 stars is noisy. At 25 kpc the quadrupole is about 1% of the potential, the
monopole's error above. The sample's quadrupole differs from the density's by a
few percent of itself, so the far field from the particles is off by a few times
$10^{-4}$. More particles bring that down as $1 / \sqrt{N}$.
