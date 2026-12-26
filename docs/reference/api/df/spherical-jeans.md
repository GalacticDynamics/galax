---
description:
  Velocity moments of a tracer from the spherical Jeans equation, in
  galax.df.spherical_jeans.
---

# Spherical Jeans equation

`galax.df.spherical_jeans` computes velocity moments of a tracer in a spherical
potential from the Jeans equation. The tracer's density can be the potential's
own or another density, and its velocity anisotropy is a number or a model from
[`galax.df.anisotropy`](anisotropy.md). The integrals run out to infinity by
fixed-order quadrature, so the functions jit, vmap and differentiate.

| Name                                                                                        | Description                                                          |
| ------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| [`radial_velocity_dispersion`](spherical_jeans/radial_velocity_dispersion.md)               | Radial velocity dispersion from the spherical Jeans equation.        |
| [`line_of_sight_velocity_dispersion`](spherical_jeans/line_of_sight_velocity_dispersion.md) | Line-of-sight velocity dispersion from the spherical Jeans equation. |
| [`aperture_velocity_dispersion`](spherical_jeans/aperture_velocity_dispersion.md)           | Velocity dispersion inside a circular aperture.                      |

The radial velocity dispersion of a Hernquist tracer in a Hernquist halo, for
three anisotropies:

```python exec="on" html="on" session="reference-df-spherical-jeans"
import io

import matplotlib
import numpy as np

matplotlib.use("agg")
import matplotlib.pyplot as plt

import unxt as u

import galax.df as gdf
import galax.potential as gp

pot = gp.HernquistPotential(
    m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"), units="galactic"
)
tracer = gp.HernquistDensity(
    m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"), units="galactic"
)
r = u.Q(np.geomspace(0.1, 50, 100), "kpc")
fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
for label, beta in [
    (r"$\beta = 0$", 0.0),
    (r"$\beta = -0.5$", -0.5),
    (r"Osipkov-Merritt, $r_a = 2$ kpc", gdf.anisotropy.OsipkovMerritt(u.Q(2, "kpc"))),
]:
    sigma = gdf.spherical_jeans.radial_velocity_dispersion(
        pot, r, u.Q(0.0, "Gyr"), beta=beta, density=tracer
    )
    ax.plot(u.ustrip("kpc", r), u.ustrip("km/s", sigma), label=label)
ax.set_xscale("log")
ax.set_xlabel("r [kpc]")
ax.set_ylabel(r"$\sigma_r$ [km/s]")
ax.legend(frameon=False)
buffer = io.StringIO()
fig.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
plt.close(fig)
```
