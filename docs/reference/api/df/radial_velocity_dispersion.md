---
description: The radial velocity dispersion of a spherical population.
---

# galax.df.radial_velocity_dispersion

<!-- prettier-ignore-start -->
::: galax.df.radial_velocity_dispersion
<!-- prettier-ignore-end -->

The radial velocity dispersion of a Hernquist tracer in a Hernquist halo, for
three anisotropies:

```python exec="on" html="on" session="reference-df-radial-velocity-dispersion"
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
density = gp.HernquistDensity(
    m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"), units="galactic"
)
r = u.Q(np.geomspace(0.1, 50, 100), "kpc")
fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
for label, beta in [
    (r"$\beta = 0$", 0.0),
    (r"$\beta = -0.5$", -0.5),
    (r"Osipkov-Merritt, $r_a = 2$ kpc", gdf.anisotropy.OsipkovMerritt(u.Q(2, "kpc"))),
]:
    stars = gdf.SphericalTracer(density, beta=beta)
    sigma = gdf.radial_velocity_dispersion(pot, stars, r, u.Q(0.0, "Gyr"))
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
