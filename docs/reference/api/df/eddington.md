---
description:
  The distribution function of a spherical tracer with a given density and
  anisotropy, in galax.df.eddington.
---

# Eddington inversion

`galax.df.eddington` finds the distribution function of a tracer from its
density, its velocity anisotropy and a spherical potential. The result is a
[`SphericalDF`](SphericalDF.md), a table for the functions of
[`galax.df`](index.md). The anisotropy is a number, or `Constant`,
`OsipkovMerritt` or `Cuddeford` from [`galax.df.anisotropy`](anisotropy.md),
with a central value from $-1/2$ to below 1.

| Name                                              | Description                                                     |
| ------------------------------------------------- | --------------------------------------------------------------- |
| [`invert`](eddington/invert.md)                   | The distribution function of a tracer in a spherical potential. |
| [`check_potential`](eddington/check_potential.md) | Raise an error if a DF was made for another potential.          |

The function $f_Q(Q)$ of a Hernquist tracer in a Hernquist halo for three
anisotropies, each divided by its value at the largest $Q$ shown. $Q$ is the
binding energy per unit mass, less $L^2 / (2 r_a^2)$ for the Osipkov-Merritt
model:

```python exec="on" html="on" session="reference-df-eddington"
import jax

# The inversion needs 64-bit floats.
with jax.enable_x64(True):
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
    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for label, beta in [
        (r"$\beta = 0$", 0.0),
        (r"$\beta = -0.5$", -0.5),
        (
            r"Osipkov-Merritt, $r_a = 2$ kpc",
            gdf.anisotropy.OsipkovMerritt(u.Q(2, "kpc")),
        ),
    ]:
        df = gdf.eddington.invert(
            pot,
            u.Q(0.0, "Gyr"),
            density=tracer,
            beta=beta,
            r_min=u.Q(0.1, "kpc"),
            r_max=u.Q(1e3, "kpc"),
        )
        ax.plot(
            u.Q(df.psi, "kpc2 / Myr2").ustrip("km2 / s2"), df.f / df.f[0], label=label
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$Q$ [km$^2$/s$^2$]")
    ax.set_ylabel(r"$f_Q$, scaled")
    ax.legend(frameon=False)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
    plt.close(fig)
```
