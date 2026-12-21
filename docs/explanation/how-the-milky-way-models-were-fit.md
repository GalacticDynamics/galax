---
description:
  How the parameters of galax's two Milky Way models were fit to measurements of
  the mass the Galaxy encloses within a radius.
---

# How the Milky Way models were fit

`galax` has two models of the Milky Way, `galax.potential.MilkyWayPotential` and
`galax.potential.MilkyWayPotential2022`. Each is the sum of four parts: a
nucleus, a bulge, a disk and a dark-matter halo. Some of their parameters were
fixed from earlier work, and the rest were fit to published measurements of the
mass the Galaxy encloses within a radius. This page redoes both fits and
compares the results with the parameters the models use.

The examples turn on 64-bit floats, which [Precision](precision.md) explains:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import numpy as np
>>> import unxt as u
>>> import coordinax as cx
>>> import galax.coordinates as gc
>>> import galax.potential as gp
>>> from scipy.optimize import least_squares
```

## The measurements

The file
[`MW_mass_enclosed.csv`](https://github.com/GalacticDynamics/galax/blob/main/docs/explanation/data/MW_mass_enclosed.csv)
holds 16 measurements of the enclosed mass, from 10 pc to 200 kpc. They are the
list compiled by
[Küpper et al. (2015)](https://doi.org/10.1088/0004-637X/803/2/80), section
4.1.1. Each row gives a radius in kpc, the mass inside it in $M_\odot$, the
lower and upper errors of that mass, and the paper it comes from, with its DOI.
The papers are listed at the [end of this page](#data-sources).

The models were fit to an earlier copy of this list. In that copy, nine rows
have their lower and upper errors swapped, several lower errors are smaller than
the papers give, and the row of Koposov et al. (2010) holds the circular
velocity they assumed as a prior instead of the one they measured. The file here
takes every value from its paper, so the fits on this page come out a little
different from the original ones. The examples read the file from the
`docs/explanation/data` folder of the `galax` repository, so they run from the
root of a clone.

```pycon
>>> r, m_enc, err_lo, err_hi = np.loadtxt(
...     "docs/explanation/data/MW_mass_enclosed.csv",
...     delimiter=",",
...     usecols=(0, 1, 2, 3),
...     unpack=True,
... )
>>> r.min(), r.max()
(np.float64(0.01), np.float64(200.0))
```

The errors are not quite symmetric. The fits take the larger of the two for each
point and treat it as the standard deviation of a Gaussian:

```pycon
>>> err = np.maximum(err_lo, err_hi)
```

## The mass a model encloses

A model gives a potential $\Phi$, not an enclosed mass. For a spherical mass
distribution the enclosed mass follows from the slope of the potential,

$$
M(<r) = \frac{r^2}{G} \left| \frac{d\Phi}{dr} \right| ,
$$

and `galax.potential.spherical_mass_enclosed` evaluates this at a position. The
disk is not spherical, so for it the formula gives an estimate. The fits
evaluate it in the plane of the disk, along the $x$ axis. Here is the mass
inside 8 kpc in `galax.potential.MilkyWayPotential`:

=== "Arrays"

    Plain arrays are read in the model's units, here kpc and Myr, and the mass
    comes back in $M_\odot$:

    ```pycon
    >>> mw = gp.MilkyWayPotential()
    >>> m8 = gp.spherical_mass_enclosed(mw, jnp.array([8.0, 0.0, 0.0]), 0.0)
    >>> print(f"{m8:.3g}")
    9.99e+10
    ```

=== "Quantities"

    ```pycon
    >>> mw = gp.MilkyWayPotential()
    >>> m8 = gp.spherical_mass_enclosed(
    ...     mw, u.Q([8.0, 0.0, 0.0], "kpc"), u.Q(0.0, "Myr")
    ... ).ustrip("Msun")
    >>> print(f"{m8:.3g}")
    9.99e+10
    ```

=== "Coordinates"

    ```pycon
    >>> mw = gp.MilkyWayPotential()
    >>> m8 = gp.spherical_mass_enclosed(
    ...     mw, cx.vecs.CartesianPos3D.from_([8.0, 0.0, 0.0], "kpc"), u.Q(0.0, "Myr")
    ... ).ustrip("Msun")
    >>> print(f"{m8:.3g}")
    9.99e+10
    ```

For a fit we need the mass at every measured radius. The positions go in as one
array of shape `(16, 3)`:

```pycon
>>> def enclosed_mass(pot, r):
...     xyz = jnp.zeros((len(r), 3)).at[:, 0].set(r)
...     return gp.spherical_mass_enclosed(pot, xyz, 0.0)
...
```

## Fitting `MilkyWayPotential`

`galax.potential.MilkyWayPotential` has a Hernquist
([1990](https://doi.org/10.1086/168845)) bulge and nucleus, a Miyamoto-Nagai
([1975](https://doi.org/10.1093/pasj/27.4.533)) disk, and a Navarro-Frenk-White
([1997](https://doi.org/10.1086/304888)) halo. The bulge and disk are fixed: the
bulge has a mass of $5 \times 10^9\,M_\odot$ and a scale radius of 1 kpc, and
the disk has a mass of $6.8 \times 10^{10}\,M_\odot$, a scale length of 3 kpc
and a scale height of 280 pc. The disk follows the model of
[Bovy (2015)](https://doi.org/10.1088/0067-0049/216/2/29). The fit varies the
mass and scale radius of the halo and of the nucleus.

The fit works with the logarithms of these four parameters, so that they stay
positive and of similar size. Passing a dict to
`galax.potential.MilkyWayPotential` builds the model with those parameters of a
part changed and the rest at their defaults:

```pycon
>>> def model_2017(log_p):
...     m_halo, rs_halo, m_nucleus, rs_nucleus = jnp.exp(log_p)
...     return gp.MilkyWayPotential(
...         halo={"m": u.Q(m_halo, "Msun"), "r_s": u.Q(rs_halo, "kpc")},
...         nucleus={"m_tot": u.Q(m_nucleus, "Msun"), "r_s": u.Q(rs_nucleus, "pc")},
...     )
...
```

The fit minimizes the sum of the squared residuals, each the difference between
the model and a measurement divided by its error. We use
`scipy.optimize.least_squares` for this. JAX differentiates the residuals, so
`jax.jacfwd` gives the optimizer their exact derivatives with respect to the
parameters. The starting guess is a halo of $6 \times 10^{11}\,M_\odot$ with a
20 kpc scale radius and a nucleus of $2 \times 10^9\,M_\odot$ with a 100 pc
scale radius.

```pycon
>>> def residuals_2017(log_p):
...     return (enclosed_mass(model_2017(log_p), r) - m_enc) / err
...
>>> x0 = np.log([6e11, 20.0, 2e9, 100.0])
>>> fit_2017 = least_squares(
...     residuals_2017, x0, jac=jax.jacfwd(residuals_2017), method="lm"
... )
>>> fit_2017.success
True
```

The fitted values are close to the ones `galax.potential.MilkyWayPotential`
uses:

```pycon
>>> names = ["halo m [Msun]", "halo r_s [kpc]", "nucleus m [Msun]", "nucleus r_s [pc]"]
>>> used = [
...     mw["halo"].m.value.ustrip("Msun"),
...     mw["halo"].r_s.value.ustrip("kpc"),
...     mw["nucleus"].m_tot.value.ustrip("Msun"),
...     mw["nucleus"].r_s.value.ustrip("pc"),
... ]
>>> for name, fitted, value in zip(names, np.exp(fit_2017.x), used):
...     print(f"{name:17} fit {fitted:.3g}   model {value:.3g}")
...
halo m [Msun]     fit 5.49e+11   model 5.4e+11
halo r_s [kpc]    fit 15.9   model 15.6
nucleus m [Msun]  fit 1.7e+09   model 1.71e+09
nucleus r_s [pc]  fit 65.5   model 70
```

The halo and the nucleus mass agree to within 2 percent. The model's nucleus
scale radius, 70 pc, is 7 percent larger than the fit's.

<!-- skip: start -->

```pycon
>>> import matplotlib.pyplot as plt
>>> fig, ax = plt.subplots()
>>> _ = ax.errorbar(r, m_enc, yerr=(err_lo, err_hi), fmt="o", color="k")
>>> r_grid = np.logspace(-3, 3, 256)
>>> _ = ax.loglog(r_grid, enclosed_mass(model_2017(fit_2017.x), r_grid), label="fit")
>>> _ = ax.loglog(r_grid, enclosed_mass(mw, r_grid), ls="--", label="MilkyWayPotential")
```

<!-- skip: end -->

```python exec="on" html="on" session="milky-way-fit"
from io import StringIO

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import unxt as u
from scipy.optimize import least_squares

import galax.potential as gp

matplotlib.use("agg")

with jax.enable_x64(True):
    r, m_enc, err_lo, err_hi = np.loadtxt(
        "docs/explanation/data/MW_mass_enclosed.csv",
        delimiter=",",
        usecols=(0, 1, 2, 3),
        unpack=True,
    )
    err = np.maximum(err_lo, err_hi)

    def enclosed_mass(pot, r):
        xyz = jnp.zeros((len(r), 3)).at[:, 0].set(r)
        return gp.spherical_mass_enclosed(pot, xyz, 0.0)

    def model_2017(log_p):
        m_halo, rs_halo, m_nucleus, rs_nucleus = jnp.exp(log_p)
        return gp.MilkyWayPotential(
            halo={"m": u.Q(m_halo, "Msun"), "r_s": u.Q(rs_halo, "kpc")},
            nucleus={"m_tot": u.Q(m_nucleus, "Msun"), "r_s": u.Q(rs_nucleus, "pc")},
        )

    def residuals_2017(log_p):
        return (enclosed_mass(model_2017(log_p), r) - m_enc) / err

    fit_2017 = least_squares(
        residuals_2017,
        np.log([6e11, 20.0, 2e9, 100.0]),
        jac=jax.jacfwd(residuals_2017),
        method="lm",
    )

    r_grid = np.logspace(-3, 3, 256)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.errorbar(
        r, m_enc, yerr=(err_lo, err_hi), fmt="o", ms=3, color="k", label="measured"
    )
    ax.loglog(r_grid, enclosed_mass(model_2017(fit_2017.x), r_grid), label="fit")
    ax.loglog(
        r_grid,
        enclosed_mass(gp.MilkyWayPotential(), r_grid),
        ls="--",
        label="MilkyWayPotential",
    )
    ax.set(
        xlim=(1e-3, 10**2.6),
        ylim=(7e6, 10**12.25),
        xlabel="$r$ [kpc]",
        ylabel=r"$M(<r)$ [$M_\odot$]",
    )
    ax.legend()

    buffer = StringIO()
    fig.savefig(buffer, format="svg")
    plt.close(fig)
    print(buffer.getvalue())
```

The fit and the model are close at every radius.

## Fitting `MilkyWayPotential2022`

[Eilers et al. (2019)](https://doi.org/10.3847/1538-4357/aaf648) measured the
circular velocity of the disk from 5 to 25 kpc, using red giant stars observed
by APOGEE. The file
[`Eilers2019-circ-velocity.txt`](https://github.com/GalacticDynamics/galax/blob/main/docs/explanation/data/Eilers2019-circ-velocity.txt)
holds their curve: radius in kpc, circular velocity in km/s, and its lower and
upper errors.

The fit for `galax.potential.MilkyWayPotential2022` replaces the three older
measurements between 8.1 and 8.4 kpc with the points of this curve inside 15
kpc. Each circular velocity $v_c$ at a radius $R$ becomes an enclosed mass
$M = v_c^2 R / G$, with an error of 5 percent:

```pycon
>>> R_e, vc_e, vc_lo, vc_hi = np.loadtxt(
...     "docs/explanation/data/Eilers2019-circ-velocity.txt", unpack=True
... )
>>> inner = R_e < 15
>>> G = mw.constants["G"]
>>> m_e = (u.Q(vc_e[inner], "km/s") ** 2 * u.Q(R_e[inner], "kpc") / G).ustrip("Msun")
>>> keep = (r < 8) | (r > 9)
>>> r_22 = np.concat([r[keep], R_e[inner]])
>>> m_22 = np.concat([m_enc[keep], m_e])
>>> err_22 = np.concat([err[keep], 0.05 * m_e])
>>> len(r_22)
33
```

The bulge is the same as before. The disk is now a sum of three Miyamoto-Nagai
disks that together approximate a disk whose density falls exponentially in
radius and height ([Smith et al. 2015](https://doi.org/10.1093/mnras/stv228)),
`galax.potential.MN3ExponentialPotential`. Its scale length, 2.6 kpc, and scale
height, 300 pc, are fixed to the values in the review of
[Bland-Hawthorn & Gerhard (2016)](https://doi.org/10.1146/annurev-astro-081915-023441).
The fit varies the disk mass as well as the halo and the nucleus:

```pycon
>>> mw22 = gp.MilkyWayPotential2022()
>>> def model_2022(log_p):
...     m_halo, rs_halo, m_nucleus, rs_nucleus, m_disk = jnp.exp(log_p)
...     return gp.CompositePotential(
...         disk=gp.MN3ExponentialPotential(
...             m_tot=u.Q(m_disk, "Msun"),
...             h_R=u.Q(2.6, "kpc"),
...             h_z=u.Q(0.3, "kpc"),
...             positive_density=True,
...             units="galactic",
...         ),
...         halo=gp.NFWPotential(
...             m=u.Q(m_halo, "Msun"), r_s=u.Q(rs_halo, "kpc"), units="galactic"
...         ),
...         bulge=mw22["bulge"],
...         nucleus=gp.HernquistPotential(
...             m_tot=u.Q(m_nucleus, "Msun"), r_s=u.Q(rs_nucleus, "pc"), units="galactic"
...         ),
...     )
...
>>> def residuals_2022(log_p):
...     return (enclosed_mass(model_2022(log_p), r_22) - m_22) / err_22
...
>>> x0 = np.log([6e11, 20.0, 2e9, 100.0, 4e10])
>>> fit_2022 = least_squares(
...     residuals_2022, x0, jac=jax.jacfwd(residuals_2022), method="lm"
... )
>>> fit_2022.success
True
```

This time the fitted values differ from the model's by up to 6 percent:

```pycon
>>> names.append("disk m [Msun]")
>>> used = [
...     mw22["halo"].m.value.ustrip("Msun"),
...     mw22["halo"].r_s.value.ustrip("kpc"),
...     mw22["nucleus"].m_tot.value.ustrip("Msun"),
...     mw22["nucleus"].r_s.value.ustrip("pc"),
...     mw22["disk"].m_tot.value.ustrip("Msun"),
... ]
>>> for name, fitted, value in zip(names, np.exp(fit_2022.x), used):
...     print(f"{name:17} fit {fitted:.3g}   model {value:.3g}")
...
halo m [Msun]     fit 5.69e+11   model 5.54e+11
halo r_s [kpc]    fit 16.3   model 15.6
nucleus m [Msun]  fit 1.84e+09   model 1.81e+09
nucleus r_s [pc]  fit 69.8   model 68.9
disk m [Msun]     fit 5.05e+10   model 4.77e+10
```

The parameters of `galax.potential.MilkyWayPotential2022` do not come from this
fit. They belong to the Milky Way model used by
[Hunt et al. (2022)](https://doi.org/10.1093/mnrasl/slac082),
[Darragh-Ford et al. (2023)](https://doi.org/10.3847/1538-4357/acf1fc) and
[Rix et al. (2022)](https://doi.org/10.3847/1538-4357/ac9e01), and none of those
papers lists them. Hunt et al. describe their fit in section 2. It used the same
disk scale length and height and the same compilation of enclosed masses as the
fit here. In place of the circular velocity curve, it fixed the circular
velocity at the Sun to 229 km/s from Eilers et al., and it varied the bulge as
well. The disk of `galax.potential.MilkyWayPotential2022` also differs from the
one fit here: it is `galax.potential.MN3Sech2Potential`, with a
$\operatorname{sech}^2$ vertical profile in place of an exponential one.

## The circular velocity

The circular velocity in the plane of the disk compares the two models with the
whole curve of Eilers et al. Inside 15 kpc, the circular velocity of
`galax.potential.MilkyWayPotential2022` is within 3 km/s of every measurement.
That of `galax.potential.MilkyWayPotential` is higher than every measurement
there, by up to 8 km/s. Beyond 18 kpc, where the fits use no points of the
curve, both models lie above it.

<!-- skip: start -->

```pycon
>>> R_grid = np.linspace(0.5, 30, 128)
>>> xyz = jnp.zeros((len(R_grid), 3)).at[:, 0].set(R_grid)
>>> fig, ax = plt.subplots()
>>> for pot, label in [(mw, "MilkyWayPotential"), (mw22, "MilkyWayPotential2022")]:
...     vc = pot.local_circular_velocity(u.Q(xyz, "kpc"), u.Q(0.0, "Myr"))
...     _ = ax.plot(R_grid, vc.ustrip("km/s"), label=label)
...
>>> _ = ax.errorbar(R_e, vc_e, yerr=(vc_lo, vc_hi), fmt="o", color="k")
```

<!-- skip: end -->

```python exec="on" html="on" session="milky-way-fit"
with jax.enable_x64(True):
    R_e, vc_e, vc_lo, vc_hi = np.loadtxt(
        "docs/explanation/data/Eilers2019-circ-velocity.txt", unpack=True
    )
    R_grid = np.linspace(0.5, 30, 128)
    xyz = u.Q(jnp.zeros((len(R_grid), 3)).at[:, 0].set(R_grid), "kpc")

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for pot, label, ls in [
        (gp.MilkyWayPotential(), "MilkyWayPotential", "--"),
        (gp.MilkyWayPotential2022(), "MilkyWayPotential2022", "-"),
    ]:
        vc = pot.local_circular_velocity(xyz, u.Q(0.0, "Myr"))
        ax.plot(R_grid, vc.ustrip("km/s"), ls=ls, label=label)
    ax.errorbar(
        R_e,
        vc_e,
        yerr=(vc_lo, vc_hi),
        fmt="o",
        ms=3,
        color="k",
        label="Eilers et al. (2019)",
    )
    ax.set(xlabel="$R$ [kpc]", ylabel="$v_c$ [km/s]")
    ax.legend()

    buffer = StringIO()
    fig.savefig(buffer, format="svg")
    plt.close(fig)
    print(buffer.getvalue())
```

## What the fits assume

The fits are simple, and four of their choices matter for how far to trust the
models:

- The enclosed mass of the disk comes from the spherical formula, evaluated in
  the plane of the disk.
- Each measurement has a Gaussian error equal to the larger of its two errors,
  and the measurements are treated as independent, although four of them are at
  50 kpc.
- Some measurements are not enclosed masses with Gaussian errors. The two
  innermost are the mass of the stars alone, the one at 150 kpc is a range, and
  the one at 200 kpc is a lower limit. The fits treat them like the others.
- Only the halo and nucleus, and in 2022 the disk mass, are free. The bulge, the
  disk shape and, for 2017, the disk mass are fixed.

## Data sources

The enclosed masses, in `MW_mass_enclosed.csv`, in the order of the file:

- Feldmeier et al. (2014), at 0.01 kpc:
  [doi:10.1051/0004-6361/201423777](https://doi.org/10.1051/0004-6361/201423777)
- Launhardt et al. (2002), at 0.12 kpc:
  [doi:10.1051/0004-6361:20020017](https://doi.org/10.1051/0004-6361:20020017)
- Bovy et al. (2012), at 8.1 kpc:
  [doi:10.1088/0004-637X/759/2/131](https://doi.org/10.1088/0004-637X/759/2/131)
- McMillan (2011), at 8.29 kpc:
  [doi:10.1111/j.1365-2966.2011.18564.x](https://doi.org/10.1111/j.1365-2966.2011.18564.x)
- Koposov et al. (2010), at 8.4 kpc:
  [doi:10.1088/0004-637X/712/1/260](https://doi.org/10.1088/0004-637X/712/1/260)
- Küpper et al. (2015), at 18.8 kpc:
  [doi:10.1088/0004-637X/803/2/80](https://doi.org/10.1088/0004-637X/803/2/80)
- Wilkinson & Evans (1999), at 50 kpc:
  [doi:10.1046/j.1365-8711.1999.02964.x](https://doi.org/10.1046/j.1365-8711.1999.02964.x)
- Sakamoto et al. (2003), at 50 kpc:
  [doi:10.1051/0004-6361:20021499](https://doi.org/10.1051/0004-6361:20021499)
- Smith et al. (2007), at 50 kpc:
  [doi:10.1111/j.1365-2966.2007.11964.x](https://doi.org/10.1111/j.1365-2966.2007.11964.x)
- Deason et al. (2012a), at 50 kpc:
  [doi:10.1111/j.1745-3933.2012.01283.x](https://doi.org/10.1111/j.1745-3933.2012.01283.x)
- Xue et al. (2008), at 60 kpc:
  [doi:10.1086/589500](https://doi.org/10.1086/589500)
- Gnedin et al. (2010), at 80 kpc:
  [doi:10.1088/2041-8205/720/1/L108](https://doi.org/10.1088/2041-8205/720/1/L108)
- Watkins et al. (2010), at 100 kpc:
  [doi:10.1111/j.1365-2966.2010.16708.x](https://doi.org/10.1111/j.1365-2966.2010.16708.x)
- Battaglia et al. (2005), at 120 kpc:
  [doi:10.1111/j.1365-2966.2005.09367.x](https://doi.org/10.1111/j.1365-2966.2005.09367.x)
- Deason et al. (2012b), at 150 kpc:
  [doi:10.1111/j.1365-2966.2012.21639.x](https://doi.org/10.1111/j.1365-2966.2012.21639.x)
- Bhattacharjee et al. (2014), at 200 kpc:
  [doi:10.1088/0004-637X/785/1/63](https://doi.org/10.1088/0004-637X/785/1/63)

The circular velocity curve, in `Eilers2019-circ-velocity.txt`, is table 1 of
Eilers, Hogg, Rix & Ness (2019),
[doi:10.3847/1538-4357/aaf648](https://doi.org/10.3847/1538-4357/aaf648).
