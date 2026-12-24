---
description:
  How some parameters of two of galax's Milky Way models were fit to
  measurements of the mass the Galaxy encloses within a radius and of its
  circular velocity.
---

# How the Milky Way models were fit

`galax.potential.MilkyWayPotential` and `galax.potential.MilkyWayPotential2022`
are two of the Milky Way models in `galax`. Each is the sum of four components:
a nucleus, a bulge, a disk and a dark-matter halo. Some of their parameters were
fixed, and the rest were fit to published measurements of the mass the Galaxy
encloses within a radius and, for `galax.potential.MilkyWayPotential2022`, of
the circular velocity in the Galaxy's disk. This page redoes both fits and
compares the results with the parameters the models use.

The examples turn on 64-bit floats, which [Precision](precision.md) explains:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import numpy as np
>>> import unxt as u
>>> import coordinax as cx
>>> import galax.potential as gp
>>> from scipy.optimize import least_squares
```

## The measurements

The file
[`MW_mass_enclosed.csv`](https://github.com/GalacticDynamics/galax/blob/main/docs/explanation/data/MW_mass_enclosed.csv)
holds 16 measurements of the enclosed mass, from 10 pc to 200 kpc. Thirteen of
them come from the list that
[Küpper et al. (2015)](https://doi.org/10.1088/0004-637X/803/2/80) collect in
their section 4.1.1, their own estimate among them. Each row gives a radius in
kpc, the mass inside it in $M_\odot$, the lower and upper errors of that mass,
and the paper it comes from, with its DOI. The papers are listed at the
[end of this page](#data-sources).

The models were fit to an earlier copy of this list. In that copy, nine rows
have their lower and upper errors swapped, and several errors, radii and masses
differ from what the papers give. Its row of Koposov et al. (2010) holds the
mass for the circular velocity they adopted as a prior, 229 km/s, in place of
their result, 224 km/s. The file here takes every value from its paper, so the
fits on this page come out a little different from the original ones. The
examples read the file from the `docs/explanation/data` folder of the `galax`
repository, so they run from the root of a clone.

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

Some of the errors are far from symmetric. At 50 kpc, Wilkinson & Evans (1999)
give $5.4 \times 10^{11}\,M_\odot$ with an upper error of 4 percent and a lower
error of 67 percent. The fits take the larger of the two errors for each point
and treat it as the standard deviation of a Gaussian:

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
evaluate the formula in the plane of the disk, along the $x$ axis. Here is the
mass inside 8 kpc in `galax.potential.MilkyWayPotential`:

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
    ...     mw, cx.CartesianPos3D.from_([8.0, 0.0, 0.0], "kpc"), u.Q(0.0, "Myr")
    ... ).ustrip("Msun")
    >>> print(f"{m8:.3g}")
    9.99e+10
    ```

For a fit we need the mass at every measured radius. The positions go in as one
array with a row for each radius:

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
([1996](https://doi.org/10.1086/177173)) halo. The bulge and disk are fixed: the
bulge has a mass of $5 \times 10^9\,M_\odot$ and a scale radius of 1 kpc, and
the disk has a mass of $6.8 \times 10^{10}\,M_\odot$ and the Miyamoto-Nagai
parameters $a = 3$ kpc and $b = 280$ pc. The disk follows the model of
[Bovy (2015)](https://doi.org/10.1088/0067-0049/216/2/29). The fit varies the
halo's mass scale $m$ and scale radius, and the nucleus's mass and scale radius.
[Orbits in an NFW halo](../tutorials/orbits-in-an-nfw-halo.md) explains why an
NFW halo has a mass scale in place of a total mass.

The fit works with the logarithms of these four parameters, so that the
parameters stay positive. Passing a component a dict, as in `halo={...}`,
changes the parameters the dict names and keeps the rest of the model at its
defaults:

```pycon
>>> def model_mw(log_p):
...     m_halo, rs_halo, m_nucleus, rs_nucleus = jnp.exp(log_p)
...     return gp.MilkyWayPotential(
...         halo={"m": u.Q(m_halo, "Msun"), "r_s": u.Q(rs_halo, "kpc")},
...         nucleus={"m_tot": u.Q(m_nucleus, "Msun"), "r_s": u.Q(rs_nucleus, "pc")},
...     )
...
```

The fit minimizes the sum of the squared residuals, each the difference between
the trial model's enclosed mass and a measurement, divided by the measurement's
error. We use `scipy.optimize.least_squares` for this. JAX differentiates the
residuals, so `jax.jacfwd` gives the optimizer their exact derivatives with
respect to the parameters. The starting guess is a halo with
$m = 6 \times 10^{11}\,M_\odot$ and a 20 kpc scale radius and a nucleus of
$2 \times 10^9\,M_\odot$ with a 100 pc scale radius.

```pycon
>>> def residuals_mw(log_p):
...     return (enclosed_mass(model_mw(log_p), r) - m_enc) / err
...
>>> x0 = np.log([6e11, 20.0, 2e9, 100.0])
>>> fit_mw = least_squares(residuals_mw, x0, jac=jax.jacfwd(residuals_mw), method="lm")
>>> fit_mw.success
True
```

The fitted values are close to the ones `galax.potential.MilkyWayPotential`
uses:

```pycon
>>> names = [
...     "halo m [Msun]",
...     "halo r_s [kpc]",
...     "nucleus m_tot [Msun]",
...     "nucleus r_s [pc]",
... ]
>>> used = [
...     mw["halo"].m.value.ustrip("Msun"),
...     mw["halo"].r_s.value.ustrip("kpc"),
...     mw["nucleus"].m_tot.value.ustrip("Msun"),
...     mw["nucleus"].r_s.value.ustrip("pc"),
... ]
>>> for name, fitted, value in zip(names, np.exp(fit_mw.x), used):
...     print(f"{name:20} fit {fitted:.3g}   model {value:.3g}")
...
halo m [Msun]        fit 5.49e+11   model 5.4e+11
halo r_s [kpc]       fit 15.9   model 15.6
nucleus m_tot [Msun] fit 1.7e+09   model 1.71e+09
nucleus r_s [pc]     fit 65.5   model 70
```

The halo's $m$ and scale radius and the nucleus mass agree to within 2 percent.
The model's nucleus scale radius, 70 pc, is 7 percent larger than the fit's. The
gap is not due to the corrected data: with the earlier copy, the fit gives a
nucleus scale radius of 66 pc.

<!-- skip: start -->

```pycon
>>> import matplotlib.pyplot as plt
>>> fig, ax = plt.subplots()
>>> _ = ax.errorbar(r, m_enc, yerr=(err_lo, err_hi), fmt="o", color="k")
>>> r_grid = np.logspace(-3, 2.6, 256)
>>> _ = ax.loglog(r_grid, enclosed_mass(model_mw(fit_mw.x), r_grid), label="fit")
>>> _ = ax.loglog(r_grid, enclosed_mass(mw, r_grid), ls="--", label="MilkyWayPotential")
>>> _ = ax.legend()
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

    def model_mw(log_p):
        m_halo, rs_halo, m_nucleus, rs_nucleus = jnp.exp(log_p)
        return gp.MilkyWayPotential(
            halo={"m": u.Q(m_halo, "Msun"), "r_s": u.Q(rs_halo, "kpc")},
            nucleus={"m_tot": u.Q(m_nucleus, "Msun"), "r_s": u.Q(rs_nucleus, "pc")},
        )

    def residuals_mw(log_p):
        return (enclosed_mass(model_mw(log_p), r) - m_enc) / err

    fit_mw = least_squares(
        residuals_mw,
        np.log([6e11, 20.0, 2e9, 100.0]),
        jac=jax.jacfwd(residuals_mw),
        method="lm",
    )

    r_grid = np.logspace(-3, 2.6, 256)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.errorbar(
        r, m_enc, yerr=(err_lo, err_hi), fmt="o", ms=3, color="k", label="measured"
    )
    ax.loglog(r_grid, enclosed_mass(model_mw(fit_mw.x), r_grid), label="fit")
    ax.loglog(
        r_grid,
        enclosed_mass(gp.MilkyWayPotential(), r_grid),
        ls="--",
        label="MilkyWayPotential",
    )
    ax.set(
        xlim=(1e-3, 10**2.6),
        ylim=(7e6, 10**12.5),
        xlabel="$r$ [kpc]",
        ylabel=r"$M(<r)$ [$M_\odot$]",
    )
    ax.legend()

    buffer = StringIO()
    fig.savefig(buffer, format="svg")
    plt.close(fig)
    print(buffer.getvalue())
```

The enclosed masses of the fit and the model differ by less than 14 percent at
every radius in the figure, and by less than 1 percent beyond 1 kpc.

## Fitting `MilkyWayPotential2022`

[Eilers et al. (2019)](https://doi.org/10.3847/1538-4357/aaf648) measured the
circular velocity in the Galaxy's disk from 5 to 25 kpc, using red giant stars
observed by APOGEE. The file
[`Eilers2019-circ-velocity.txt`](https://github.com/GalacticDynamics/galax/blob/main/docs/explanation/data/Eilers2019-circ-velocity.txt)
holds their curve: radius in kpc, circular velocity in km/s, and its lower and
upper errors.

The fit for `galax.potential.MilkyWayPotential2022` replaces the three older
measurements between 8.1 and 8.4 kpc with the points of this curve inside 15
kpc. Each circular velocity $v_c$ at a radius $r$ becomes an enclosed mass
$M(<r) = v_c^2 r / G$, with an error of 5 percent:

```pycon
>>> R_e, vc_e, vc_lo, vc_hi = np.loadtxt(
...     "docs/explanation/data/Eilers2019-circ-velocity.txt", unpack=True
... )
>>> inner = R_e < 15
>>> G = mw.constants["G"]
>>> m_e = (u.Q(vc_e[inner], "km/s") ** 2 * u.Q(R_e[inner], "kpc") / G).ustrip("Msun")
>>> keep = (r < 8) | (r > 9)
>>> r_mw22 = np.concat([r[keep], R_e[inner]])
>>> m_mw22 = np.concat([m_enc[keep], m_e])
>>> err_mw22 = np.concat([err[keep], 0.05 * m_e])
>>> len(r_mw22)
33
```

The bulge is the same as in `galax.potential.MilkyWayPotential`. The disk is now
[`galax.potential.MN3Sech2Potential`][galax.potential.mn3sech2.MN3Sech2Potential],
a sum of three Miyamoto-Nagai disks that together approximate a disk whose
density falls exponentially in radius and as $\operatorname{sech}^2$ in height
([Smith et al. 2015](https://doi.org/10.1093/mnras/stv228)). Its scale length,
2.6 kpc, is fixed to the value in the review of
[Bland-Hawthorn & Gerhard (2016)](https://doi.org/10.1146/annurev-astro-081915-023441).
Its scale height is their 300 pc as well, but they give that number for an
exponential vertical profile, and the model uses it as the scale height of its
$\operatorname{sech}^2$ profile. That makes the model's disk thinner than the
one they describe. The fit varies the disk's `m_tot`, the mass of the
exponential disk that the three Miyamoto-Nagai disks approximate, as well as the
halo and the nucleus:

```pycon
>>> mw22 = gp.MilkyWayPotential2022()
>>> def model_mw22(log_p):
...     m_halo, rs_halo, m_nucleus, rs_nucleus, m_disk = jnp.exp(log_p)
...     return gp.MilkyWayPotential2022(
...         disk={"m_tot": u.Q(m_disk, "Msun")},
...         halo={"m": u.Q(m_halo, "Msun"), "r_s": u.Q(rs_halo, "kpc")},
...         nucleus={"m_tot": u.Q(m_nucleus, "Msun"), "r_s": u.Q(rs_nucleus, "pc")},
...     )
...
>>> def residuals_mw22(log_p):
...     return (enclosed_mass(model_mw22(log_p), r_mw22) - m_mw22) / err_mw22
...
>>> x0 = np.log([6e11, 20.0, 2e9, 100.0, 4e10])
>>> fit_mw22 = least_squares(
...     residuals_mw22, x0, jac=jax.jacfwd(residuals_mw22), method="lm"
... )
>>> fit_mw22.success
True
```

Every fitted value is within 1 percent of the one
`galax.potential.MilkyWayPotential2022` uses:

```pycon
>>> names.append("disk m_tot [Msun]")
>>> used = [
...     mw22["halo"].m.value.ustrip("Msun"),
...     mw22["halo"].r_s.value.ustrip("kpc"),
...     mw22["nucleus"].m_tot.value.ustrip("Msun"),
...     mw22["nucleus"].r_s.value.ustrip("pc"),
...     mw22["disk"].m_tot.value.ustrip("Msun"),
... ]
>>> for name, fitted, value in zip(names, np.exp(fit_mw22.x), used):
...     print(f"{name:20} fit {fitted:.3g}   model {value:.3g}")
...
halo m [Msun]        fit 5.56e+11   model 5.54e+11
halo r_s [kpc]       fit 15.7   model 15.6
nucleus m_tot [Msun] fit 1.82e+09   model 1.81e+09
nucleus r_s [pc]     fit 69.3   model 68.9
disk m_tot [Msun]    fit 4.79e+10   model 4.77e+10
```

## The circular velocity

The figure below compares the circular velocity of the two models in the plane
of the disk with the whole curve of Eilers et al. Inside 15 kpc, the circular
velocity of `galax.potential.MilkyWayPotential2022` is within 3 km/s of every
measurement. That of `galax.potential.MilkyWayPotential` is higher than every
measurement there, by up to 8 km/s. Only the fit for
`galax.potential.MilkyWayPotential2022` uses the curve, and only inside 15 kpc.
Beyond 18 kpc both models lie above all but one of the curve's points.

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
>>> _ = ax.legend()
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
    ax.set(xlabel="$r$ [kpc]", ylabel="$v_c$ [km/s]")
    ax.legend(loc=(0.3, 0.03))

    buffer = StringIO()
    fig.savefig(buffer, format="svg")
    plt.close(fig)
    print(buffer.getvalue())
```

## What the fits assume

The fits are simple, and four of their choices matter for how far to trust the
models:

- The enclosed mass of each model comes from the spherical formula, evaluated in
  the plane of the disk, though the disk is not spherical.
- Each measurement has a Gaussian error equal to the larger of its two errors,
  or 5 percent for the points of Eilers et al., and the measurements are treated
  as independent.
- Some measurements are not enclosed masses with Gaussian errors. The innermost
  counts only stars, and the one at 0.12 kpc only the stars of the nuclear
  stellar disk. The one at 18.8 kpc is the mass of a sphere that would give the
  acceleration at the globular cluster Palomar 5, which Küpper et al. infer from
  a fit to the cluster's tidal stream. Palomar 5 lies well above the Galaxy's
  disk. The one at 150 kpc is a range, and the one at 200 kpc is a lower limit.
  Four other errors are not standard deviations either: two come from the
  largest and smallest total mass the authors allow, one is a 90 percent
  interval and one is a range set by systematic errors. The paper behind the one
  at 0.12 kpc does not say what confidence its error is. The fits treat all of
  them like the others.
- The fit for `galax.potential.MilkyWayPotential` varies the halo and the
  nucleus, and the fit for `galax.potential.MilkyWayPotential2022` varies the
  disk's `m_tot` as well. The bulge and the shape of the disk are fixed, and so
  is the disk mass of `galax.potential.MilkyWayPotential`.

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
