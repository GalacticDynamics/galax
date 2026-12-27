---
description:
  Load a spherical or disk basis-function expansion from EXP as a galax
  potential, with its units, snapshot times and moving centre.
---

# How to load an EXP expansion

[EXP](https://github.com/EXP-code/EXP) represents a simulated galaxy or halo as
a basis-function expansion: a set of basis functions, and a set of coefficients
at each saved time. [`load_spherical`][galax.interop.expcode.load_spherical]
reads a spherical expansion from EXP's files and
[`load_cylindrical`][galax.interop.expcode.load_cylindrical] a disk one. Each
returns a galax potential that runs in JAX, so you can integrate orbits in it,
differentiate it and use it in `jax.jit`. Most of this page loads a halo.
[Load a disk](#load-a-disk) shows what changes for a disk.

Install it with the `interop-expcode` extra. It needs `h5py`, not EXP or pyEXP:

```bash
pip install "galax[interop-expcode]"
```

## What you need

A spherical expansion is three files:

- The basis cache, the HDF5 file EXP writes when it first builds an `SLGridSph`
  basis (the `cachename` in the basis configuration).
- The model file the basis was built from (the `modelname`). The cache stores
  each basis function relative to the model's potential, so the loader needs
  both.
- The HDF5 coefficient file, from an EXP run or from pyEXP's `WriteH5Coefs`.

A disk expansion is two files, the `EmpCylSL` basis cache and the coefficient
file.

Only the current HDF5 layouts are supported. Older caches, older coefficient
files and EXP's native binary files raise an error that says so. Read older
coefficients with pyEXP and write them again with `WriteH5Coefs`, and remake an
older cache by building the basis with a current EXP or pyEXP. A newer EXP can
build a different disk basis, so compute a disk's coefficients again with the
new cache.

## Make example files

The examples below use small files written with `h5py`. They hold a Hernquist
halo with $G = M = a = 1$, a quadrupole that grows over three snapshots, and a
centre that moves along $x$. They follow EXP's layout but hold only what this
loader reads, so EXP itself would not read them. With your own EXP output, skip
to [Load the expansion](#load-the-expansion).

```pycon
>>> import pathlib, tempfile
>>> import h5py
>>> import jax.numpy as jnp
>>> import numpy as np
>>> from galax.potential.scf import phi_nl
>>> d = pathlib.Path(tempfile.mkdtemp())
>>> r = np.geomspace(1e-4, 1e4, 2000)
>>> rho, m, pot0 = 1 / (2 * np.pi * r * (1 + r) ** 3), (r / (1 + r)) ** 2, -1 / (1 + r)
>>> with (d / "model.txt").open("w") as f:
...     _ = f.write(f"{len(r)}\n")
...     np.savetxt(f, np.stack([r, rho, m, pot0], -1))
...
>>> # EXP's radial grid is uniform in xi = (r - 1) / (r + 1).
>>> lmax, nmax, numr = 2, 4, 400
>>> xi = np.linspace(-0.998, 0.998, numr)
>>> rx = (1 + xi) / (1 - xi)
>>> phi = np.asarray(phi_nl(nmax - 1, lmax, jnp.asarray(rx)))
>>> with h5py.File(d / "cache.h5", "w") as f:
...     f.attrs.update(geometry="sphere", forceID="SLGridSph", Version="1.0")
...     f.attrs.update(model="model.txt", lmax=lmax, nmax=nmax, numr=numr, cmap=1)
...     f.attrs.update(rmin=rx[0], rmax=rx[-1], rmapping=1.0)
...     for l in range(lmax + 1):  # each basis function over the model potential
...         f[f"Harmonic/{l}/ev"] = np.ones((nmax, 1))
...         f[f"Harmonic/{l}/ef"] = -phi[:, l] * (1 + rx)
...
>>> units = np.array(
...     [("G", "none", 1), ("length", "kpc", 1), ("mass", "Msun", 1e10)],
...     dtype=[("name", "S16"), ("unit", "S16"), ("value", "<f4")],
... )
>>> with h5py.File(d / "coefs.h5", "w") as f:
...     f.attrs.update(CoefficientOutputVersion="1.0", geometry="sphere", scale=1.0)
...     f.attrs.update(lmax=lmax, nmax=nmax)
...     f["Units"] = units
...     for i, (t, amp) in enumerate([(0.0, 0.0), (100.0, 0.8), (200.0, 1.0)]):
...         # One row per (l, m): (0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2).
...         c = np.zeros((6, nmax), complex)
...         c[0, 0] = 1.0  # the Hernquist halo
...         c[5, 0] = amp  # the (l, m) = (2, 2) term
...         g = f.create_group(f"snapshots/{i:08d}")
...         g.attrs.update(Time=t, Center=[[0.5 * i], [0], [0]], Rotation=np.eye(3))
...         g["coefficients"] = c
...
```

## Load the expansion

Pass the three files by keyword, here from a dictionary:

```pycon
>>> import unxt as u
>>> import galax.potential as gp
>>> from galax.interop.expcode import load_spherical
>>> files = dict(cache=d / "cache.h5", model=d / "model.txt", coefs=d / "coefs.h5")
>>> pot = load_spherical(**files)
>>> type(pot).__name__
'TranslatedPotential'
>>> type(pot.base_potential).__name__
'SphericalBasisPotential'
```

The expansion is a `galax.potential.SphericalBasisPotential`. Here the centre
moves, so it is wrapped in a
[`galax.potential.TranslatedPotential`][galax.potential.TranslatedPotential]
that follows the centre. When the centre stays at the origin you get the
`SphericalBasisPotential` itself.

## Evaluate it

The potential takes positions and times as bare arrays, as quantities, or as
`coordinax` vectors. Bare arrays are read in the potential's units, which are
the units of the EXP run (see [Set the units](#set-the-units)). They are the
fastest input, especially under `jax.jit`.

=== "Arrays"

    ```pycon
    >>> import jax
    >>> x = jnp.array([2.0, 0, 0])
    >>> pot.potential(x, 0.0).round(4)
    Array(-0.3333, dtype=float64)
    >>> jax.jit(gp.potential)(pot, x, 0.0).round(4)
    Array(-0.3333, dtype=float64)
    ```

=== "Quantities"

    ```pycon
    >>> x = u.Q([2.0, 0, 0], "kpc")
    >>> pot.potential(x, u.Q(0.0, "Myr")).uconvert("km2 / s2").round(-1)
    Q(-14340., 'km2 / s2')
    ```

=== "Coordinates"

    ```pycon
    >>> import coordinax as cx
    >>> x = cx.CartesianPos3D.from_(u.Q([2.0, 0, 0], "kpc"))
    >>> pot.potential(x, u.Q(0.0, "Myr")).uconvert("km2 / s2").round(-1)
    Q(-14340., 'km2 / s2')
    ```

At the first snapshot only the Hernquist halo is present, so the potential at
$r = 2$ is $-GM/(r + a) = -1/3$ in the run's units. The loaded potential matches
it to the accuracy of the tables in the files.

## Set the units

An EXP run's units are a length, a mass, a time or velocity scale, and the value
of $G$ in them, which is 1 unless the run set it. Without a time or velocity
scale, the time unit follows from the length, the mass and $G$. The loaders read
them from the coefficient file's `Units` dataset, which pyEXP writes when you
call `setUnits`. Use [`exp_units`][galax.interop.expcode.exp_units] to see them:

```pycon
>>> from galax.interop.expcode import exp_units
>>> usys = exp_units(d / "coefs.h5")
>>> usys["length"], usys["mass"], usys["time"]
(Unit("kpc"), Unit("1e+10 solMass"), Unit("4.71483 Myr"))
```

If the file does not record the length and mass scales, as when EXP's N-body
code wrote it, pass them yourself. Pass the file as well when it records a value
of $G$ that is not 1. Units with a length or time unit other than the ones the
file sets raise an error. Units built from the same scales load the same
potential:

```pycon
>>> usys = exp_units(length=u.Q(1.0, "kpc"), mass=u.Q(1e10, "Msun"))
>>> pot = load_spherical(**files, units=usys)
```

All parts of a
[`galax.potential.CompositePotential`][galax.potential.CompositePotential] share
one unit system, so build the other parts with `units=pot.units`:

```pycon
>>> halo = gp.NFWPotential(m=u.Q(1e11, "Msun"), r_s=u.Q(5.0, "kpc"), units=pot.units)
>>> both = gp.CompositePotential(exp=pot, nfw=halo)
```

## Choose the snapshots

With more than one snapshot, the coefficients and the centre are interpolated
linearly between the snapshot times. Before the first snapshot and after the
last one the potential is NaN, so an orbit that leaves that range shows up as
NaN instead of running on stale coefficients. The snapshot times here are 0, 100
and 200 in the run's time unit, which is 4.71483 Myr:

```pycon
>>> x = jnp.array([2.0, 0, 0])
>>> pot.potential(x, -1.0), pot.potential(x, 201.0)
(Array(nan, dtype=float64), Array(nan, dtype=float64))
```

The potential 2 kpc from the centre along $x$, with the snapshot times as dotted
lines. It is a straight line between snapshots, and there is none outside them:

```python exec="on" html="on" session="load-an-exp-expansion"
import io
import pathlib
import tempfile

import h5py
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("agg")
import matplotlib.pyplot as plt

import galax.potential as gp
from galax.interop.expcode import load_spherical
from galax.potential.scf import phi_nl


def show(fig):
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
    plt.close(fig)


# The same files as in "Make example files".
d = pathlib.Path(tempfile.mkdtemp())
r = np.geomspace(1e-4, 1e4, 2000)
rho, m, pot0 = 1 / (2 * np.pi * r * (1 + r) ** 3), (r / (1 + r)) ** 2, -1 / (1 + r)
with (d / "model.txt").open("w") as f:
    _ = f.write(f"{len(r)}\n")
    np.savetxt(f, np.stack([r, rho, m, pot0], -1))
lmax, nmax, numr = 2, 4, 400
xi = np.linspace(-0.998, 0.998, numr)
rx = (1 + xi) / (1 - xi)
phi = np.asarray(phi_nl(nmax - 1, lmax, jnp.asarray(rx)))
with h5py.File(d / "cache.h5", "w") as f:
    f.attrs.update(geometry="sphere", forceID="SLGridSph", Version="1.0")
    f.attrs.update(model="model.txt", lmax=lmax, nmax=nmax, numr=numr, cmap=1)
    f.attrs.update(rmin=rx[0], rmax=rx[-1], rmapping=1.0)
    for l in range(lmax + 1):  # each basis function over the model potential
        f[f"Harmonic/{l}/ev"] = np.ones((nmax, 1))
        f[f"Harmonic/{l}/ef"] = -phi[:, l] * (1 + rx)
units = np.array(
    [("G", "none", 1), ("length", "kpc", 1), ("mass", "Msun", 1e10)],
    dtype=[("name", "S16"), ("unit", "S16"), ("value", "<f4")],
)
with h5py.File(d / "coefs.h5", "w") as f:
    f.attrs.update(CoefficientOutputVersion="1.0", geometry="sphere", scale=1.0)
    f.attrs.update(lmax=lmax, nmax=nmax)
    f["Units"] = units
    for i, (t, amp) in enumerate([(0.0, 0.0), (100.0, 0.8), (200.0, 1.0)]):
        # One row per (l, m): (0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2).
        c = np.zeros((6, nmax), complex)
        c[0, 0] = 1.0  # the Hernquist halo
        c[5, 0] = amp  # the (l, m) = (2, 2) term
        g = f.create_group(f"snapshots/{i:08d}")
        g.attrs.update(Time=t, Center=[[0.5 * i], [0], [0]], Rotation=np.eye(3))
        g["coefficients"] = c
pot = load_spherical(cache=d / "cache.h5", model=d / "model.txt", coefs=d / "coefs.h5")

ts = jnp.linspace(-20, 220, 481)
offset = jnp.stack([2 + 0.005 * ts, 0 * ts, 0 * ts], -1)  # the centre moves 0.5 per 100
phis = jax.vmap(gp.potential, in_axes=(None, 0, 0))(pot, offset, ts)
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(ts, phis, color="C0")
for t in (0, 100, 200):
    ax.axvline(t, color="k", ls=":", lw=1)
ax.set(xlabel="t [4.71483 Myr]", ylabel=r"$\Phi$ [run units]", xlim=(-20, 220))
show(fig)
```

To load only some snapshots, pass `snapshots=`, which indexes them like a NumPy
array. One snapshot gives a static potential, defined at every time:

```pycon
>>> last = load_spherical(**files, snapshots=-1)
>>> bool(jnp.isfinite(last.potential(x, 1e4)))
True
>>> first_two = load_spherical(**files, snapshots=slice(0, 2))
>>> bool(jnp.isnan(first_two.potential(x, 150.0)))
True
```

The first and last snapshots, with the centre marked by a cross:

```python exec="on" html="on" session="load-an-exp-expansion"
grid = jnp.linspace(-4, 4, 161)
X, Y = jnp.meshgrid(grid, grid)
xyz = jnp.stack([X.ravel(), Y.ravel(), jnp.zeros(X.size)], -1)
fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
for ax, t, centre in zip(axes, (0.0, 200.0), (0.0, 1.0), strict=True):
    phis = gp.potential(pot, xyz, t).reshape(X.shape)
    ax.contour(X, Y, phis, levels=np.linspace(-0.9, -0.15, 16), cmap="viridis")
    ax.plot(centre, 0, "x", color="k")
    ax.set(xlabel="x [kpc]", title=f"t = {t:g} [4.71483 Myr]", aspect="equal")
axes[0].set(ylabel="y [kpc]")
show(fig)
```

## Truncate the expansion

`l_max` and `n_max` keep only the terms up to those degrees and radial orders,
which makes the potential cheaper to evaluate. Radial orders count from 0, so
`n_max` is at most the file's `nmax` minus 1:

```pycon
>>> mono = load_spherical(**files, l_max=0, n_max=0)
```

## Load a disk

`load_cylindrical` takes the basis cache and the coefficient file, and no model
file. This example writes both by hand, with a Miyamoto-Nagai disk as the only
basis function:

```pycon
>>> from galax.interop.expcode import load_cylindrical
>>> a, h, n = 3.0, 0.3, 100  # radial and vertical scales, grid cells
>>> top = 20 * a / np.sqrt(2)
>>> xi = np.linspace(*((r - a) / (r + a) for r in (1e-3 * a, top)), n + 1)
>>> R = a * (1 + xi) / (1 - xi)
>>> z = h * np.sinh(np.linspace(-1, 1, n + 1) * np.arcsinh(top / h))
>>> with h5py.File(d / "disk_cache.h5", "w") as f:
...     f.attrs.update(geometry="cylinder", forceID="Cylinder", Version="1.1")
...     f.attrs.update(mmax=0, nmax=1, numx=n, numy=n, cmapr=1, cmapz=1)
...     f.attrs.update(rmin=1e-3, rmax=20.0, ascl=a, hscl=h)
...     f["Cosine/0/0/potC"] = -1 / np.hypot(R[:, None], a + np.hypot(z, h))
...
>>> with h5py.File(d / "disk_coefs.h5", "w") as f:
...     f.attrs.update(CoefficientOutputVersion="1.0", geometry="cylinder")
...     f.attrs.update(mmax=0, nmax=1)
...     f["Units"] = units
...     f["snapshots/00000000/coefficients"] = np.full((1, 1), 5.0 + 0j)
...     f["snapshots/00000000"].attrs["Time"] = 0.0
...
>>> disk = load_cylindrical(cache=d / "disk_cache.h5", coefs=d / "disk_coefs.h5")
>>> type(disk).__name__
'CylindricalBasisPotential'
```

Units, `snapshots=` and the moving centre work as they do for a halo. To
truncate the expansion, pass `m_max` and `n_max`. EXP puts the functions that
are odd in $z$ at the largest `n`, so `n_max` removes those first.

If the loader warns that the cache has `cmapz = 2`, remake it with EXP's
default, `cmapz: 1`. The potential and force far from the plane are wrong
otherwise. If you use the same EXP version and change no other setting, the
basis functions stay the same and the coefficient file still fits. If not,
compute the coefficients again with the new cache.

A run with a halo and a disk has separate files for each. Load both and add them
up:

```pycon
>>> galaxy = gp.CompositePotential(halo=pot, disk=disk)
>>> galaxy.potential(jnp.array([8.0, 0, 0]), 0.0).round(3)
Array(-0.689, dtype=float64)
```

That is $-1/9$ from the halo and $-5/\sqrt{8^2 + 3.3^2}$ from the disk, in the
run's units.

## What it does not read yet

- A `Rotation` other than the identity raises `NotImplementedError`. galax can
  only turn a potential about $z$ by an angle that changes with time, and EXP's
  matrix may turn it about any axis.
- Basis flags (`NO_L0`, `NO_L1`, `EVEN_L`, `EVEN_M` and `M0_ONLY` for a sphere,
  `EVEN_M` and `mlim` for a disk) are applied only when the file records them,
  which files from pyEXP do not. With `EVEN_M`, EXP up to v7.10.1 evaluates some
  terms of a sphere differently from galax, and `load_spherical` warns when the
  file records the flag and keeps such terms.
- pyEXP writes no basis name for the coefficients it computes, so coefficients
  from its Bessel and flat-disk bases load without an error. Pass only
  coefficients made with the cache's own basis.

[EXP expansions in galax](../explanation/exp-conventions.md) explains the
rotation, basis-flag and basis-name limits, how the loader maps EXP's
conventions, and how closely the result matches EXP.
