---
description:
  Load a spherical basis-function expansion from EXP as a galax potential, with
  its units, snapshot times and moving centre.
---

# How to load an EXP expansion

[EXP](https://github.com/EXP-code/EXP) represents a simulated galaxy or halo as
a basis-function expansion: a set of basis functions, and a set of coefficients
at each saved time. `galax.interop.expcode.load_spherical` reads a spherical
expansion from EXP's files and returns a galax potential that runs in JAX, so
you can integrate orbits in it, differentiate it and use it in `jax.jit`.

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

Only the current HDF5 layouts are supported. Older caches, older coefficient
files and EXP's native binary files raise an error that says so. Read older
coefficients with pyEXP and write them again with `WriteH5Coefs`, and remake an
older cache by building the basis with a current EXP or pyEXP.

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
moves, so it is wrapped in a `galax.potential.TranslatedPotential` that follows
the centre. When the centre stays at the origin you get the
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
scale, the time unit follows from the length, the mass and $G$. `load_spherical`
reads them from the coefficient file's `Units` dataset, which pyEXP writes when
you call `setUnits`. Use `galax.interop.expcode.exp_units` to see them:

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

All parts of a `galax.potential.CompositePotential` share one unit system, so
build the other parts with `units=pot.units`:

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

## What it does not read yet

- A `Rotation` other than the identity raises `NotImplementedError`. galax
  cannot yet rotate a potential by an angle that changes with time.
- If the basis set `NO_L0`, `NO_L1`, `EVEN_L`, `EVEN_M` or `M0_ONLY`, EXP leaves
  those terms out when it evaluates the expansion, though the file still holds
  their coefficients. Files from EXP's N-body code save the basis configuration,
  and those terms are dropped as in EXP. The coefficient files pyEXP writes do
  not hold the flags, so for them those terms are kept.
- With `EVEN_M`, EXP up to v7.10.1 evaluates the terms with even $m \geq 2$
  wrongly. Its CPU code (pyEXP, and N-body runs without a GPU) uses the
  coefficients of a lower $m$, and its GPU code uses the azimuthal angle
  $(m/2)\phi$. This loader evaluates each term with its own coefficients and
  angle and, when the file records the flag, warns that the result differs from
  EXP's. This is reported as
  [EXP#232](https://github.com/EXP-code/EXP/issues/232) and fixed after v7.10.1
  by [EXP#233](https://github.com/EXP-code/EXP/pull/233).
- Cylindrical (disk) expansions are not supported yet.
