"""EXP cylindrical (`EmpCylSL`) expansions as galax potentials."""

__all__ = ["load_cylindrical"]

import os
import warnings

from typing import Any

import numpy as np

import unxt as u

import galax.potential as gp
from ._coefs import (
    Path,
    basis_config,
    gravity,
    interpolate_in_time,
    move_centre,
    open_h5,
    read_series,
    read_units,
    run_units,
    text,
)


def _grid(a: dict[str, Any], /) -> tuple[np.ndarray, np.ndarray]:
    """Return the cache's R and z nodes, from its attributes ``a``.

    From `EmpCylSL::setup_table` (`exputil/EmpCylSL.cc`): uniform in the mapped
    radius `xi` (`xi_to_r`) and height `y` (`y_to_z`), out to
    `Rtable = rmax / sqrt(2)`. `rmin` and `rmax` are in units of `ascl`.
    """
    acyl, hcyl = float(a["ascl"]), float(a["hscl"])
    r_min, r_max = float(a["rmin"]) * acyl, float(a["rmax"]) * acyl / np.sqrt(2)
    n_x, n_y = int(a["numx"]) + 1, int(a["numy"]) + 1
    if int(a["cmapr"]) > 0:
        lo, hi = ((r / acyl - 1) / (r / acyl + 1) for r in (r_min, r_max))
        xi = np.linspace(lo, hi, n_x)
        R = acyl * (1 + xi) / (1 - xi)
    else:
        R = np.linspace(r_min, r_max, n_x)
    cmapz = int(a["cmapz"])
    z: np.ndarray
    if cmapz == 1:
        z = hcyl * np.sinh(np.linspace(-1, 1, n_y) * np.arcsinh(r_max / hcyl))
    elif cmapz == 2:
        y = np.linspace(-1, 1, n_y) * r_max / np.hypot(r_max, hcyl)
        z = hcyl * y / np.sqrt(1 - y**2)
    else:
        z = np.linspace(-r_max, r_max, n_y)
    return R, z


def _read_cache(cache: Path, /) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    r"""Read the cache's attributes and its cosine and sine potential tables.

    The tables are `Cosine/<m>/<n>/potC` and `Sine/<m>/<n>/potS`
    (`EmpCylSL::WriteH5Cache`), returned as `(n_R, n_z, n, m)`. The sine tables
    start at m = 1; the cosine one stands in for m = 0, which $\sin 0$ multiplies.
    """
    with open_h5(cache) as f:
        a = dict(f.attrs)
        kind = (text(a.get("geometry", "")), text(a.get("forceID", "")))
        if kind != ("cylinder", "Cylinder"):
            msg = f"{os.fspath(cache)!r} is not an EXP EmpCylSL cache: {kind}"
            raise ValueError(msg)
        if "Version" not in a:
            msg = (
                f"{os.fspath(cache)!r} has no Version attribute. It is either a "
                "coefficient file, or a cache in EXP's older layout, which is not "
                "supported: remake it and its coefficients with a current EXP."
            )
            raise ValueError(msg)
        ns, ms = range(int(a["nmax"])), range(int(a["mmax"]) + 1)
        cos = np.array([[f[f"Cosine/{m}/{n}/potC"][()] for m in ms] for n in ns])
        sin = cos.copy()
        for n in ns:
            for m in ms[1:]:
                sin[n, m] = f[f"Sine/{m}/{n}/potS"][()]
    return a, cos.transpose(2, 3, 0, 1), sin.transpose(2, 3, 0, 1)


def load_cylindrical(
    *,
    cache: Path,
    coefs: Path,
    units: Any = None,
    snapshots: Any = None,
    m_max: int | None = None,
    n_max: int | None = None,
) -> gp.AbstractPotential:
    r"""Load an EXP cylindrical (disk) expansion as a galax potential.

    Parameters
    ----------
    cache
        The expansion's `EmpCylSL` basis cache (HDF5, with a `Version`
        attribute). Unlike a spherical one, it needs no model file.
    coefs
        The HDF5 coefficient file (with `CoefficientOutputVersion`).
    units
        The run's unit system, as for
        [`load_spherical`][galax.interop.expcode.load_spherical]: by default
        `exp_units(coefs)`, which needs the file to record its length and mass
        scales.
    snapshots
        Which snapshots to load, by position in time order: an int, a slice or
        a sequence of ints. Defaults to all.
    m_max, n_max
        Truncate the expansion to these highest azimuthal and radial orders
        (inclusive). Default to the file's `mmax` and `nmax - 1`. EXP puts the
        functions that are odd in $z$ (`ncylodd` of them) at the largest `n`, so
        `n_max` removes those first.

    Returns
    -------
    galax.potential.AbstractPotential
        A `galax.potential.CylindricalBasisPotential` in `units`, wrapped
        in a `galax.potential.TranslatedPotential` when the expansion centre is
        not the origin. With more than one snapshot the coefficients and the
        centre are linear in time between the snapshot times and NaN outside
        them. With one snapshot the potential does not depend on time.

    Raises
    ------
    ValueError
        For files in EXP's older layouts or its native binary format, for a
        cache that is not an `EmpCylSL` cache, for coefficients that are not
        cylindrical, are from a flat-disk basis or a pyEXP field basis (see
        Notes), or do not match the cache's `mmax` and `nmax`, for `units` whose
        length or time unit is not the one the file sets, for units left out
        when the file does not record its scales, for an empty snapshot
        selection, and for truncations below 0 or past the file's `mmax` or
        `nmax`.
    FileNotFoundError
        For a file that does not exist.
    IndexError
        For a snapshot selection outside the file's snapshots.
    KeyError
        For a file whose `count` is larger than the number of snapshots it
        holds.
    NotImplementedError
        For snapshots with a non-identity `Rotation` attribute.

    Warns
    -----
    UserWarning
        For a cache made with `cmapz = 2`, whose outermost cells in $z$ are too
        tall for the potential and force there to be right (see Notes).

    Notes
    -----
    EXP's cylindrical expansion (`EmpCylSL::accumulated_eval` in
    `exputil/EmpCylSL.cc`, called by `Cylindrical::computeAccel` in
    `expui/BiorthBasis.cc`) is

    $$
    \Phi(x) = g \sum_{mn} \left[ a_{mn} \cos m\phi \, \Phi^c_{mn}(R, z)
        + b_{mn} \sin m\phi \, \Phi^s_{mn}(R, z) \right]
    $$

    evaluated at $x - x_c$, with $x_c$ the snapshot's `Center`. Here $g$ is the
    file's `Units` value of $G$ (1 by default), $a + ib$ is the stored complex
    coefficient (`Cylindrical::set_coefs`), with the imaginary part ignored at
    $m = 0$ (`CylCoefs::CylCoefs` in `expui/Coefficients.cc`), and
    $\Phi^c_{mn}$ and $\Phi^s_{mn}$ are the cache's `potC` and `potS`
    (`EmpCylSL::WriteH5Cache`). The tables already hold the normalisation, with
    a factor $\sqrt{2}$ for $m > 0$ (`EmpCylSL::compute_eof_grid`), and the sign
    is that of the potential. So the coefficients of
    [`CylindricalBasisPotential`][galax.potential.CylindricalBasisPotential] are
    $S_{nm} = a_{mn}$ and $T_{nm} = b_{mn}$, with no factor, and its tables are
    $g$ times EXP's. The cosine and sine tables are equal when the basis was
    made with one azimuthal node (`pnum: 1`, EXP's default), and are then stored
    once. When they differ, each set takes its own $n$: cosine first, then sine.

    The tables are on a grid (`EmpCylSL::setup_table`) that is uniform in
    $\xi = (R/a - 1)/(R/a + 1)$ (`cmapr = 1`) or $R$ (`cmapr = 0`), and in
    $\operatorname{asinh}(z/h)$ (`cmapz = 1`), $z/\sqrt{z^2 + h^2}$ (`cmapz = 2`)
    or $z$ (`cmapz = 0`), with $a$ and $h$ the cache's `ascl` and `hscl`
    (`xi_to_r`, `y_to_z`). It covers $a\,$`rmin` $\le R \le R_t$ and
    $|z| \le R_t$, with $R_t = a\,$`rmax`$/\sqrt{2}$. galax's grid starts on the
    axis, so the first row is replaced by one at $R = 0$: 0 for $m > 0$, and for
    $m = 0$ the parabola in $R$ through the first two rows. This also drops a wrong
    node: for $m > 0$, EXP v7.10.1 stores 0 at $R = a\,$`rmin`, $z = 0$, where the
    value should be close to those on either side. The $m = 0$ values at that node
    are slightly off too, and are kept. So the force within about $0.01 a$ of the
    centre is not reliable, in EXP or here.

    EXP interpolates its potential, R-force and z-force tables separately, each
    bilinearly in the mapped coordinates. galax fits a bicubic spline through the
    potential tables and takes the force from it, so the potentials agree at the
    grid nodes, and the forces are close where the nodes resolve the disk. With
    `cmapz = 2` the outermost cells in $z$ are many scale lengths tall, and neither
    interpolation is accurate there, in the potential or the force. galax's force
    can be further off than EXP's, with a radial part that points outward, so the
    loader warns. The force tables are not read.

    Outside the grid galax continues each term as a sum of multipoles that decay as
    $r^{-(l+1)}$, fitted to the grid's edge. EXP's N-body code instead goes
    over from the expansion to $-M/r$ between $r = 0.75 R_t$ and $R_t$, with $M$
    the component's mass inside `rcylmax` scale lengths
    (`Cylinder::determine_acceleration_and_potential_thread` in
    `src/Cylinder.cc`), and pyEXP returns 0 for $r > R_t$.

    EXP skips the odd $m$ when the basis has `EVEN_M`, and the $m$ above `mlim`.
    Both are read from the basis configuration that EXP's N-body code saves in
    the file's `config` attribute, and the same terms are dropped here. pyEXP
    does not record them in its files. EXP's GPU code up to v7.10.1 applies only
    `mlim`, so a GPU run with `EVEN_M` also felt the odd $m$.

    The N-body code's flat-disk bases write the forceIDs `FlatDisk` and `CBDisk`
    and pyEXP's field bases a `fieldID`, and all are refused. pyEXP writes an
    empty forceID for the coefficients it computes, so those of its flat-disk
    bases look like `EmpCylSL` ones and load without an error: pass only
    coefficients made with the cache's own basis.

    Examples
    --------
    Real files come from EXP. Here a one-term cache is written by hand, with the
    potential of a Miyamoto-Nagai disk ($G = M = 1$) as its only table:

    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> import unxt as u
    >>> import galax.potential as gp
    >>> import galax.interop.expcode as gxe

    >>> a, h, n = 3.0, 0.3, 100
    >>> top = 20 * a / np.sqrt(2)
    >>> xi = np.linspace(*((r - a) / (r + a) for r in (1e-3 * a, top)), n + 1)
    >>> R = a * (1 + xi) / (1 - xi)
    >>> z = h * np.sinh(np.linspace(-1, 1, n + 1) * np.arcsinh(top / h))
    >>> table = -1 / np.hypot(R[:, None], a + np.hypot(z, h))

    >>> d = pathlib.Path(tempfile.mkdtemp())
    >>> with h5py.File(d / "cache.h5", "w") as f:
    ...     f.attrs.update(geometry="cylinder", forceID="Cylinder", Version="1.1")
    ...     f.attrs.update(mmax=0, nmax=1, numx=n, numy=n, cmapr=1, cmapz=1)
    ...     f.attrs.update(rmin=1e-3, rmax=20.0, ascl=a, hscl=h)
    ...     f["Cosine/0/0/potC"] = table
    >>> with h5py.File(d / "coefs.h5", "w") as f:
    ...     f.attrs.update(geometry="cylinder", CoefficientOutputVersion="1.0")
    ...     f.attrs.update(mmax=0, nmax=1)
    ...     f["snapshots/00000000/coefficients"] = np.ones((1, 1), complex)
    ...     f["snapshots/00000000"].attrs["Time"] = 0.0

    >>> units = gxe.exp_units(length=u.Q(1, "kpc"), mass=u.Q(1e10, "Msun"))
    >>> pot = gxe.load_cylindrical(
    ...     cache=d / "cache.h5", coefs=d / "coefs.h5", units=units
    ... )
    >>> type(pot).__name__
    'CylindricalBasisPotential'

    It matches the closed form:

    >>> mn = gp.MiyamotoNagaiPotential(
    ...     m_tot=u.Q(1e10, "Msun"), a=u.Q(a, "kpc"), b=u.Q(h, "kpc"), units=units
    ... )
    >>> x = np.array([8.0, 1.0, 0.5])  # kpc
    >>> bool(np.isclose(pot.potential(x, 0), mn.potential(x, 0), rtol=1e-5, atol=0))
    True

    """
    attrs, cos, sin = _read_cache(cache)
    with open_h5(coefs) as f:
        # pyEXP's field bases write a fieldID in place of the forceID, and the
        # N-body code's flat-disk bases name themselves.
        kind = (text(f.attrs.get("geometry", "")), text(f.attrs.get("forceID", "")))
        if (
            kind[0] != "cylinder"
            or kind[1] in ("FlatDisk", "CBDisk")
            or "fieldID" in f.attrs
        ):
            msg = f"{os.fspath(coefs)!r} does not hold EmpCylSL coefficients: {kind}"
            raise ValueError(msg)
        mmax, nmax = int(f.attrs["mmax"]), int(f.attrs["nmax"])
        table = read_units(f)
        settings, flags = basis_config(f)
        times, centers, coefs_ = read_series(f, snapshots)
    units = run_units(coefs, units, table)
    cache_max = int(attrs["mmax"]), int(attrs["nmax"])
    if (mmax, nmax) != cache_max:
        msg = (
            f"the coefficients have (mmax, nmax) = {(mmax, nmax)} but the cache "
            f"has {cache_max}"
        )
        raise ValueError(msg)
    m_max = mmax if m_max is None else m_max
    n_max = nmax - 1 if n_max is None else n_max
    if not (0 <= m_max <= mmax and 0 <= n_max < nmax):
        msg = (
            f"m_max must be in [0, {mmax}] and n_max in [0, {nmax - 1}], "
            f"got {m_max} and {n_max}"
        )
        raise ValueError(msg)

    c = np.swapaxes(coefs_, 1, 2)  # (nt, n, m)
    c[..., 0] = c[..., 0].real  # as EXP reads it: old files hold garbage there
    # The settings that make EXP skip terms (`EmpCylSL::accumulated_eval`).
    if "EVEN_M" in flags:
        c[..., 1::2] = 0
    mlim = int(settings.get("mlim", -1))
    if mlim >= 0:
        m_max = min(m_max, mlim)

    keep = (..., slice(n_max + 1), slice(m_max + 1))
    c, cos, sin = c[keep], cos[keep], sin[keep]
    S, T, Phi = c.real, c.imag, cos
    if not np.abs(cos - sin).max() <= 1e-10 * np.abs(cos).max():
        # Each set of tables gets its own n. A NaN table counts as different.
        zero = np.zeros_like(S)
        S, T = np.concat([S, zero], axis=1), np.concat([zero, T], axis=1)
        Phi = np.concat([cos, sin], axis=2)
    R, z = _grid(attrs)
    if int(attrs["cmapz"]) == 2:
        warnings.warn(
            f"{os.fspath(cache)!r} has cmapz = 2, which leaves no nodes between "
            f"|z| = {z[-2]:.3g} and {z[-1]:.3g} (length unit {units['length']}): "
            "the potential and force there are wrong, and the radial force can even "
            "point outward. Remake the cache with cmapz = 1. The coefficients still "
            "fit it if the EXP version and all other settings stay the same.",
            stacklevel=2,
        )
    # galax's grid starts on the axis and EXP's just off it. Move the first row to the
    # axis: the parabola in R through the first two, since the m = 0 terms are even in
    # R. `from_grid` sets the others to 0 there, which drops a wrong node (see Notes).
    w = R[0] ** 2 / (R[1] ** 2 - R[0] ** 2)
    Phi[0] = (1 + w) * Phi[0] - w * Phi[1]
    R[0] = 0.0

    times_q = u.Q(times, units["time"])
    pot = gp.CylindricalBasisPotential.from_grid(
        u.Q(R, units["length"]),
        u.Q(z, units["length"]),
        u.Q(gravity(table) * Phi, units["specific energy"]),
        interpolate_in_time(times_q, u.Q(S, "")),
        interpolate_in_time(times_q, u.Q(T, "")),
        R_scale=u.Q(float(attrs["ascl"]), units["length"]),
        z_scale=u.Q(float(attrs["hscl"]), units["length"]),
        # At least m_max + 1, the lowest degree of a term that is odd in z: a term
        # with no degree up to l_ext would be lost outside the grid.
        l_ext=max(8, m_max + 1),
        units=units,
    )
    return move_centre(pot, times_q, centers)
