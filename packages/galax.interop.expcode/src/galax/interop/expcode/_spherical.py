"""EXP spherical (`SLGridSph`) expansions as galax potentials."""

__all__ = ["load_spherical"]

import math
import os
import pathlib
import re
import warnings

from typing import Any

import numpy as np

import unxt as u

import galax.potential as gp
from ._coefs import (
    Path,
    exp_units,
    gravity,
    interpolate_in_time,
    open_h5,
    read_series,
    read_units,
    text,
)

# The basis flags that make EXP skip terms when it evaluates an expansion
# (`Spherical::sph_eval` in `expui/BiorthBasis.cc`), set to a YAML true
# (yaml-cpp's `as<bool>`) in block (`KEY: true`) or flow (`{KEY: true}`) style.
_SKIP_FLAGS = re.compile(
    r"(?<!\w)(NO_L0|NO_L1|EVEN_L|EVEN_M|M0_ONLY)\s*:\s*([\"']?)(?i:true|yes|on|y)\2"
    r"(?=\s*(?:[,}#]|$))",
    re.MULTILINE,
)


def _read_model(path: Path, /) -> tuple[np.ndarray, np.ndarray]:
    """Read the radius and potential columns of an EXP model file.

    The format is `SphericalModelTable`'s (`exputil/massmodel.cc`): lines
    holding `#` or `!` are skipped, the next line gives the row count, and
    each row is `r rho M(r) Phi(r)`.
    """
    lines = pathlib.Path(path).read_text().splitlines()
    rows_at = (
        i for i, ln in enumerate(lines) if ln.split() and not {"#", "!"} & set(ln)
    )
    start = next(rows_at, None)
    if start is None:
        msg = f"{os.fspath(path)!r} holds no model rows"
        raise ValueError(msg)
    n = int(lines[start].split()[0])
    rows = np.loadtxt(lines[start + 1 : start + 1 + n], ndmin=2)
    return rows[:, 0], rows[:, 3]


def _radial_basis(cache: Path, model: Path, /) -> tuple[np.ndarray, np.ndarray]:
    r"""Read the knot radii and $u_{nl}$ at the knots, `(n_r, nmax, lmax+1)`.

    From `SLGridSph` (`exputil/SLGridMP2.cc`): `init_table` puts the knots
    uniformly in the mapped radius `xi` (`r_to_xi`), and `get_pot` gives
    $u_{nl}(r_i) = \mathrm{ef}_l[n, i] \, \Phi_0(r_i) / \sqrt{\mathrm{ev}_l[n]}$,
    with $\Phi_0$ the model's potential.
    """
    with open_h5(cache) as f:
        a = f.attrs
        kind = (text(a.get("geometry", "")), text(a.get("forceID", "")))
        if kind != ("sphere", "SLGridSph"):
            msg = f"{os.fspath(cache)!r} is not an EXP SLGridSph cache: {kind}"
            raise ValueError(msg)
        # EXP still reads rmapping under its old name, scale, first
        # (`ReadH5Cache`).
        rmap = a.get("scale", a.get("rmapping"))
        if "Version" not in a or rmap is None:
            msg = (
                f"{os.fspath(cache)!r} is an SLGridSph cache in EXP's older layout "
                "(no Version or rmapping attribute), which is not supported. "
                "Remake the cache with a current EXP."
            )
            raise ValueError(msg)
        lmax, numr, cmap = int(a["lmax"]), int(a["numr"]), int(a["cmap"])
        rmin, rmax, rmap = float(a["rmin"]), float(a["rmax"]), float(rmap)
        ef = np.stack([f[f"Harmonic/{l}/ef"][()] for l in range(lmax + 1)])
        # EXP writes ev with shape (nmax, 1).
        ev = np.stack([np.ravel(f[f"Harmonic/{l}/ev"]) for l in range(lmax + 1)])
        cache_model = text(a["model"])

    if pathlib.Path(cache_model).name != pathlib.Path(model).name:
        warnings.warn(
            f"the cache was built from {cache_model!r}, but the model given is "
            f"{os.fspath(model)!r}",
            stacklevel=3,
        )

    # SLGridSph::r_to_xi and xi_to_r.
    if cmap == 1:
        xmin, xmax = ((x / rmap - 1) / (x / rmap + 1) for x in (rmin, rmax))
        xi = np.linspace(xmin, xmax, numr)
        r = rmap * (1 + xi) / (1 - xi)
    elif cmap == 2:
        r = np.exp(np.linspace(math.log(rmin), math.log(rmax), numr))
    else:
        r = np.linspace(rmin, rmax, numr)

    model_r, model_pot = _read_model(model)
    # EXP clips the cache's range to the model's, and rebuilding the knots from
    # xi can land them a rounding error outside it.
    if r[0] < model_r[0] * (1 - 1e-6) or r[-1] > model_r[-1] * (1 + 1e-6):
        msg = (
            f"the model {os.fspath(model)!r} covers r = [{model_r[0]}, "
            f"{model_r[-1]}], but the cache needs [{r[0]}, {r[-1]}]: "
            "is it the model the cache was built from?"
        )
        raise ValueError(msg)
    # SphericalModelTable::get_pot is linear interpolation (`odd2`) here;
    # np.interp holds the end values a rounding error outside the table.
    pot0 = np.interp(r, model_r, model_pot)
    u_nl = ef / np.sqrt(ev)[..., None] * pot0  # (lmax+1, nmax, numr)
    keep = r > 0  # a knot at r = 0 has no log; the class continues as r^l there
    return r[keep], u_nl.transpose(2, 1, 0)[keep]


def load_spherical(
    *,
    cache: Path,
    model: Path,
    coefs: Path,
    units: Any = None,
    snapshots: Any = None,
    l_max: int | None = None,
    n_max: int | None = None,
) -> gp.AbstractPotential:
    r"""Load an EXP spherical expansion as a galax potential.

    Parameters
    ----------
    cache
        The expansion's `SLGridSph` basis cache (HDF5, current layout).
    model
        The model file the cache was built from. The cache stores only the path
        it was built with (only its file name is compared), and the basis is
        the cache's eigenfunctions times the model's potential.
    coefs
        The HDF5 coefficient file (with `CoefficientOutputVersion`).
    units
        The run's unit system. Defaults to `exp_units(coefs)`, which needs the
        file to record its length and mass scales; otherwise pass
        `exp_units(coefs, length=..., mass=...)`. Units given here must have
        the length unit the file records, if it does, and the time unit its
        recorded time, velocity or mass scale fixes, if it has one.
    snapshots
        Which snapshots to load, by position in time order: an int, a slice or
        a sequence of ints. Defaults to all.
    l_max, n_max
        Truncate the expansion to these highest degree and radial order
        (inclusive). Default to the file's `lmax` and `nmax - 1`.

    Returns
    -------
    galax.potential.AbstractPotential
        A `galax.potential.SphericalBasisPotential` in `units`, wrapped
        in a `galax.potential.TranslatedPotential` when the expansion centre is
        not the origin. With more than one snapshot the coefficients and the
        centre are linear in time between the snapshot times and NaN outside
        them. With one snapshot the potential does not depend on time.

    Raises
    ------
    ValueError
        For files in EXP's older layouts or its native binary format, for a
        cache that is not an `SLGridSph` cache, for a model file with no rows,
        for coefficients that are not spherical, are from the N-body code's
        Bessel basis or a pyEXP field basis (see Notes), or do not match the
        cache's `lmax` and `nmax`, for a model that does not cover the cache's
        radii, for `units` whose length or
        time unit is not the one the file sets, for units left out when the
        file does not record its scales, for an empty snapshot selection, and
        for truncations below 0 or past the file's `lmax` or `nmax`.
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
        When the cache was built from a model file of another name, and for
        a basis with `EVEN_M` whose kept terms EXP evaluates differently (see
        Notes).

    Notes
    -----
    EXP's spherical expansion (`Spherical::sph_eval` and
    `Spherical::computeAccel` in `expui/BiorthBasis.cc`) is

    $$
    \Phi(x) = \frac{g}{s} \sum_{lmn} N_{lm} c_m P_l^m(\cos\theta)
        [a_{lmn} \cos m\phi + b_{lmn} \sin m\phi] \, u_{nl}(r / s)
    $$

    evaluated at $x - x_c$, with $x_c$ the snapshot's `Center`. Here $s$ is the
    file's `scale`, $g$ its `Units` value of $G$ (1 by default),
    $N_{lm} = \sqrt{(2l+1)(l-m)!/(4\pi(l+m)!)}$, $c_m = \sqrt{2}$ for $m > 0$
    and 1 for $m = 0$ (`factorial` in `Spherical::initialize`), $P_l^m$ has the
    Condon-Shortley phase (`BiorthBasis::legendre_R`), and $a + ib$ is the
    stored complex coefficient (`Spherical::set_coefs`).

    galax's $Y_l^m = N_{lm} P_l^m(\cos\theta) e^{im\phi}$ has the same
    normalisation and phase, so the coefficients map as $S_{nlm} = c_m a_{lmn}$
    and $T_{nlm} = c_m b_{lmn}$, the knots as $r_i \to s r_i$, and the basis as
    $u_{nl} \to (g/s) u_{nl}$.

    The basis flags `NO_L0`, `NO_L1`, `EVEN_L`, `EVEN_M` and `M0_ONLY` make
    EXP skip terms when it evaluates the expansion, though their coefficients
    are still in the file. They are read from the basis configuration that
    EXP's N-body code saves in the file's `config` attribute, and the same
    terms are dropped here. pyEXP's `config` holds no flags: it is empty for
    coefficients pyEXP computes and for files it reads and writes again, and
    EXP's native header for files it converts. So for coefficients made with
    pyEXP from a basis with these flags, those terms are kept. With `EVEN_M`
    this loader evaluates each kept term with its own coefficients and
    azimuthal angle and, when the file records the flag, warns that EXP up to
    v7.10.1 does not for $m \geq 2$: its CPU code (pyEXP, and N-body runs
    without a GPU) uses the coefficients of a lower $m$, and its GPU code the
    angle $(m/2)\phi$ ([EXP#232](https://github.com/EXP-code/EXP/issues/232),
    fixed on EXP's development branch by
    [EXP#233](https://github.com/EXP-code/EXP/pull/233), not yet released).
    pyEXP's `N1` and `N2`, which limit the radial orders it evaluates, are not
    read either: pyEXP files do not record them.

    EXP interpolates the eigenfunctions and the model's potential linearly in
    its mapped radius between knots. galax fits a cubic spline in $\ln r$
    through the same knot values, so the two agree at the knots. The spline is
    least accurate where the knots are far apart in $\ln r$: near both ends of
    the table for `cmap = 1` (EXP's default), near the inner end for
    `cmap = 0`. For `cmap = 2` the knots are uniform in $\ln r$.
    Beyond the outermost knot, at $s$ times the cache's `rmax`, each term
    continues as $r^{-(l+1)}$. EXP's N-body code switches to the same
    continuation at the cache's `rmax` itself, which is the same radius only
    for $s = 1$ (`SphericalBasis::determine_acceleration_and_potential_thread`
    in `src/SphericalBasis.cc`); pyEXP extrapolates the table linearly in its
    mapped radius. Inside the innermost knot with $r > 0$ (at $s$ times
    `rmin`, unless `rmin` is 0 and the knot at $r = 0$ is dropped), each term
    continues as $r^l$, and pyEXP again extrapolates linearly
    (`SLGridSph::get_pot`).

    The coefficient file does not always say which basis made it. The N-body
    code's Bessel basis writes the forceID `BesselForce` and pyEXP's field
    bases a `fieldID`, and both are refused. pyEXP writes an empty forceID
    for the coefficients it computes, so those of its Bessel basis look like
    SLGridSph ones and load without an error: pass only coefficients made
    with the cache's own basis.
    """
    r, u_nl = _radial_basis(cache, model)
    cache_nmax, cache_lmax = u_nl.shape[1], u_nl.shape[2] - 1

    with open_h5(coefs) as f:
        # The N-body code's Bessel basis is spherical too ("BesselForce"), and
        # pyEXP's field bases write a fieldID in place of the forceID.
        kind = (text(f.attrs.get("geometry", "")), text(f.attrs.get("forceID", "")))
        if kind[0] != "sphere" or kind[1] == "BesselForce" or "fieldID" in f.attrs:
            msg = f"{os.fspath(coefs)!r} does not hold SLGridSph coefficients: {kind}"
            raise ValueError(msg)
        lmax, nmax = int(f.attrs["lmax"]), int(f.attrs["nmax"])
        scale = float(f.attrs["scale"])
        table = read_units(f)
        config = text(f.attrs.get("config", ""))
        skip = {m[1] for m in _SKIP_FLAGS.finditer(config)}
        times, centers, coefs_ = read_series(f, snapshots)
    if units is None:
        units = exp_units(coefs)
    else:
        units = u.unitsystem(units)
        # A scale the file does not record is the one given. The time unit is
        # fixed by a recorded time, velocity or mass scale (with the length
        # given); with none of them the units given define it.
        recorded = {k for k, (unit, _) in table.items() if unit != "none"}
        run = exp_units(
            coefs,
            **{k: u.Q(1.0, units[k]) for k in ("length", "mass") if k not in recorded},
        )
        checked = ["length"] if "length" in recorded else []
        if recorded & {"time", "velocity", "mass"}:
            checked.append("time")
        if any(abs(units[k].to(run[k]) - 1) > 1e-6 for k in checked):
            msg = (
                f"{os.fspath(coefs)!r} sets the run's units to "
                f"{', '.join(str(run[k]) for k in checked)}, but the units given "
                f"have {', '.join(str(units[k]) for k in checked)}. Build them "
                "with exp_units."
            )
            raise ValueError(msg)
    if (lmax, nmax) != (cache_lmax, cache_nmax):
        msg = (
            f"the coefficients have (lmax, nmax) = {(lmax, nmax)} but the cache "
            f"has {(cache_lmax, cache_nmax)}"
        )
        raise ValueError(msg)
    l_max = lmax if l_max is None else l_max
    n_max = nmax - 1 if n_max is None else n_max
    if not (0 <= l_max <= lmax and 0 <= n_max < nmax):
        msg = (
            f"l_max must be in [0, {lmax}] and n_max in [0, {nmax - 1}], "
            f"got {l_max} and {n_max}"
        )
        raise ValueError(msg)
    # EXP goes wrong from m = 2, so only for l >= 2.
    if "EVEN_M" in skip and "M0_ONLY" not in skip and l_max >= 2:
        warnings.warn(
            "the basis has EVEN_M: this loader evaluates each kept term with its "
            "own coefficients and angle, but EXP up to v7.10.1 does not for "
            "m >= 2: its CPU code (pyEXP and CPU N-body runs) uses the "
            "coefficients of a lower m, and its GPU code the angle (m/2) phi; "
            "see https://github.com/EXP-code/EXP/issues/232",
            stacklevel=2,
        )

    # (nt, (lmax+1)(lmax+2)/2, nmax), rows l-major then m, to (nt, n, l, m).
    ls, ms = np.tril_indices(lmax + 1)
    c = np.zeros((len(times), nmax, lmax + 1, lmax + 1), dtype=complex)
    c[:, :, ls, ms] = np.swapaxes(coefs_, 1, 2)
    c = c * np.where(np.arange(lmax + 1) > 0, math.sqrt(2), 1.0)
    l, m = np.indices((lmax + 1, lmax + 1))
    drop = {
        "NO_L0": l == 0,
        "NO_L1": l == 1,
        "EVEN_L": l % 2 == 1,
        "EVEN_M": m % 2 == 1,
        "M0_ONLY": m > 0,
    }
    for flag in skip:
        c[:, :, drop[flag]] = 0
    c = c[:, : n_max + 1, : l_max + 1, : l_max + 1]

    times_q = u.Q(times, units["time"])
    pot = gp.SphericalBasisPotential.from_knots(
        u.Q(scale * r, units["length"]),
        u.Q(
            gravity(table) / scale * u_nl[:, : n_max + 1, : l_max + 1],
            units["specific energy"],
        ),
        interpolate_in_time(times_q, u.Q(c.real, "")),
        interpolate_in_time(times_q, u.Q(c.imag, "")),
        units=units,
    )
    if not np.any(centers):
        return pot
    # EXP evaluates the expansion at x - Center (`Spherical::computeAccel`), and
    # TranslatedPotential evaluates its base at x - translation.
    return gp.TranslatedPotential(
        pot, translation=interpolate_in_time(times_q, u.Q(centers, units["length"]))
    )
