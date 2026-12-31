"""What every EXP coefficient file holds: units and a series of snapshots.

The layout is EXP's (`expui/Coefficients.cc`: `Coefs::WriteH5Units`, and the
file constructors and `WriteH5Times` of `SphCoefs` and `CylCoefs`). The root
holds the attributes `lmax` and `scale` (spherical) or `mmax` (cylindrical),
`nmax`, `geometry`, `CoefficientOutputVersion` and `config`, the snapshot `count`
and an optional `Units` dataset. Each group `snapshots/<8-digit index>` holds the
attributes `Time`, `Center` and `Rotation` and the complex dataset
`coefficients`.
"""

__all__ = [
    "basis_config",
    "check_orders",
    "exp_units",
    "gravity",
    "interpolate_in_time",
    "move_centre",
    "open_h5",
    "read_kind",
    "read_series",
    "read_units",
    "run_units",
    "text",
]

import math
import os
import pathlib
import re

from typing import Any

import astropy.units as apu
import h5py
import interpax
import jax
import jax.numpy as jnp
import numpy as np
from astropy.constants import G

import unxt as u
from unxt.quantity import AllowValue

import galax.potential as gp

Path = str | os.PathLike[str]


def text(x: Any, /) -> str:
    """Return an HDF5 string attribute as `str`, fixed- or variable-length."""
    return x.decode() if isinstance(x, bytes) else str(x)


def open_h5(path: Path, /) -> h5py.File:
    """Open an EXP HDF5 file for reading, refusing EXP's native binary format."""
    if pathlib.Path(path).is_file() and not h5py.is_hdf5(path):
        msg = (
            f"{os.fspath(path)!r} is not an HDF5 file. EXP's native binary "
            "formats are not supported: write coefficients with pyEXP's "
            "WriteH5Coefs, and remake a cache with a current EXP or pyEXP."
        )
        raise ValueError(msg)
    return h5py.File(path, "r")


def read_kind(f: h5py.File, /) -> tuple[str, str]:
    """Read the attributes `geometry` and `forceID`, empty when absent."""
    return text(f.attrs.get("geometry", "")), text(f.attrs.get("forceID", ""))


def check_orders(
    name: str,
    orders: tuple[int, int],
    cache_orders: tuple[int, int],
    top: int | None,
    n_max: int | None,
    /,
) -> tuple[int, int]:
    """Return the highest orders to keep, `(top, n_max)`, by default all.

    `orders` is the coefficient file's `(<name>max, nmax)`, with `name` `l` or
    `m`. It must equal the cache's, and the truncation must lie within it.
    """
    if orders != cache_orders:
        msg = (
            f"the coefficients have ({name}max, nmax) = {orders} but the cache "
            f"has {cache_orders}"
        )
        raise ValueError(msg)
    limit, nmax = orders
    top = limit if top is None else top
    n_max = nmax - 1 if n_max is None else n_max
    if not (0 <= top <= limit and 0 <= n_max < nmax):
        msg = (
            f"{name}_max must be in [0, {limit}] and n_max in [0, {nmax - 1}], "
            f"got {top} and {n_max}"
        )
        raise ValueError(msg)
    return top, n_max


# EXP's canonical names (`expui/UnitValidator.cc`) that astropy does not parse.
_UNIT_NAMES = {"ly": "lyr", "cmm/s": "cm/s", "c": "299792.458 km / s"}


def read_units(f: h5py.File, /) -> dict[str, tuple[str, float]]:
    """Read the `Units` dataset as `{name: (unit, value)}`, empty when absent.

    EXP stores canonical names (`length`, `mass`, `time`, `velocity`, `G`) and
    `"none"` for a unit it was not told. Values are float32; going through
    `str` gives the decimal that was written (`4.30091e-06`) rather than its
    float32 neighbour.
    """
    if "Units" not in f:
        return {}
    return {
        text(row["name"]): (
            _UNIT_NAMES.get(text(row["unit"]), text(row["unit"])),
            float(str(row["value"])),
        )
        for row in f["Units"][()]
    }


# A `KEY: value` pair of a scalar, in block or flow (`{KEY: value}`) style YAML.
_SETTING = re.compile(
    r"(\w+)\s*:\s*([\"']?)([\w.+-]+)\2(?=\s*(?:[,}#]|$))", re.MULTILINE
)


def basis_config(f: h5py.File, /) -> tuple[dict[str, str], set[str]]:
    """Read the basis settings EXP's N-body code saves, and which are true.

    They are the YAML in the root attribute `config`. pyEXP's holds no
    settings. True is what yaml-cpp's `as<bool>` reads as true.
    """
    config = text(f.attrs.get("config", ""))
    settings = {m[1]: m[3] for m in _SETTING.finditer(config)}
    true = {k for k, v in settings.items() if v.lower() in ("true", "yes", "on", "y")}
    return settings, true


def gravity(table: dict[str, tuple[str, float]], /) -> float:
    """Return the gravitational constant in the run's units, 1 unless `Units` says."""
    return table.get("G", ("none", 1.0))[1]


def _as_unit(q: u.AbstractQuantity, /) -> u.AbstractUnit:
    """Turn a quantity into a scaled unit, `Q(1e10, "Msun")` into `1e10 Msun`."""
    return apu.Unit(float(u.ustrip(q.unit, q))) * q.unit


def exp_units(
    coefs: Path | None = None,
    /,
    *,
    length: u.AbstractQuantity | None = None,
    mass: u.AbstractQuantity | None = None,
) -> u.AbstractUnitSystem:
    r"""Build the galax unit system of an EXP run.

    EXP works in units where the gravitational constant is a known number,
    1 unless the coefficient file's `Units` dataset says otherwise. A length
    and a mass scale then fix the time scale.

    Parameters
    ----------
    coefs
        An EXP HDF5 coefficient file. The scales and $G$ are read from its
        `Units` dataset, when it records them. EXP's N-body code writes
        `"none"` for the scales, and then `length` and `mass` must be given.
    length, mass
        The run's length and mass scales, for files that do not record them.
        Each may be given only if the file does not record it.

    Raises
    ------
    ValueError
        For a file that is not HDF5, for a scale both recorded in the file and
        given, and for a length or mass scale that is neither.
    FileNotFoundError
        For a file that does not exist.

    Returns
    -------
    unxt.AbstractUnitSystem
        Length, mass, time and angle (radians). The time unit is the file's
        `time` scale if it has one, else `length / velocity` if it has a
        velocity scale, else $\sqrt{g L^3 / (G M)}$ with $g$ the file's `G`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.interop.expcode as gxe
    >>> usys = gxe.exp_units(length=u.Q(1, "kpc"), mass=u.Q(1e10, "Msun"))
    >>> usys["time"]
    Unit("4.71483 Myr")

    """
    table: dict[str, tuple[str, float]] = {}
    if coefs is not None:
        with open_h5(coefs) as f:
            table = read_units(f)
    # Scaled astropy units, so the arithmetic below is float64 with x64 off.
    in_file = {
        name: apu.Unit(value) * u.unit(unit)
        for name, (unit, value) in table.items()
        if name in ("length", "mass", "time", "velocity") and unit != "none"
    }
    given = {
        k: _as_unit(v) for k, v in (("length", length), ("mass", mass)) if v is not None
    }
    if both := sorted(given.keys() & in_file.keys()):
        msg = (
            f"{os.fspath(coefs)!r} records the run's "  # type: ignore[arg-type]
            f"{' and '.join(f'{k} ({in_file[k]})' for k in both)}; "
            f"do not pass {'them' if len(both) > 1 else 'it'} as well."
        )
        raise ValueError(msg)
    scales = in_file | given
    if missing := sorted({"length", "mass"} - scales.keys()):
        s = len(missing) > 1
        msg = (
            f"the run's {' and '.join(missing)} {'scales are' if s else 'scale is'} "
            f"unknown. Pass {'them' if s else 'it'} to exp_units "
            f"({', '.join(f'{k}=...' for k in missing)}), and pass the result to "
            "the loader as units=."
        )
        raise ValueError(msg)

    L, M = scales["length"], scales["mass"]
    if "time" in scales:
        T = scales["time"]
    else:
        if "velocity" in scales:
            t = 1 * L / scales["velocity"]
        else:
            t = (gravity(table) * L**3 / (G * M)) ** 0.5
        T = apu.Unit(t.to_value("Myr")) * apu.Myr
    return u.unitsystem(L, M, T, u.unit("rad"))


def run_units(
    coefs: Path, units: Any, table: dict[str, tuple[str, float]], /
) -> u.AbstractUnitSystem:
    """Return the run's units: the file's, or `units` if they agree with it.

    `table` is the file's `Units` dataset, from `read_units`.
    """
    if units is None:
        return exp_units(coefs)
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
    return units


def read_series(
    f: h5py.File, /, snapshots: Any = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the snapshots of an EXP coefficient file, in time order.

    As in pyEXP (`SphCoefs` and `CylCoefs`, keyed by `Coefs::roundTime` in
    `expui/Coefficients.H`), the groups `snapshots/00000000` up to the root
    `count` are read (all groups if there is no `count`), times are rounded to
    8 decimals, the snapshots are sorted by time, and a later group replaces
    an earlier one at the same time.
    `snapshots` then selects among them by position, with anything that
    indexes a 1-D numpy array (an int, a slice, a sequence of ints).
    Returns the times `(nt,)` in the run's time unit, the centres `(nt, 3)`
    in its length unit, and the complex coefficients `(nt, ...)`.
    """
    if "CoefficientOutputVersion" not in f.attrs:
        msg = (
            f"{f.filename!r} has no CoefficientOutputVersion attribute. It is "
            "either a basis cache, or a coefficient file in EXP's older HDF5 "
            "layout, which is not supported: re-save it with a current pyEXP "
            "(Coefs.WriteH5Coefs)."
        )
        raise ValueError(msg)
    names = sorted(f["snapshots"])
    if "count" in f:  # groups past it are left over from an unfinished write
        names = [f"{n:08d}" for n in range(int(np.squeeze(f["count"][()])))]
    by_time = {}
    for name in names:
        t = float(np.squeeze(f["snapshots"][name].attrs["Time"]))
        by_time[math.floor(t * 1e8 + 0.5) / 1e8] = name
    times = np.array(sorted(by_time))
    if snapshots is not None:  # kept in time order, however they are given
        sel = snapshots if isinstance(snapshots, slice) else np.asarray(snapshots)
        if isinstance(sel, np.ndarray) and sel.size == 0:
            sel = slice(0)
        times = np.unique(times[sel])
    if times.size == 0:
        msg = "no snapshots selected"
        raise ValueError(msg)
    groups = [f["snapshots"][by_time[t]] for t in times]
    for g in groups:
        rot = g.attrs.get("Rotation", np.eye(3))
        if not np.allclose(rot, np.eye(3), rtol=0, atol=1e-12):
            msg = (
                f"snapshot {g.name!r} has a non-identity Rotation attribute. "
                "Rotating expansions are not supported yet: they need a "
                "time-dependent rotation about any axis in galax.potential."
            )
            raise NotImplementedError(msg)
    centers = np.array(
        [np.ravel(g.attrs.get("Center", np.zeros(3))) for g in groups], dtype=float
    )
    coefs = np.stack([g["coefficients"][()] for g in groups])
    return times, centers, coefs


def _linear_in_time(
    t: Any, times: u.AbstractQuantity, values: u.AbstractQuantity
) -> u.AbstractQuantity:
    """Interpolate `values` (time first) linearly at `t`; NaN outside `times`.

    A time within a few float32 rounding errors outside the first or last
    snapshot counts as that snapshot, so the end time given in float32 or
    converted to another unit is not NaN. The snap keeps the time derivative,
    and times inside pass through, so the derivative at an end is that of its
    segment (`jnp.clip` would halve it there).
    """
    t = u.ustrip(AllowValue, times.unit, t)
    ts = u.ustrip(times.unit, times)
    # float32's even with x64 on: galax passes a float32 time on as float64.
    tol = 4 * np.finfo(np.float32).eps * jnp.max(jnp.abs(ts))
    dt = t - jax.lax.stop_gradient(t)  # 0, with the time derivative of t
    t = jnp.where((t < ts[0]) & (t >= ts[0] - tol), ts[0] + dt, t)
    t = jnp.where((t > ts[-1]) & (t <= ts[-1] + tol), ts[-1] + dt, t)
    v = u.ustrip(values.unit, values)
    return u.Q(interpax.interp1d(t, ts, v, method="linear", extrap=False), values.unit)


def interpolate_in_time(
    times: u.AbstractQuantity, values: u.AbstractQuantity, /
) -> Any:
    """Make a parameter linear in time between `times`, NaN outside them.

    With a single time the value is constant: one snapshot is a static
    potential. The coefficients and the expansion centre both use this, as
    pyEXP does (`AllTimeAccel::evalcoefs` in `expui/BiorthBasis.cc`).
    """
    if times.shape[0] == 1:
        return values[0]
    return gp.params.Custom(func=_linear_in_time, args=(times, values))


def move_centre(
    pot: gp.AbstractPotential, times: u.AbstractQuantity, centers: np.ndarray, /
) -> gp.AbstractPotential:
    """Put the expansion at `centers` `(nt, 3)`; `pot` itself if they are all 0.

    EXP evaluates the expansion at x - Center (`computeAccel` of `Spherical`
    and `Cylindrical` in `expui/BiorthBasis.cc`), and `gp.translate`
    evaluates its base at x - translation.
    """
    if not np.any(centers):
        return pot
    centers_q = u.Q(centers, pot.units["length"])
    return gp.translate(pot, translation=interpolate_in_time(times, centers_q))  # type: ignore[no-any-return]
