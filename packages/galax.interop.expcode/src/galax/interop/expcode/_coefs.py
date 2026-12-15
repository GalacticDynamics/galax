"""What every EXP coefficient file holds: units and a series of snapshots.

The layout is EXP's (`expui/Coefficients.cc`: `Coefs::WriteH5Units`,
`SphCoefs::SphCoefs(HighFive::File&)` and `SphCoefs::WriteH5Times`). The root
holds the attributes `lmax`, `nmax`, `scale`, `geometry` and
`CoefficientOutputVersion` and an optional `Units` dataset. Each group
`snapshots/<8-digit index>` holds the attributes `Time`, `Center` and
`Rotation` and the complex dataset `coefficients`.
"""

__all__ = [
    "Series",
    "centre_translation",
    "exp_units",
    "interpolate_in_time",
    "open_h5",
    "read_gravity",
    "read_series",
    "text",
]

import os

from typing import Any, NamedTuple

import h5py
import interpax
import numpy as np
from astropy.constants import G as _G

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.potential as gp

Path = str | os.PathLike[str]


def text(x: Any, /) -> str:
    """Return an HDF5 string attribute as `str`, fixed- or variable-length."""
    return x.decode() if isinstance(x, bytes) else str(x)


def open_h5(path: Path, /) -> h5py.File:
    """Open an EXP HDF5 file for reading, refusing EXP's native binary format."""
    if not h5py.is_hdf5(path):
        msg = (
            f"{os.fspath(path)!r} is not an HDF5 file. EXP's native binary "
            "format is not supported: convert it to HDF5 with pyEXP first."
        )
        raise ValueError(msg)
    return h5py.File(path, "r")


def _units_table(f: h5py.File, /) -> dict[str, tuple[str, float]]:
    """Read the `Units` dataset as `{name: (unit, value)}`, empty when absent.

    EXP stores canonical names (`length`, `mass`, `time`, `velocity`, `G`) and
    `"none"` for a unit it was not told. Values are float32; going through
    `str` gives the decimal that was written (`4.30091e-06`) rather than its
    float32 neighbour.
    """
    if "Units" not in f:
        return {}
    return {
        text(row["name"]): (text(row["unit"]), float(str(row["value"])))
        for row in f["Units"][()]
    }


def read_gravity(f: h5py.File, /) -> float:
    """Return the gravitational constant in the run's units, 1 unless `Units` says."""
    return _units_table(f).get("G", ("none", 1.0))[1]


def _as_unit(q: u.AbstractQuantity, /) -> u.AbstractUnit:
    """Turn a quantity into a scaled unit, `Q(1e10, "Msun")` into `1e10 Msun`."""
    return u.unit(f"{float(u.ustrip(q.unit, q))!r} {q.unit}")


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
        An EXP HDF5 coefficient file. The scales are read from its `Units`
        dataset, when it records them. EXP's N-body code writes `"none"`
        there, and then `length` and `mass` must be given.
    length, mass
        The run's length and mass scales, for files that do not record them.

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
            table = _units_table(f)
    in_file = {
        name: u.Q(value, unit)
        for name, (unit, value) in table.items()
        if name in ("length", "mass", "time", "velocity") and unit != "none"
    }
    given = {k: v for k, v in (("length", length), ("mass", mass)) if v is not None}
    if given and {"length", "mass"} & in_file.keys():
        msg = (
            f"{os.fspath(coefs)!r} records its units "  # type: ignore[arg-type]
            f"({ {k: str(v) for k, v in in_file.items()} }); "
            "do not pass length or mass as well."
        )
        raise ValueError(msg)
    scales = in_file | {k: u.Q.from_(v) for k, v in given.items()}
    if missing := sorted({"length", "mass"} - scales.keys()):
        msg = (
            f"the run's {' and '.join(missing)} scale is unknown: the file does "
            "not record it, so pass length= and mass=."
        )
        raise ValueError(msg)

    L, M = scales["length"], scales["mass"]
    if "time" in scales:
        T = scales["time"]
    elif "velocity" in scales:
        T = (L / scales["velocity"]).uconvert("Myr")
    else:
        g = table.get("G", ("none", 1.0))[1]
        G = u.Q(_G.to_value("kpc3 / (Msun Myr2)"), "kpc3 / (Msun Myr2)")
        T = jnp.sqrt(g * L**3 / (G * M)).uconvert("Myr")
    return u.unitsystem(_as_unit(L), _as_unit(M), _as_unit(T), u.unit("rad"))


class Series(NamedTuple):
    """The snapshots of a coefficient file, in time order."""

    times: np.ndarray  # (nt,), in the run's time unit
    centers: np.ndarray  # (nt, 3), in the run's length unit
    coefs: np.ndarray  # (nt, *coefficient shape), complex


def read_series(f: h5py.File, /, snapshots: Any = None) -> Series:
    """Read the snapshots of an EXP coefficient file.

    `snapshots` selects snapshots by position in the file, with anything
    that indexes a 1-D numpy array (an int, a slice, a sequence of ints).
    """
    if "CoefficientOutputVersion" not in f.attrs:
        msg = (
            f"{f.filename!r} has no CoefficientOutputVersion attribute, so it is "
            "in EXP's older HDF5 layout, which is not supported. Re-save it with "
            "a current pyEXP (Coefs.WriteH5Coefs)."
        )
        raise ValueError(msg)
    names = np.asarray(sorted(f["snapshots"]))
    names = np.atleast_1d(names if snapshots is None else names[snapshots])
    if names.size == 0:
        msg = "no snapshots selected"
        raise ValueError(msg)
    groups = [f["snapshots"][name] for name in names]
    for g in groups:
        rot = g.attrs.get("Rotation", np.eye(3))
        if not np.allclose(rot, np.eye(3), rtol=0, atol=1e-12):
            msg = (
                f"snapshot {g.name!r} has a non-identity Rotation attribute. "
                "Rotating expansions are not supported yet: they need a "
                "time-dependent rotation in galax.potential."
            )
            raise NotImplementedError(msg)
    times = np.array([float(np.squeeze(g.attrs["Time"])) for g in groups])
    if np.any(np.diff(times) <= 0):
        msg = f"the snapshot times must increase strictly, got {times}"
        raise ValueError(msg)
    centers = np.array(
        [np.ravel(g.attrs.get("Center", np.zeros(3))) for g in groups], dtype=float
    )
    coefs = np.stack([g["coefficients"][()] for g in groups])
    return Series(times, centers, coefs)


def _linear_in_time(t: Any, times: u.AbstractQuantity, values: Any) -> Any:
    """Interpolate `values` (time first) linearly at `t`; NaN outside `times`."""
    unit = times.unit
    return interpax.interp1d(
        u.ustrip(AllowValue, unit, t),
        u.ustrip(unit, times),
        values,
        method="linear",
        extrap=False,
    )


def interpolate_in_time(times: u.AbstractQuantity, values: np.ndarray, /) -> Any:
    """Make a parameter linear in time between `times`, NaN outside them.

    With a single time the value is constant: one snapshot is a static
    potential.
    """
    if times.shape[0] == 1:
        return jnp.asarray(values[0])
    return gp.params.Custom(func=_linear_in_time, args=(times, jnp.asarray(values)))


def centre_translation(
    times: np.ndarray, centers: np.ndarray, units: u.AbstractUnitSystem, /
) -> Any:
    """Make the expansion centre a galax translation, or `None` at the origin.

    EXP evaluates an expansion at `x - Center` (`Spherical::computeAccel` in
    `expui/BiorthBasis.cc`), and `galax.potential.TranslatedPotential`
    evaluates its base at `x - translation`, so the centre is the
    translation as it is. Between snapshots it is linear in time, like the
    coefficients, and NaN outside them.
    """
    if not np.any(centers):
        return None
    if len(times) == 1:
        return u.Q(centers[0], units["length"])
    path = interpax.Interpolator1D(
        jnp.asarray(times), jnp.asarray(centers), method="linear", extrap=False
    )
    return gp.params.TimeDependentTranslationParameter(translation=path, units=units)
