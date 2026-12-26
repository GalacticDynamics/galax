"""The `Powers` note on a kernel's return annotation, and the tools that read it."""

__all__ = ("Powers", "dtype_bound", "fits_dtype", "powers_of")

import importlib
import inspect
import math
from dataclasses import dataclass

import typing
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

import quaxed.numpy as jnp
import unxt as u


@dataclass(frozen=True)
class Powers:
    """The highest powers of a length and a mass that a kernel forms.

    A kernel's return annotation carries this note, as in
    ``Annotated[gt.FloatSz0, Powers(length=2)]``. ``length`` counts the
    length parameters and the position, ``mass`` the mass parameters ``m``,
    each taken as ``G * m``, and ``other`` every other parameter with a unit,
    such as a speed or a frequency. Dimensionless parameters and angles are
    not counted. The kernel contract's Units section says what the note
    promises, how `fits_dtype` checks it, and where it stops holding.
    """

    length: int = 1
    """The highest power of a length, positions included."""

    mass: int = 1
    """The highest power of a mass."""

    other: int = 1
    """The highest power of any other parameter that has a unit."""


def noted(f: Callable[..., Any], powers: Powers | None, /) -> Callable[..., Any]:
    """Put ``powers`` on ``f``'s return annotation and return ``f``.

    A `jax.custom_jvp` takes it too, in annotations of its own: on Python 3.14
    it has none, and its ``__annotations__`` are its class's.
    """
    if powers is not None:
        ann = _own_annotations(f)
        f.__annotations__ = {
            **ann,
            "return": typing.Annotated[ann.get("return", Any), powers],
        }
    return f


def _own_annotations(f: Any, /) -> dict[str, Any]:
    """Return the annotations set on ``f`` itself, not on its class."""
    if inspect.isfunction(f):
        return typing.get_type_hints(f, include_extras=True)
    return dict(getattr(f, "__dict__", {}).get("__annotations__", {}))


def dtype_bound(dtype: Any, /) -> int:
    """Return the largest ``|log10|`` of a value raised to its power in ``dtype``.

    Two decades under the normal range, so 35 for float32 and 305 for
    float64.
    """
    fi = jnp.finfo(dtype)
    return math.floor(min(math.log10(fi.max), -math.log10(fi.tiny))) - 2


def powers_of(fn: Callable[..., Any], /) -> Powers | None:
    """Return the `Powers` note of ``fn``'s return annotation, or `None`.

    The note is read from the outermost of ``fn`` and the functions it wraps
    (``__wrapped__``) that has a return annotation of its own.
    """
    try:  # an annotation that doesn't resolve carries no note
        f = inspect.unwrap(fn, stop=lambda f: "return" in _own_annotations(f))
        ret = _own_annotations(f).get("return")
    except (NameError, TypeError):
        return None
    return next(
        (m for m in getattr(ret, "__metadata__", ()) if isinstance(m, Powers)), None
    )


def dimension_kind(unit: Any, /) -> str | None:
    """Return ``"length"``, ``"mass"``, ``"other"`` or `None` for ``unit``.

    A dimension made only of lengths, such as ``1 / length``, counts as a
    length, and one made only of masses as a mass. Dimensionless parameters
    and angles have no unit to change, so they are `None`.
    """
    unit = u.unit(unit).decompose()
    powers = {str(b): n for b, n in zip(unit.bases, unit.powers, strict=True)}
    powers.pop("rad", None)
    if not powers:
        return None
    if set(powers) == {"m"}:
        return "length"
    if set(powers) == {"kg"}:
        return "mass"
    return "other"


def axis_stretch(pot: Any, params: dict[str, Any], /) -> float:
    """How far ``pot``'s axis ratios stretch a length, as a factor of at least 1.

    A potential lists its axis ratios in ``_axis_ratios``. The kernels form
    ``z / q``, and the density factors such as ``1 / (q1 q2)``, so each ratio
    stretches a length by ``max(q, 1 / q)`` and the factors multiply.
    """
    stretch = 1.0
    for k in getattr(type(pot), "_axis_ratios", ()):
        q = np.abs(np.ravel(np.asarray(params[k], np.float64)))
        with np.errstate(divide="ignore"):  # a ratio of 0 stretches without end
            stretch *= max(q.max(), 1 / q.min())
    return stretch


def _value_ranges(
    pot: Any, t: Any, r_min: float, r_max: float, /
) -> Iterator[tuple[str, str, str, float, float]]:
    """``(name, kind, dimension, smallest, largest |value|)`` for the note check.

    Exact zeros are left out, except for ``G``. A NaN or infinite value is
    returned as both ends, so the check reports it. The radii are also checked
    stretched by the axis ratios, as `axis_stretch` gives.
    """
    dims = {k: f.dimensions for k, f in type(pot).param_objs.items()}
    params = pot.params(t)
    rows = [("r_min", "length", "length", r_min), ("r_max", "length", "length", r_max)]
    if (stretch := axis_stretch(pot, params)) != 1.0:
        rows.append(("r_min / axis stretch", "length", "length", r_min / stretch))
        rows.append(("r_max * axis stretch", "length", "length", r_max * stretch))
    for k, v in params.items():
        if k == "G":
            rows.append((k, "G", "G", v))
        elif (kind := dimension_kind(pot.units[dims[k]])) is not None:
            rows.append((k, kind, str(dims[k]), v))
    for name, kind, label, value in rows:
        a = np.abs(np.ravel(np.asarray(value, np.float64)))
        bad = a[~np.isfinite(a)]
        a = a if kind == "G" else a[a > 0]
        if bad.size:
            yield name, kind, label, bad[0], bad[0]
        elif a.size:
            yield name, kind, label, a.min(), a.max()


def _largest_logs(
    ranges: list[tuple[str, str, str, float, float]], g: float, /
) -> dict[str, tuple[float, str]]:
    """Largest ``|log10|`` of each kind of value, and the value that sets it.

    A mass is taken as ``G * m``.
    """
    worst: dict[str, tuple[float, str]] = {}
    for key, kind, _, lo, hi in ranges:
        if kind == "G":
            continue
        what, scale = (f"G * {key}", g) if kind == "mass" else (key, 1.0)
        x = max(scale * lo, scale * hi, key=lambda v: abs(math.log10(v)))
        d = abs(math.log10(x))
        if d > worst.get(kind, (-1.0, ""))[0]:
            worst[kind] = (d, f"{what} = {x:.1e}")
    return worst


G_RANGE = (1e-13, 1e3)
"""The values of ``G`` the notes are tested at, from galactic to N-body units."""


def fits_dtype(
    pot: Any, dtype: Any, r_min: float, r_max: float, /, *, t: Any = 0.0
) -> dict[str, str | None]:
    """Check ``pot``'s values against the notes of its module's kernels.

    For each kernel with a `Powers` note in ``galax.potential.<name>``, the
    value is `None` when ``pot`` fits the note in ``dtype``, and otherwise a
    sentence saying why not. It fits when every parameter of ``pot.params(t)``
    with a unit is a normal number of ``dtype``, ``G`` is between 1e-13 and 1e3,
    and ``k_L * L + k_M * M + k_O * O <= dtype_bound(dtype)``. ``L``, ``M`` and
    ``O`` are the largest ``|log10|`` of the lengths (with ``r_min`` and
    ``r_max``), of ``G * m`` for the masses, and of the other values with a
    unit, and ``k`` are the note's powers. The radii are bare numbers in
    ``pot.units``, checked like the parameters; a radius of 0 is skipped, so
    with ``r_min = 0`` no radius below ``r_max`` is checked: pass the smallest
    nonzero radius you evaluate. The kernels form ``z / q`` with a potential's
    axis ratios, so the radii are also checked stretched by them: ``r_min``
    divided, and ``r_max`` multiplied, by the product of ``max(q, 1 / q)`` over
    the ratios. A parameter other than ``G`` of exactly 0 is skipped too, so
    build ``pot`` with x64 on: in float32 storage a parameter that underflowed
    reads as 0. Only arithmetic: nothing is compiled or evaluated. In float64
    some kernels lose accuracy near the edge of the budget while this says
    they fit; see the kernel contract's Units section.

    Raises `TypeError` when ``pot`` has no such module, as composites don't,
    or when no kernel of the module has a note, as for SCF.
    """
    name = type(pot).__name__.removesuffix("Potential").lower()
    try:
        module = importlib.import_module(f"galax.potential.{name}")
    except ModuleNotFoundError:
        msg = f"{type(pot).__name__} has no kernel module galax.potential.{name}"
        raise TypeError(msg) from None
    bound, fi = dtype_bound(dtype), jnp.finfo(dtype)
    ranges = list(_value_ranges(pot, t, r_min, r_max))
    g = next((hi for key, *_, hi in ranges if key == "G"), 1.0)
    problems = [
        f"{key} = {lo if not fi.tiny <= lo else hi:.1e} ({label})"
        f" is not a normal {np.dtype(dtype)} number"
        for key, _, label, lo, hi in ranges
        if not fi.tiny <= lo <= hi <= fi.max
    ]
    if not G_RANGE[0] * (1 - 1e-9) <= g <= G_RANGE[1] * (1 + 1e-9):
        problems.append(
            f"G = {g:.1e} is outside the tested range"
            f" {G_RANGE[0]:.0e}..{G_RANGE[1]:.0e}"
        )
    problem = problems[0] if problems else None
    worst = _largest_logs(ranges, g) if problem is None else {}
    out: dict[str, str | None] = {}
    for fn_name in module.__all__:
        powers = powers_of(getattr(module, fn_name))
        if powers is None:
            continue
        terms = [
            (getattr(powers, kind), *worst[kind])
            for kind in ("length", "mass", "other")
            if kind in worst
        ]
        total = sum(k * d for k, d, _ in terms)
        out[fn_name] = problem
        if problem is None and total > bound + 1e-9:
            sums = " + ".join(f"{k} * {d:.1f} ({what})" for k, d, what in terms)
            out[fn_name] = f"{sums} = {total:.1f} is over {bound}"
    if not out:
        msg = f"galax.potential.{name} has no kernel with a Powers note"
        raise TypeError(msg)
    return out
