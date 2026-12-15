"""The `Powers` note on a kernel's return annotation, and the tools that read it."""

__all__ = ("Powers", "dtype_bound", "powers_of")

import math
from dataclasses import dataclass

import typing
from collections.abc import Callable
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Powers:
    """The highest powers of a length and a mass that a kernel forms.

    A kernel's return annotation carries this note, as in
    ``Annotated[gt.FloatSz0, Powers(length=2)]``. ``length`` counts the
    length parameters and the position, ``mass`` the mass parameters, and
    ``other`` every other parameter with a unit, such as a speed or a
    frequency. Dimensionless parameters are not counted.

    The kernel matches float64 in a dtype when every value ``x`` of a
    dimension with power ``k`` is 0 or has ``k * |log10 |x|| <= B``, where
    ``B`` is `dtype_bound` of that dtype, and ``G`` and the result are in the
    normal range of the dtype. The tests check each note at that edge.
    """

    length: int = 1
    """The highest power of a length, positions included."""

    mass: int = 1
    """The highest power of a mass."""

    other: int = 1
    """The highest power of any other parameter that has a unit."""


def dtype_bound(dtype: Any, /) -> int:
    """Return the largest ``|log10|`` of a value raised to its power in ``dtype``.

    Two decades under the normal range, so 35 for float32 and 305 for
    float64.
    """
    fi = np.finfo(dtype)
    return math.floor(min(math.log10(fi.max), -math.log10(fi.tiny))) - 2


def powers_of(fn: Callable[..., Any], /) -> Powers | None:
    """Return the `Powers` note of ``fn``'s return annotation, or `None`."""
    try:
        ret = typing.get_type_hints(fn, include_extras=True).get("return")
    except (NameError, TypeError):
        return None
    return next(
        (m for m in getattr(ret, "__metadata__", ()) if isinstance(m, Powers)), None
    )
