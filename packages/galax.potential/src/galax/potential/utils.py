"""Utilities. Semi-public API.

`potential` is the lowest subpackage that uses these, so they live here and the
portions above it and `interop` consume them from this module rather than
reaching into `_src`. `coord_dispatcher` in particular is what a separately
installed interop plugin registers against. Not exported from `galax.potential`
itself -- import the module explicitly.
"""

__all__ = [
    "asfloat",
    "cond_reverse",
    "coord_dispatcher",
    "gauss_legendre",
    "safe_vector_norm",
    "speed_of_light",
    "ustrip_float",
]

from ._src.utils import (
    asfloat,
    cond_reverse,
    coord_dispatcher,
    gauss_legendre,
    safe_vector_norm,
    speed_of_light,
    ustrip_float,
)
