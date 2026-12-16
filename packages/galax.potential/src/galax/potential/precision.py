"""`galax.potential.precision`: float range notes on the kernels.

Each kernel in a per-potential module notes how far its parameters can range
in a given float dtype. `fits_dtype` checks a potential against those notes.
"""

__all__ = ["Powers", "dtype_bound", "fits_dtype", "powers_of"]

from ._src.powers import Powers, dtype_bound, fits_dtype, powers_of
