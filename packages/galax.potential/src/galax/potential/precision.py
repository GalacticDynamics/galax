"""`galax.potential.precision`: float range notes on the kernels.

Each kernel in a per-potential module notes the highest powers of a length, a
mass and other units it forms. `fits_dtype` checks a potential against those
notes in a float dtype. The tests check the notes in float32.
"""

__all__ = ["Powers", "dtype_bound", "fits_dtype", "powers_of"]

from ._src.powers import Powers, dtype_bound, fits_dtype, powers_of
