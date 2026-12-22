"""`galax.potential.ops`: operators on potentials.

Each operator takes a potential and returns another one.
"""

__all__ = ["FarField", "TidalExpansion"]

from ._src.ops import FarField, TidalExpansion
