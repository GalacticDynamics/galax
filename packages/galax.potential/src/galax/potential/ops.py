"""`galax.potential.ops`: operators on potentials.

Each operator takes a potential or a density and returns a potential.
"""

__all__ = ["FarField", "TidalExpansion"]

from ._src.ops import FarField, TidalExpansion
