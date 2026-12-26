"""Operators on potentials. Private API.

See the public API in `galax.potential.ops`.
"""

__all__ = ["FarField", "TidalExpansion"]

from .farfield import FarField
from .tidal import TidalExpansion
