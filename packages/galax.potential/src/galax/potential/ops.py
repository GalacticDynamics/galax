"""`galax.potential.ops`: operators on potentials.

`TidalExpansion` takes a potential and `FarField` a potential or a density,
and each returns a potential. `Stretch` and `ZStretch` are coordinate operators: they move points,
and a `galax.potential.TransformedPotential` or
`galax.potential.TransformedDensity` applies them to a potential or a density.
"""

__all__ = ["FarField", "Stretch", "TidalExpansion", "ZStretch"]

from ._src.ops import FarField, Stretch, TidalExpansion, ZStretch
