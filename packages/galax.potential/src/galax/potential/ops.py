"""`galax.potential.ops`: operators on potentials.

`TidalExpansion` takes a potential and `FarField` a potential or a density,
and each returns a potential. `ZRotation`, `Translate`, `Stretch` and `ZStretch`
are coordinate operators. They are active, as in `coordinax.ops`: they move points,
and a `galax.potential.TransformedPotential` or
`galax.potential.TransformedDensity` moves a potential or a density with them.
"""

__all__ = [
    "FarField",
    "Stretch",
    "TidalExpansion",
    "Translate",
    "ZRotation",
    "ZStretch",
]

from ._src.ops import (
    FarField,
    Stretch,
    TidalExpansion,
    Translate,
    ZRotation,
    ZStretch,
)
