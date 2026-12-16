"""Type hints for `galax.streams`. Private API.

As indicated by `__all__`, this module does not export any names. The type hints
defined here may be changed or removed without notice.

Notes
-----
- "Bt" stands for "batch", which in `jaxtyping` is '#batch'.
- "BBt" stands for broadcast batchable, which in `jaxtyping` is '*#batch'.
- "Sz<X>" stands for the shape, which is the primary (not batch) shape.
  For example, "Sz3" is a 3-vector and "Sz33" is a 3x3 matrix.
- "Qu" stands for `unxt.quantity.AbstractQuantity`.

"""

__all__: tuple[str, ...] = ()

from jaxtyping import Real, ScalarLike
from typing import TypeAlias

from galax.coordinates.custom_types import (
    BBtFloatQuSz0 as BBtFloatQuSz0,
    BBtQuSz0 as BBtQuSz0,
    FloatQuSz0 as FloatQuSz0,
    QuSzTime as QuSzTime,
    Shape as Shape,
    Sz6 as Sz6,
    SzN as SzN,
)
from galax.orbits.custom_types import (
    BtSz6 as BtSz6,
    IntSz0 as IntSz0,
    Parr as Parr,
    Qarr as Qarr,
    QParr as QParr,
    QuSz0 as QuSz0,
    SzTime as SzTime,
)
from galax.potential.custom_types import (
    BBtQorVSz0 as BBtQorVSz0,
    BBtQuSz3 as BBtQuSz3,
    BBtSz0 as BBtSz0,
    BBtSz3 as BBtSz3,
    BtQuSz0 as BtQuSz0,
    LikeSz0 as LikeSz0,
    QuSz3 as QuSz3,
    Sz0 as Sz0,
    Sz3 as Sz3,
)

RealScalarLike: TypeAlias = Real[ScalarLike, ""]
