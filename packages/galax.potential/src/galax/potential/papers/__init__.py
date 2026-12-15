"""`galax.potential.papers`: potentials set up as in published papers.

Each function is named for its paper's DOI, so ``10.1093/mnras/stad551`` is
``doi_10_1093_mnras_stad551``; the documentation has the rule and a table.
"""

# This package builds on `galax.potential._src`; nothing in `_src` imports it.

__all__ = [
    "doi_10_1093_mnras_stad551",
    "doi_10_1093_mnrasl_slac046",
    "doi_10_1111_j_1365_2966_2007_12746_x",
]

from ._doi_10_1093_mnras_stad551 import doi_10_1093_mnras_stad551
from ._doi_10_1093_mnrasl_slac046 import doi_10_1093_mnrasl_slac046
from ._doi_10_1111_j_1365_2966_2007_12746_x import doi_10_1111_j_1365_2966_2007_12746_x
