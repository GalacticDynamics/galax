""":mod:`galax.orbits.plot`.

`import galax.orbits` loads the plotting backends registered under the
``galax.orbits.interop`` entry-point group, so `Orbit.plot()` works once a
backend such as `galax.interop.matplotlib` is installed.
"""

__all__ = ["plot_components"]

from ._src.plot_helper import plot_components
