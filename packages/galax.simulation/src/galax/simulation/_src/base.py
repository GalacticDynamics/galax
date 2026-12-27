"""The times and results of a simulation, and the class every simulation extends."""

__all__ = ["AbstractSimulation", "Info", "Path", "Result", "Span"]

import abc

from jaxtyping import Array, Bool, Float, PRNGKeyArray
from typing import Any

import equinox as eqx
import jax.numpy as jnp

import unxt as u
from unxt.quantity import AllowValue


class Span(eqx.Module):
    """The times a simulation covers.

    All three times are values, so new times of the same type and unit do not
    compile a jitted simulation again.

    Parameters
    ----------
    start
        The time the galaxies are followed from. A Quantity, or a number in the
        simulation's time unit, like the other two.
    today
        The time of the observations, which is when the positions and velocities
        in a simulation's parameters hold.
    end
        The time the simulation ends. By default this is `today`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.simulation as gsim

    The last 3 Gyr:

    >>> span = gsim.Span(u.Q(-3, "Gyr"))
    >>> span.ustrip(u.unitsystem("galactic")).start.round(3)
    Array(-3000., dtype=float64)

    """

    start: Any
    today: Any
    end: Any

    def __init__(self, start: Any, today: Any = 0.0, end: Any = None) -> None:
        # Leaves that keep their unit in `jax.jit`, unlike an astropy Quantity,
        # and that `equinox.filter_jit` traces, unlike a Python number.
        start, today, end = (
            u.Q.from_(t) if hasattr(t, "unit") else jnp.asarray(t)
            for t in (start, today, today if end is None else end)
        )
        self.start = start
        self.today = today
        self.end = end

    def ustrip(self, units: u.AbstractUnitSystem, /) -> "Span":
        """Return the span with its times as floating-point arrays in `units`.

        Examples
        --------
        >>> import unxt as u
        >>> import galax.simulation as gsim

        >>> span = gsim.Span(u.Q(-1, "Gyr"), end=u.Q(100, "Myr"))
        >>> span.ustrip(u.unitsystem("galactic")).end
        Array(100., dtype=float64)

        """

        def strip(t: Any) -> Array:
            t = u.ustrip(AllowValue, units["time"], t)
            return jnp.asarray(t, dtype=jnp.result_type(float, t))

        return Span(strip(self.start), strip(self.today), strip(self.end))


class Info(eqx.Module):
    """How a simulation went.

    Parameters
    ----------
    ok
        Whether every solve succeeded. The paths of a solve that failed are NaN.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import galax.simulation as gsim

    >>> gsim.Info(ok=jnp.array(True)).ok
    Array(True, dtype=bool)

    """

    ok: Bool[Array, ""]


class Path(eqx.Module):
    """The path of one group, as arrays in the simulation's units.

    Parameters
    ----------
    t
        The times.
    q
        The positions, with one row per time. A group of N objects has an axis
        of length N after the time axis.
    p
        The velocities, with the shape of `q`.

    Examples
    --------
    Two clusters at one time:

    >>> import jax.numpy as jnp
    >>> import galax.simulation as gsim

    >>> path = gsim.Path(t=jnp.zeros(1), q=jnp.ones((1, 2, 3)), p=jnp.zeros((1, 2, 3)))
    >>> path.q.shape
    (1, 2, 3)

    """

    t: Float[Array, "S"]
    q: Float[Array, "S *N 3"]
    p: Float[Array, "S *N 3"]


class Result(eqx.Module):
    """What a simulation returns.

    Parameters
    ----------
    groups
        The path of each group, by name. `result[name]` looks one up.
    hosts
        The table of the massive groups' paths, which a later simulation can
        read, or None when there are no massive groups.
    info
        Whether the simulation succeeded.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import galax.simulation as gsim

    >>> path = gsim.Path(t=jnp.zeros(1), q=jnp.ones((1, 3)), p=jnp.zeros((1, 3)))
    >>> result = gsim.Result({"lmc": path}, hosts=None, info=gsim.Info(jnp.array(True)))
    >>> result["lmc"].q
    Array([[1., 1., 1.]], dtype=float64)

    """

    groups: dict[str, Path]
    hosts: Any
    info: Info

    def __getitem__(self, name: str) -> Path:
        """Return the path of the group called `name`."""
        if name not in self.groups:
            msg = f"no group {name!r}; the groups are {sorted(self.groups)}"
            raise KeyError(msg)
        return self.groups[name]


class AbstractSimulation(eqx.Module):
    """The interface of every simulation.

    - The object is configuration: names, solvers and choices, all static. So
      `jax.jit` compiles it once and runs it for any parameters.
    - Everything that a fit could vary, and every large array, is an argument:
      `params`, the times and `hosts`.
    - A bad parameter value gives NaN and a false `Info.ok`. It never raises, so
      a sampler can reject the point. Wrong names, shapes and configurations
      raise when the object is built or first traced.

    Examples
    --------
    A star that moves in a straight line:

    >>> import equinox as eqx
    >>> import jax.numpy as jnp
    >>> import galax.simulation as gsim

    >>> class Drift(gsim.AbstractSimulation):
    ...     def init(self, params, span, *, key=None, hosts=None):
    ...         return span.today, params["q"], params["p"]
    ...
    ...     def step(self, params, state, t1, *, hosts=None):
    ...         t, q, p = state
    ...         q = q + (t1 - t) * p
    ...         return (t1, q, p), gsim.Info(ok=jnp.isfinite(q).all())
    ...
    ...     def run(
    ...         self, params, span, *, ts=None, key=None, hosts=None, state=None
    ...     ):
    ...         state = self.init(params, span) if state is None else state
    ...         (t, q, p), info = self.step(params, state, span.start)
    ...         path = gsim.Path(jnp.array([t]), q[None], p[None])
    ...         return gsim.Result({"star": path}, None, info)

    >>> params = {"q": jnp.array([8.0, 0, 0]), "p": jnp.array([0.0, 0.2, 0])}
    >>> Drift().run(params, gsim.Span(-10.0))["star"].q
    Array([[ 8., -2.,  0.]], dtype=float64)

    """

    @abc.abstractmethod
    def init(
        self,
        params: Any,
        span: Span,
        *,
        key: PRNGKeyArray | None = None,
        hosts: Any = None,
    ) -> Any:
        """Return the state at the start of the integration."""

    @abc.abstractmethod
    def step(
        self, params: Any, state: Any, t1: Any, *, hosts: Any = None
    ) -> tuple[Any, Info]:
        """Return the state at `t1`, and how the step went."""

    @abc.abstractmethod
    def run(
        self,
        params: Any,
        span: Span,
        *,
        ts: Any = None,
        key: PRNGKeyArray | None = None,
        hosts: Any = None,
        state: Any = None,
    ) -> Result:
        """Cover the span and return the result.

        `ts` are the output times, `hosts` is the table of an earlier
        simulation, and `state` replaces the call to `init`.
        """
