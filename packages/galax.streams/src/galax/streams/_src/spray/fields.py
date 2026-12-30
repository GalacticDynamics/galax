"""Orbit fields of the experimental spray simulator, on raw host-unit arrays."""

__all__: tuple[str, ...] = ()

import abc

from jaxtyping import Array
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp

import diffraxtra as dfxtra

import galax.integrate as gi
import galax.potential as gp


def _grad(pot: gp.AbstractPotential, q: Array, t: Array) -> Array:
    return gp.gradient(pot, q, t)  # type: ignore[no-any-return]


def _identity(t: Array, p: Array, args: Any) -> Array:  # noqa: ARG001
    return p


def _terms(acc: Any, vel: Any, solver: dfxtra.DiffEqSolver) -> Any:
    """Terms of ``dq/dt = vel(t, p, args)``, ``dp/dt = acc(t, q, args)``.

    `Leapfrog` takes two terms on ``(q, p)``, each of shape ``(..., 3)``; any
    other solver one term on ``w`` of shape ``(..., 6)``.
    """
    if isinstance(solver.solver, gi.Leapfrog):
        return dfx.ODETerm(vel), dfx.ODETerm(acc)
    return dfx.ODETerm(
        lambda t, w, args: jnp.concat(
            [vel(t, w[..., 3:], args), acc(t, w[..., :3], args)], axis=-1
        )
    )


class _Field(eqx.Module):
    """A host and the progenitor's potential, centred on the progenitor.

    A subclass defines ``_acc``, and ``terms`` if ``dq/dt`` is not ``p``.
    """

    host: gp.AbstractPotential
    progenitor_potential: gp.AbstractPotential | None

    def __check_init__(self) -> None:
        # The progenitor's forces are added to the host's as raw arrays.
        prog = self.progenitor_potential
        if prog is not None and prog.units != self.host.units:
            msg = "progenitor_potential must have the same unit system as potential"
            raise ValueError(msg)

    @abc.abstractmethod
    def _acc(self, t: Array, q: Array, args: Any) -> Array: ...

    def terms(self, solver: dfxtra.DiffEqSolver) -> Any:
        return _terms(self._acc, _identity, solver)


class _WholeStreamField(_Field):
    """Rows ``[progenitor, tracer_1..tracer_N]``.

    Tracers move in the host plus the progenitor potential centred on row 0;
    row 0 moves in the host. ``args["active"]`` (shape ``(N,)``) zeroes the
    derivatives of inactive tracers.
    """

    def _active(self, args: Any) -> Array:
        return jnp.concat([jnp.ones(1, bool), args["active"]])[:, None]

    def _vel(self, t: Array, p: Array, args: Any) -> Array:  # noqa: ARG002
        return jnp.where(self._active(args), p, 0.0)

    def _acc(self, t: Array, q: Array, args: Any) -> Array:
        a = -_grad(self.host, q, t)
        if self.progenitor_potential is not None:
            # An inactive tracer may sit exactly at the progenitor, where a
            # singular potential has NaN gradients that `where` would leak into
            # reverse mode (NaN * 0): evaluate it at a safe separation instead.
            on = args["active"][:, None]
            dq = jnp.where(on, q[1:] - q[0], 1.0)
            a = a.at[1:].add(-_grad(self.progenitor_potential, dq, t))
        return jnp.where(self._active(args), a, 0.0)

    def terms(self, solver: dfxtra.DiffEqSolver) -> Any:
        return _terms(self._acc, self._vel, solver)


class _CopiesField(_Field):
    """Rows ``[particle, progenitor]`` on axis -2.

    The particle moves in the host plus the progenitor potential centred on
    row 1; the progenitor moves in the host.
    """

    progenitor_potential: gp.AbstractPotential

    def _acc(self, t: Array, q: Array, args: Any) -> Array:  # noqa: ARG002
        a = -_grad(self.host, q, t)
        dq = q[..., 0, :] - q[..., 1, :]
        return a.at[..., 0, :].add(-_grad(self.progenitor_potential, dq, t))


class _TrackField(_Field):
    """Particles, on any leading axes, moving in the host plus the progenitor.

    The progenitor potential is centred on ``track(t)``, the progenitor's
    position at time ``t``.
    """

    progenitor_potential: gp.AbstractPotential
    track: Any

    def _acc(self, t: Array, q: Array, args: Any) -> Array:  # noqa: ARG002
        return -_grad(self.host, q, t) - _grad(
            self.progenitor_potential, q - self.track(t), t
        )
