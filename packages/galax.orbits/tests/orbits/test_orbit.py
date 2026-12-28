"""Test :class:`~galax.orbits._src`."""

from typing import override

import jax.random as jr
import pytest
from plum import convert

import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.orbits as go
import galax.orbits.custom_types as gt
import galax.potential as gp
from .test_contract import AbstractBasicPhaseSpaceCoordinate_Test, getkeys


class TestOrbit(AbstractBasicPhaseSpaceCoordinate_Test[go.Orbit]):
    """Test :class:`~galax.coordinates.PhaseSpaceCoordinate`."""

    @pytest.fixture(scope="class")
    def w_cls(self) -> type[go.Orbit]:
        """Return the class of a phase-space position."""
        return go.Orbit

    @pytest.fixture(scope="class")
    def potential(self) -> gp.AbstractPotential:
        """Return a potential."""
        return gp.MilkyWayPotential()

    def make_w(
        self, w_cls: type[go.Orbit], shape: gt.Shape, potential: gp.AbstractPotential
    ) -> go.Orbit:
        """Return a phase-space position."""
        _, subkeys = getkeys(3)

        q = u.Q(jr.normal(next(subkeys), (*shape, 3)), "kpc")
        p = u.Q(jr.normal(next(subkeys), (*shape, 3)), "km/s")
        t = u.Q(jr.normal(next(subkeys), shape[-1:]), unit=potential.units["time"])
        return w_cls(
            q=q,
            p=p,
            t=t,
            interpolant=None,
            frame=gc.frames.simulation_frame,
        )

    @pytest.fixture
    def w(
        self, w_cls: type[go.Orbit], shape: gt.Shape, potential: gp.AbstractPotential
    ) -> go.Orbit:
        """Return a phase-space position."""
        return self.make_w(w_cls, shape, potential=potential)

    # ===============================================================

    def test_t(self, w: go.Orbit) -> None:
        """Test `~galax.coordinates.AbstractPhaseSpaceCoordinate.t`."""
        assert w.t.shape == w.shape[-1:]
        assert isinstance(w.t, u.Q)
        assert u.dimension_of(w.t) == "time"

    def test_getitem_int(self, w: go.Orbit) -> None:
        """Test ``PhaseSpaceCoordinate.__getitem__``."""
        assert not isinstance(w[0], type(w))
        # The fixture's times are one shared row. On a batch, `w[0]` is the
        # first orbit at every time, so it keeps all of them.
        t = w.t if w.ndim > 1 else w.t[0]
        assert jnp.all(w[0] == gc.PhaseSpaceCoordinate(q=w.q[0], p=w.p[0], t=t))

    @override
    def test_getitem_boolarray(self, w: go.Orbit, shape: gt.Shape) -> None:
        """Test ``PhaseSpaceCoordinate.__getitem__``."""
        idx = jnp.ones(len(w.q), dtype=bool)
        idx = idx.at[::2].set(values=False)
        tidx = Ellipsis if idx.ndim < w.ndim else idx

        new = w[idx]
        assert new.shape == (int(sum(idx)), *shape[1:])
        assert jnp.array_equal(new.q, w.q[idx])
        assert jnp.array_equal(new.p, w.p[idx])
        assert jnp.array_equal(new.t, w.t[tidx])

    def test_getitem_intarray(self, w: go.Orbit, shape: gt.Shape) -> None:
        """Test ``PhaseSpaceCoordinate.__getitem__``."""
        idx = jnp.asarray([0, 2, 1])
        tidx = Ellipsis if idx.ndim < w.ndim else idx

        new = w[idx]
        # One element per index, not the count of a mask: unlike the boolean
        # case above, `sum(idx)` sums the index *values*. It happens to equal
        # `len(idx)` for this permutation, so the wrong spelling passed here.
        assert new.shape == (len(idx), *shape[1:])
        assert jnp.array_equal(new.q, w.q[idx])
        assert jnp.array_equal(new.p, w.p[idx])
        assert jnp.array_equal(new.t, w.t[tidx])

    # ===============================================================

    def test_wt(self, w: go.Orbit) -> None:
        """Test :meth:`~galax.coordinates.PhaseSpaceCoordinate.wt`."""
        usys = u.unitsystems.galactic
        wt = w.wt(units=usys)
        assert wt.shape == w.full_shape
        assert jnp.array_equal(
            wt[(*(0,) * (w.ndim - 1), slice(None), 0)], w.t.decompose(usys).value
        )
        assert jnp.array_equal(wt[..., 1:4], convert(w.q, u.Q).decompose(usys).value)
        assert jnp.array_equal(wt[..., 4:7], convert(w.p, u.Q).decompose(usys).value)
