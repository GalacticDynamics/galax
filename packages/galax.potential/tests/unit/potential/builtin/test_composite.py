"""Tests for the `galax.potential.` class."""

from typing import Any

import pytest

import dataclassish
import unxt as u

import galax.potential as gp
from ..test_composite import AbstractCompositePotential_Test
from galax.potential._src.builtin.milkyway import AbstractPreCompositedPotential


class AbstractSpecialCompositePotential_Test(AbstractCompositePotential_Test):
    """Test the `galax.potential.AbstractCompositePotential` class."""

    def test_init_too_many_args(
        self,
        pot_cls: type[AbstractPreCompositedPotential],
        pot_map: dict[str, Any],
    ) -> None:
        """Test that the potential raises an error when given too many arguments."""
        with pytest.raises(ValueError, match="invalid keys"):
            _ = pot_cls(
                **pot_map,
                not_expected=gp.KeplerPotential(
                    m_tot=u.Q(1, "solMass"), units="galactic"
                ),
            )

    def test_nested_replace(
        self, pot_cls: type[AbstractPreCompositedPotential]
    ) -> None:
        """Nested `dataclassish.replace` updates one component, keeps the rest."""
        pot = pot_cls(
            units="si",
            constants={"G": u.Q(1.0, "m3/(kg s2)")},
            bulge={"m_tot": u.Q(7e10, "Msun")},  # not the default
        )
        m_tot = u.Q(4.1e10, "Msun")

        new = dataclassish.replace(pot, {"disk": {"m_tot": m_tot}})

        assert type(new) is pot_cls
        assert new.units == pot.units
        assert new.constants == pot.constants
        assert new["disk"].m_tot(0) == m_tot
        for k in set(pot) - {"disk"}:
            assert new[k] == pot[k]
