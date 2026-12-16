"""`exp_units`: an EXP run's unit system, from its file or from arguments."""

import numpy as np
import pytest

import unxt as u

import galax.interop.expcode as gxe

G_GALACTIC = 4.498502151469554e-12  # kpc3 / (Msun Myr2)


def _G_in(usys: u.AbstractUnitSystem) -> float:
    """Return the gravitational constant in `usys`'s units."""
    G = u.Q(G_GALACTIC, "kpc3 / (Msun Myr2)")
    unit = usys["length"] ** 3 / (usys["mass"] * usys["time"] ** 2)
    return float(u.ustrip(unit, G))


def test_units_from_arguments() -> None:
    usys = gxe.exp_units(length=u.Q(1, "kpc"), mass=u.Q(1e10, "Msun"))
    assert usys["length"] == u.unit("kpc")
    assert usys["mass"] == u.unit("1e10 Msun")
    assert _G_in(usys) == pytest.approx(1, rel=1e-12)


def test_units_from_file(make_run) -> None:
    units = [("length", "kpc", 1), ("mass", "Msun", 1e10), ("time", "none", 1)]
    run = make_run(units=[*units, ("G", "none", 1)])
    usys = gxe.exp_units(run.coefs)
    assert usys["length"] == u.unit("kpc")
    assert usys["mass"] == u.unit("1e10 Msun")
    assert _G_in(usys) == pytest.approx(1, rel=1e-12)


def test_units_velocity_and_mixed_G(make_run) -> None:
    """A pyEXP user's kpc, Msun, km/s with G = 4.30091e-6 in those units."""
    run = make_run(
        units=[
            ("length", "kpc", 1),
            ("mass", "Msun", 1),
            ("velocity", "km/s", 1),
            ("G", "mixed", 4.30091e-6),
        ]
    )
    usys = gxe.exp_units(run.coefs)
    expected = (u.Q(1, "kpc") / u.Q(1, "km/s")).uconvert("Myr")
    assert u.ustrip("Myr", u.Q(1, usys["time"])) == pytest.approx(
        float(u.ustrip("Myr", expected)), rel=1e-12
    )
    # The file's G is the gravitational constant in these units.
    assert _G_in(usys) == pytest.approx(4.30091e-6, rel=1e-5)


def test_units_conflict(make_run) -> None:
    run = make_run(units=[("length", "kpc", 1), ("mass", "Msun", 1e10)])
    with pytest.raises(ValueError, match="do not pass it as well"):
        gxe.exp_units(run.coefs, length=u.Q(1, "kpc"), mass=u.Q(1, "Msun"))


def test_units_partly_in_file(make_run) -> None:
    """A file that records the length but not the mass, with G = 0.5."""
    run = make_run(units=[("length", "kpc", 1), ("mass", "none", 1), ("G", "", 0.5)])
    with pytest.raises(ValueError, match="mass=..."):
        gxe.exp_units(run.coefs)
    usys = gxe.exp_units(run.coefs, mass=u.Q(1e10, "Msun"))
    assert usys["length"] == u.unit("kpc")
    assert _G_in(usys) == pytest.approx(0.5, rel=1e-12)


def test_units_unknown(make_run) -> None:
    """EXP's N-body code writes "none": the scales must then be given."""
    run = make_run(units=[("length", "none", 1), ("mass", "none", 1)])
    with pytest.raises(ValueError, match="length and mass"):
        gxe.exp_units(run.coefs)
    with pytest.raises(ValueError, match="mass"):
        gxe.exp_units(run.coefs, length=u.Q(1, "kpc"))
    usys = gxe.exp_units(run.coefs, length=u.Q(2, "kpc"), mass=u.Q(1, "Msun"))
    assert np.isclose(_G_in(usys), 1, rtol=1e-12)
