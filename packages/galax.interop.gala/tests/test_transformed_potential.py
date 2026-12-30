"""Round trips of translated and rotated potentials between gala and galax."""

import astropy.units as apyu
import gala.potential as galap
import numpy as np
import pytest
from gala.units import galactic
from scipy.spatial.transform import Rotation

import coordinax as cx
import unxt as u

import galax.potential as gp

RTOL = 1e-8  # float64 on both sides

ORIGIN = [1.0, -2.0, 0.5]
ROT = Rotation.from_euler("zxz", [0.4, 0.7, -0.3]).as_matrix()
XYZ = np.array([[3.0, 1.0, -1.0], [0.5, 2.0, 2.0], [-4.0, 3.0, 1.0]])
T0 = u.Q(0.0, "Myr")

# A triaxial-ish base, so a wrong rotation or origin changes the values.
BAR = {"m": 1e10, "a": 4, "b": 1, "c": 0.5, "alpha": 0.3}


def _gala_pot(**kw: object) -> galap.PotentialBase:
    return galap.LongMuraliBarPotential(**BAR, units=galactic, **kw)


def _galax_pot() -> gp.AbstractPotential:
    return gp.LongMuraliBarPotential(
        m_tot=u.Q(1e10, "Msun"),
        a=u.Q(4, "kpc"),
        b=u.Q(1, "kpc"),
        c=u.Q(0.5, "kpc"),
        alpha=u.Q(0.3, "rad"),
        units="galactic",
    )


def _assert_same_field(gala_pot: galap.PotentialBase, galax_pot: gp.AbstractPotential):
    """Potential and gradient agree at a few points."""
    q = u.Q(XYZ, "kpc")
    got = galax_pot.potential(q, T0).ustrip("kpc2 / Myr2")
    want = gala_pot.energy(XYZ.T * apyu.kpc).to_value("kpc2 / Myr2")
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=0)

    got = galax_pot.gradient(q, T0).ustrip("kpc / Myr2")
    want = gala_pot.gradient(XYZ.T * apyu.kpc).to_value("kpc / Myr2").T
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=1e-14)


GALA_KWARGS = {
    "offset": {"origin": ORIGIN},
    "rotation": {"R": ROT},
    "both": {"origin": ORIGIN, "R": ROT},
}


@pytest.mark.parametrize("kw", GALA_KWARGS.values(), ids=GALA_KWARGS.keys())
def test_gala_to_galax_to_gala(kw: dict[str, object]) -> None:
    """Gala -> galax -> gala returns the same origin, R and field."""
    gala_pot = _gala_pot(**kw)
    back = gp.io.convert_potential(
        gp.io.GalaLibrary, gp.io.convert_potential(gp.io.GalaxLibrary, gala_pot)
    )

    np.testing.assert_allclose(back.origin, gala_pot.origin, rtol=RTOL, atol=1e-14)
    if gala_pot.R is None:
        assert back.R is None
    else:
        np.testing.assert_allclose(back.R, gala_pot.R, rtol=RTOL, atol=1e-14)
    _assert_same_field(gala_pot, gp.io.convert_potential(gp.io.GalaxLibrary, back))


# x -> R x + o, so gala's `origin` is `o` and its `R` is `R.T`.
_TRANS = cx.ops.GalileanSpatialTranslation.from_(ORIGIN, "kpc")
_ROT = cx.ops.GalileanRotation(ROT)
ROT2 = Rotation.from_euler("xyz", [0.2, -0.5, 1.1]).as_matrix()
_ROT2 = cx.ops.GalileanRotation(ROT2)
GALAX_OPS = {
    "identity": (cx.ops.Identity(), [0, 0, 0], None),
    "offset": (_TRANS, ORIGIN, None),
    "rotation": (_ROT, [0, 0, 0], ROT.T),
    "rotation_then_offset": (_ROT | _TRANS, ORIGIN, ROT.T),
    # translation first: x -> R (x + o) = R x + R o
    "offset_then_rotation": (_TRANS | _ROT, ROT @ ORIGIN, ROT.T),
    # x -> R2 (R x), so gala's R is (R2 R).T
    "two_rotations": (_ROT | _ROT2, [0, 0, 0], (ROT2 @ ROT).T),
    # 1000 pc is 1 kpc
    "offset_in_pc": (
        cx.ops.GalileanSpatialTranslation.from_([1000.0, -2000.0, 500.0], "pc"),
        ORIGIN,
        None,
    ),
    "translate": (
        gp.ops.Translate(u.Q([1000.0, -2000.0, 500.0], "pc")),
        ORIGIN,
        None,
    ),
}


@pytest.mark.parametrize(
    ("xop", "origin", "R"), GALAX_OPS.values(), ids=GALAX_OPS.keys()
)
def test_galax_to_gala(xop: cx.ops.AbstractOperator, origin: object, R: object) -> None:
    """A transformed galax potential converts to gala's origin and R."""
    xpot = gp.TransformedPotential(_galax_pot(), xop)
    gala_pot = gp.io.convert_potential(gp.io.GalaLibrary, xpot)

    np.testing.assert_allclose(gala_pot.origin, origin, rtol=RTOL, atol=1e-14)
    if R is None:
        assert gala_pot.R is None
    else:
        np.testing.assert_allclose(gala_pot.R, R, rtol=RTOL, atol=1e-14)
    _assert_same_field(gala_pot, xpot)


def test_nested_and_composite_transformations() -> None:
    """Transforms stack, and apply to every component of a composite."""
    inner = gp.TransformedPotential(_galax_pot(), _TRANS)
    outer = gp.TransformedPotential(inner, _ROT)
    _assert_same_field(gp.io.convert_potential(gp.io.GalaLibrary, outer), outer)

    comp = gp.CompositePotential(
        bar=inner,
        halo=gp.HernquistPotential(
            m_tot=u.Q(1e11, "Msun"), r_s=u.Q(8, "kpc"), units="galactic"
        ),
    )
    xcomp = gp.TransformedPotential(comp, _ROT | _TRANS)
    _assert_same_field(gp.io.convert_potential(gp.io.GalaLibrary, xcomp), xcomp)


@pytest.mark.parametrize(
    "op",
    [
        cx.ops.GalileanBoost.from_([0, 200, 0], "km/s"),
        cx.ops.GalileanTranslation.from_([1_000, 0, 0, 0], "kpc"),
        _ROT | cx.ops.GalileanBoost.from_([0, 200, 0], "km/s"),
        gp.ops.Translate(lambda t: u.Q([1.0, 0, 0], "kpc/Myr") * t),
    ],
    ids=["boost", "time_translation", "pipe_with_boost", "moving"],
)
def test_unsupported_transformation_raises(op: cx.ops.AbstractOperator) -> None:
    """Operators gala cannot express raise rather than convert silently."""
    xpot = gp.TransformedPotential(_galax_pot(), op)
    with pytest.raises(TypeError, match="can only be translated"):
        gp.io.convert_potential(gp.io.GalaLibrary, xpot)


def test_precomposited_potential() -> None:
    """A pre-composited potential is distributed like a composite."""
    xpot = gp.TransformedPotential(gp.MilkyWayPotential(), _ROT | _TRANS)
    _assert_same_field(gp.io.convert_potential(gp.io.GalaLibrary, xpot), xpot)


def test_non_galactic_base_units() -> None:
    """The offset is converted into the base potential's units."""
    pot = gp.HernquistPotential(
        m_tot=u.Q(1e11, "Msun"), r_s=u.Q(8, "kpc"), units=("pc", "Myr", "Msun", "rad")
    )
    xpot = gp.TransformedPotential(pot, _ROT | _TRANS)
    _assert_same_field(gp.io.convert_potential(gp.io.GalaLibrary, xpot), xpot)


@pytest.mark.parametrize("cls", [gp.MN3ExponentialPotential, gp.MN3Sech2Potential])
def test_constructor_options_survive(cls: type[gp.AbstractPotential]) -> None:
    """Gala's non-parameter options, here MN3's, are kept on the transformed copy."""
    pot = cls(
        m_tot=u.Q(1e11, "Msun"),
        h_R=u.Q(3, "kpc"),
        h_z=u.Q(0.3, "kpc"),
        positive_density=False,
        units="galactic",
    )
    xpot = gp.TransformedPotential(pot, _ROT | _TRANS)
    _assert_same_field(gp.io.convert_potential(gp.io.GalaLibrary, xpot), xpot)


def test_gala_potential_that_ignores_origin_and_R_raises() -> None:
    """Gala's pure-python harmonic oscillator would silently drop the transform."""
    pot = gp.HarmonicOscillatorPotential(omega=u.Q(1.0, "1/Myr"), units="galactic")
    with pytest.raises(TypeError, match="ignores `origin` and `R`"):
        gp.io.convert_potential(gp.io.GalaLibrary, gp.TransformedPotential(pot, _TRANS))


def test_float32_rotation_is_upcast() -> None:
    """Gala wants float64, as a float32 rotation (x64 off) would not give."""
    op = cx.ops.GalileanRotation(ROT.astype(np.float32))
    xpot = gp.TransformedPotential(_galax_pot(), op)
    gala_pot = gp.io.convert_potential(gp.io.GalaLibrary, xpot)
    assert gala_pot.R.dtype == np.float64
    np.testing.assert_allclose(gala_pot.R, ROT.T, atol=1e-6)
