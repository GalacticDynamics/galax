"""Tests for `SpatialSymmetry`, `TimeSymmetry` and symmetry-aware input parsing."""

import inspect

import jax
import pytest
from plum import NotFoundLookupError

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.coordinates as gc
import galax.potential as gp
from galax.potential._src.symmetry import (
    common_symmetry,
    common_time_symmetry,
    from_invariances,
    invariances,
)
from galax.potential.scf import phi_nl

G = "galactic"
M = u.Q(1e12, "Msun")
RS = u.Q(5, "kpc")
_HERNQUIST = gp.HernquistPotential(m_tot=M, r_s=RS, units=G)
_MN = gp.MiyamotoNagaiPotential(m_tot=M, a=RS, b=u.Q(1, "kpc"), units=G)
_LM = jnp.zeros((3, 3)).at[0, 0].set(1.0).at[2, 1].set(0.3)
_NLM = jnp.zeros((2, 3, 3)).at[0, 0, 0].set(1.0).at[1, 2, 1].set(0.3)
_SCF = gp.SCFPotential(m_tot=M, r_s=RS, Snlm=_NLM, Tnlm=jnp.zeros_like(_NLM), units=G)
# SCF's own radial functions as a table, for `SphericalBasisPotential`.
_R_KNOTS = jnp.logspace(-2, 3, 200)
_SCF_TABLE = u.Q(
    4.498502151469554e-12
    * 1e12
    / 5.0  # G m / r_s, kpc^2 / Myr^2
    * jnp.moveaxis(phi_nl(1, 2, _R_KNOTS / 5.0), -1, 0),
    "kpc2 / Myr2",
)
# A lopsided (m = 1) table on a small meridional grid, for
# `CylindricalBasisPotential`: cos tables at n = 0, sin at n = 1.
_CYL_R, _CYL_Z = jnp.linspace(0.0, 20.0, 12), jnp.linspace(-20.0, 20.0, 13)
_CYL_RR, _CYL_ZZ = jnp.meshgrid(_CYL_R, _CYL_Z, indexing="ij")
_CYL_M0 = -0.1 / (1.0 + jnp.hypot(_CYL_RR, _CYL_ZZ - 2.0))  # off z = 0
_CYL_TABLE = u.Q(
    jnp.stack([jnp.stack([_CYL_M0, 0.2 * _CYL_RR * _CYL_M0**2], -1)] * 2, axis=2),
    "kpc2 / Myr2",
)
# A bar rotated in the x-y plane. It is even in z, and its other symmetry planes
# turn with `alpha`, so it declares `ZREFLECTION`.
_BAR = gp.LongMuraliBarPotential(
    m_tot=M, a=RS, b=u.Q(1, "kpc"), c=u.Q(1, "kpc"), alpha=u.Q(0.3, "rad"), units=G
)
# Off the z = 0 plane, so even the z-reflection is lost.
_SHIFT = u.Q([1.0, 0, 0.5], "kpc")
_PROFILE = {"r_min": u.Q(1e-2, "kpc"), "r_max": u.Q(1e3, "kpc"), "n_r": 128}

_TRIAXIAL = gp.TriaxialHernquistPotential(m_tot=M, r_s=RS, q1=0.8, q2=0.6, units=G)

# Rotations: a fixed tilt, and turns about z by angles of every kind.
_ROTATION = cx.ops.GalileanRotation.from_euler("x", u.Q(30, "deg"))
_PHASE = u.Q(25, "deg")
_TURN = gp.ops.ZRotation(_PHASE)
_SPIN = gp.ops.ZRotation(
    gp.params.Linear(slope=u.Q(0.05, "rad/Myr"), point_value=_PHASE)
)
_SLOWING = gp.ops.ZRotation(
    gp.params.Integrated(
        rate=gp.params.Linear(
            slope=u.Q(-1e-6, "rad/Myr2"), point_value=u.Q(0.05, "rad/Myr")
        ),
        value=_PHASE,
    )
)
_LIBRATING = gp.ops.ZRotation(
    gp.params.Custom(lambda t: _PHASE * jnp.sin(t * u.Q(0.05, "rad/Myr")))
)
_WOBBLE = gp.params.Custom(lambda t: 0.8 + 0 * t)

# One instance of every concrete public potential (see
# `test_every_builtin_is_covered`). Parameters are chosen so that a class that
# is not spherical in general is not spherical here either: no unit axis
# ratios, no isotropic coefficients.
BUILTINS = [
    gp.AxisymmetricGaussianPotential(m_tot=M, r_s=RS, q2=0.7, units=G),
    gp.BovyMWPotential2014(),
    gp.BurkertPotential(m=M, r_s=RS, units=G),
    gp.CompositePotential(halo=_HERNQUIST, disk=_MN),
    gp.FlattenedInThePotential(base_potential=_HERNQUIST, q_z=0.7),
    gp.GaussianPotential(m_tot=M, r_s=RS, units=G),
    gp.HardCutoffNFWPotential(m=M, r_s=RS, r_t=u.Q(20, "kpc"), units=G),
    # `omega` may be a 3-vector, so the class is not spherical in general.
    gp.HarmonicOscillatorPotential(omega=u.Q([1.0, 2.0, 3.0], "1/Myr"), units=G),
    gp.HenonHeilesPotential(
        coeff=u.Q(1.0, "1/kpc"), timescale=u.Q(1.0, "Myr"), units=G
    ),
    _HERNQUIST,
    gp.IsochronePotential(m_tot=M, r_s=RS, units=G),
    gp.JaffePotential(m_tot=M, r_s=RS, units=G),
    gp.KeplerPotential(m_tot=M, units=G),
    gp.KuzminPotential(m_tot=M, r_s=RS, units=G),
    gp.KuzminKutuzovPotential(m_tot=M, a=RS, c=u.Q(1, "kpc"), units=G),
    gp.LM10Potential(),
    gp.LMJ09LogarithmicPotential(
        v_c=u.Q(220, "km/s"),
        r_s=RS,
        q1=1.0,
        q2=0.8,
        q3=0.6,
        phi=u.Q(0.3, "rad"),
        units=G,
    ),
    gp.LeeSutoTriaxialNFWPotential(m=M, r_s=RS, a1=1.0, a2=0.8, a3=0.6, units=G),
    gp.LogarithmicPotential(v_c=u.Q(220, "km/s"), r_s=RS, units=G),
    _BAR,
    gp.MN3ExponentialPotential(m_tot=M, h_R=RS, h_z=u.Q(0.3, "kpc"), units=G),
    gp.MN3Sech2Potential(m_tot=M, h_R=RS, h_z=u.Q(0.3, "kpc"), units=G),
    gp.MilkyWayPotential(),
    gp.MilkyWayPotential2022(),
    _MN,
    gp.MonariEtAl2016BarPotential(
        alpha=u.Q(0.01, ""),
        R0=u.Q(8.0, "kpc"),
        v0=u.Q(220.0, "km/s"),
        Rb=u.Q(3.5, "kpc"),
        phi_b=u.Q(25, "deg"),
        Omega=u.Q(52.2, "km/(s kpc)"),
        units=G,
    ),
    gp.MultipoleInnerPotential(
        m_tot=M, r_s=RS, l_max=2, Slm=_LM, Tlm=jnp.zeros_like(_LM), units=G
    ),
    gp.MultipoleOuterPotential(
        m_tot=M, r_s=RS, l_max=2, Slm=_LM, Tlm=jnp.zeros_like(_LM), units=G
    ),
    gp.MultipolePotential(
        m_tot=M,
        r_s=RS,
        l_max=2,
        ISlm=_LM,
        ITlm=jnp.zeros_like(_LM),
        OSlm=_LM,
        OTlm=jnp.zeros_like(_LM),
        units=G,
    ),
    # `spatial_symmetry` is per instance here: one of each.
    gp.MultipoleProfilePotential.from_potential(
        _HERNQUIST, l_max=0, spatial_symmetry=gp.SpatialSymmetry.SPHERICAL, **_PROFILE
    ),
    gp.MultipoleProfilePotential.from_potential(
        _BAR,
        l_max=2,
        **_PROFILE,
    ),
    # Coarse: only the declared symmetry is checked here.
    gp.flattened_gnfw_halo(M, RS, q_in=0.8, q_out=0.9, l_max=2, n_r=16, units=G),
    gp.papers.doi_10_1093_mnrasl_slac046(
        l_max=2, n_r=16, n_theta=16, n_phi=16, units=G
    ),
    gp.NFWPotential(m=M, r_s=RS, units=G),
    gp.NullPotential(),
    gp.PlummerPotential(m_tot=M, r_s=RS, units=G),
    gp.PowerLawCutoffPotential(m_tot=M, alpha=1.5, r_c=RS, units=G),
    _SCF,
    gp.SphericalBasisPotential.from_knots(
        u.Q(_R_KNOTS, "kpc"), _SCF_TABLE, _NLM, jnp.zeros_like(_NLM), units=G
    ),
    gp.SatohPotential(m_tot=M, a=RS, b=u.Q(1, "kpc"), units=G),
    gp.SolvedPotential(
        gp.TransformedDensity(
            gp.HernquistDensity(m_tot=M, r_s=RS, units=G), gp.ops.Stretch(0.8, 0.6)
        ),
        gp.solvers.EllipsoidalQuadrature(order=8),
    ),
    gp.CylindricalBasisPotential.from_grid(
        u.Q(_CYL_R, "kpc"), u.Q(_CYL_Z, "kpc"), _CYL_TABLE, units=G
    ),
    gp.ScaledPotential(_HERNQUIST, scale=0.5),
    gp.StoneOstriker15Potential(m_tot=M, r_c=u.Q(1, "kpc"), r_h=RS, units=G),
    gp.TransformedPotential(_HERNQUIST, cx.ops.GalileanSpatialTranslation(_SHIFT)),
    gp.TransformedPotential(_BAR, _TURN),
    gp.TransformedPotential(_HERNQUIST, _ROTATION),
    gp.TranslatedPotential(base_potential=_HERNQUIST, translation=_SHIFT),
    gp.TriaxialGaussianPotential(m_tot=M, r_s=RS, q1=0.8, q2=0.6, units=G),
    gp.TriaxialHernquistPotential(m_tot=M, r_s=RS, q1=0.8, q2=0.6, units=G),
    gp.TriaxialInThePotential(base_potential=_HERNQUIST, y_over_x=0.8, z_over_x=0.6),
    gp.TriaxialNFWPotential(m=M, r_s=RS, q1=0.8, q2=0.6, units=G),
    gp.UniformAccelerationPotential(a=u.Q([1e-3, -2e-3, 5e-4], "kpc/Myr2"), units=G),
    gp.ZhaoPotential(m=M, r_s=RS, alpha=0.5, beta=4.0, gamma=1.0, units=G),
    gp.gNFWPotential(m=M, r_s=RS, gamma=0.5, units=G),
]

SPHERICAL_POTS = [
    p for p in BUILTINS if p.spatial_symmetry == gp.SpatialSymmetry.SPHERICAL
]
OTHER_POTS = [p for p in BUILTINS if p.spatial_symmetry != gp.SpatialSymmetry.SPHERICAL]

MIYAMOTO_NAGAI = gp.MiyamotoNagaiPotential(
    m_tot=u.Q(1e12, "Msun"), a=u.Q(5, "kpc"), b=u.Q(1, "kpc"), units="galactic"
)

T = u.Q(0, "Gyr")
R = cx.vecs.RadialPos(r=u.Q(8.0, "kpc"))
XYZ = cx.CartesianPos3D.from_([8.0, 0.0, 0.0], "kpc")


# ============================================================================
# The enum


@pytest.mark.parametrize("member", list(gp.SpatialSymmetry))
def test_roundtrip_through_value(member: gp.SpatialSymmetry) -> None:
    """Every member round-trips through its string value."""
    assert gp.SpatialSymmetry(member.value) is member
    assert member == member.value


def test_none_is_an_alias() -> None:
    assert gp.SpatialSymmetry(None) is gp.SpatialSymmetry.NONE


@pytest.mark.parametrize("value", ["axisymmetric", "triaxial", "NONE", ""])
def test_unknown_value_raises(value: str) -> None:
    # The message names the valid values: "axisymmetric" and "triaxial" are
    # the natural guesses, and neither is this vocabulary's word for anything.
    with pytest.raises(ValueError, match="Unknown symmetry") as excinfo:
        gp.SpatialSymmetry(value)
    assert "spherical" in str(excinfo.value)


# ============================================================================
# Combining invariances


@pytest.mark.parametrize(
    ("invs", "expected"),
    [
        ({"z_reflection"}, "zreflection"),
        # x and y reflections alone are no member, so they are dropped.
        ({"x_reflection", "z_reflection"}, "zreflection"),
        ({"x_reflection", "y_reflection", "z_reflection"}, "plane_reflection"),
    ],
)
def test_from_invariances(invs: set[str], expected: str) -> None:
    assert from_invariances(invs) is gp.SpatialSymmetry(expected)


@pytest.mark.parametrize(
    ("symmetries", "expected"),
    [
        (["plane_reflection", "zreflection"], "zreflection"),
        (["plane_reflection", "zrotation_zreflection"], "plane_reflection"),
        (["zrotation", "zreflection"], "none"),
        (["zreflection", "none"], "none"),
        ([], "spherical"),
    ],
)
def test_common_symmetry(symmetries: list[str], expected: str) -> None:
    assert common_symmetry(symmetries) is gp.SpatialSymmetry(expected)


# ============================================================================
# Declarations


def _ids(pot: gp.AbstractPotential) -> str:
    return type(pot).__name__


def test_every_builtin_is_covered() -> None:
    """A new public potential must join `BUILTINS`, so its symmetry is checked."""
    concrete = {
        obj
        for name in gp.__all__
        if inspect.isclass(obj := getattr(gp, name))
        and issubclass(obj, gp.AbstractPotential)
        and not inspect.isabstract(obj)
        and not name.startswith("Abstract")
    }
    assert concrete - {type(p) for p in BUILTINS} == set()


# Points on the sphere r = 3 kpc, in directions with no special alignment.
_DIRS = jax.random.normal(jax.random.key(0), (16, 3))
_XYZ = u.Q(3.0 * _DIRS / jnp.linalg.vector_norm(_DIRS, axis=-1, keepdims=True), "kpc")


def _on_sphere(pot: gp.AbstractPotential) -> tuple[jax.Array, jax.Array]:
    phi = pot.potential(_XYZ, T).ustrip(pot.units["specific energy"])
    grad = pot.gradient(_XYZ, T).ustrip(pot.units["acceleration"])
    return phi, grad


@pytest.mark.parametrize("pot", SPHERICAL_POTS, ids=_ids)
def test_declared_spherical_is_rotation_invariant(pot: gp.AbstractPotential) -> None:
    """On a sphere, Φ is constant and ∇Φ is radial with constant magnitude."""
    phi, grad = _on_sphere(pot)
    rhat = _XYZ.value / 3.0
    g_r = jnp.sum(grad * rhat, axis=-1)
    scale = jnp.max(jnp.abs(g_r)) + 1e-300  # `NullPotential` is all zeros

    assert jnp.allclose(phi, phi[0], rtol=1e-10, atol=0)
    assert jnp.allclose(g_r, g_r[0], rtol=1e-10, atol=0)
    assert jnp.max(jnp.abs(grad - g_r[:, None] * rhat)) <= 1e-10 * scale


@pytest.mark.parametrize("pot", OTHER_POTS, ids=_ids)
def test_undeclared_is_not_spherical(pot: gp.AbstractPotential) -> None:
    """A potential that is spherical must say so: Φ varies on the sphere here."""
    phi, _ = _on_sphere(pot)
    assert jnp.max(jnp.abs(phi - phi[0])) > 1e-6 * jnp.max(jnp.abs(phi))


# A generator of each invariance: rotations by angles with no special
# alignment, and the plane reflections.
_C, _S = jnp.cos(0.7), jnp.sin(0.7)
_ROT_Z = jnp.asarray([[_C, -_S, 0.0], [_S, _C, 0.0], [0.0, 0.0, 1.0]])
_ROT_X = jnp.asarray([[1.0, 0.0, 0.0], [0.0, _C, -_S], [0.0, _S, _C]])
_OPS = {
    "rotation": _ROT_X @ _ROT_Z,
    "z_rotation": _ROT_Z,
    "x_reflection": jnp.diag(jnp.asarray([-1.0, 1.0, 1.0])),
    "y_reflection": jnp.diag(jnp.asarray([1.0, -1.0, 1.0])),
    "z_reflection": jnp.diag(jnp.asarray([1.0, 1.0, -1.0])),
}


def _is_invariant(pot: gp.AbstractPotential, op: jax.Array) -> bool:
    """Whether Φ(Mx) = Φ(x) and ∇Φ(Mx) = M ∇Φ(x) on the test sphere."""
    phi, grad = _on_sphere(pot)
    xyz = u.Q(_XYZ.value @ op.T, "kpc")
    phi_op = pot.potential(xyz, T).ustrip(pot.units["specific energy"])
    grad_op = pot.gradient(xyz, T).ustrip(pot.units["acceleration"])
    return bool(
        jnp.allclose(phi_op, phi, rtol=1e-10, atol=0)
        and jnp.allclose(grad_op, grad @ op.T, rtol=1e-8, atol=1e-12)
    )


@pytest.mark.parametrize(
    ("pot", "inv"),
    [(p, i) for p in BUILTINS for i in sorted(invariances(p.spatial_symmetry))],
    ids=lambda x: x if isinstance(x, str) else _ids(x),
)
def test_declared_symmetry_holds(pot: gp.AbstractPotential, inv: str) -> None:
    """Each invariance a potential declares, directly or from its parts, holds."""
    assert _is_invariant(pot, _OPS[inv])


@pytest.mark.parametrize(
    ("pot", "stronger"),
    [
        (p, s)
        for p in BUILTINS
        for s in gp.SpatialSymmetry
        if not invariances(s) <= invariances(p.spatial_symmetry)
    ],
    ids=lambda x: x.value if isinstance(x, gp.SpatialSymmetry) else _ids(x),
)
def test_no_stronger_symmetry_than_declared(
    pot: gp.AbstractPotential, stronger: gp.SpatialSymmetry
) -> None:
    """A potential must declare the strongest symmetry it has.

    For each member the declaration does not imply, at least one of that
    member's invariances fails here -- so a missing or too-weak flag is caught.
    """
    assert not all(_is_invariant(pot, _OPS[i]) for i in sorted(invariances(stronger)))


@pytest.mark.parametrize(
    ("pot", "expected"),
    [
        (gp.CompositePotential(halo=_HERNQUIST, disk=_MN), "zrotation_zreflection"),
        (gp.CompositePotential(a=_HERNQUIST, b=_HERNQUIST), "spherical"),
        (
            gp.CompositePotential(
                halo=_HERNQUIST,
                bar=gp.TriaxialHernquistPotential(
                    m_tot=M, r_s=RS, q1=0.8, q2=0.6, units=G
                ),
            ),
            "plane_reflection",
        ),
        (gp.CompositePotential(halo=_HERNQUIST, bar=_BAR), "zreflection"),
        (gp.CompositePotential(disk=_MN, bar=_BAR), "zreflection"),
        (gp.FlattenedInThePotential(base_potential=_BAR, q_z=0.7), "zreflection"),
        (
            gp.TriaxialInThePotential(base_potential=_BAR, y_over_x=0.8, z_over_x=0.6),
            "zreflection",
        ),
        (
            gp.FlattenedInThePotential(base_potential=_HERNQUIST, q_z=0.7),
            "zrotation_zreflection",
        ),
        (
            gp.FlattenedInThePotential(base_potential=_MN, q_z=0.7),
            "zrotation_zreflection",
        ),
        (
            gp.TriaxialInThePotential(base_potential=_MN, y_over_x=0.8, z_over_x=0.6),
            "plane_reflection",
        ),
        (
            gp.TranslatedPotential(base_potential=_HERNQUIST, translation=_SHIFT),
            "none",
        ),
        # The shared transform rules, for potentials and densities alike.
        (gp.TransformedPotential(_HERNQUIST, cx.ops.Identity()), "spherical"),
        (
            gp.TransformedPotential(_HERNQUIST, gp.ops.Stretch(0.8, 0.6)),
            "plane_reflection",
        ),
        (
            gp.TransformedPotential(_HERNQUIST, gp.ops.ZStretch(0.7)),
            "zrotation_zreflection",
        ),
        (gp.TransformedPotential(_MN, gp.ops.Stretch(0.8, 0.6)), "plane_reflection"),
        (gp.TransformedPotential(_BAR, gp.ops.Stretch(0.8, 0.6)), "zreflection"),
        (gp.TransformedPotential(_BAR, gp.ops.ZStretch(0.7)), "zreflection"),
        (
            gp.TransformedDensity(gp.DensityOf(_HERNQUIST), gp.ops.Stretch(0.8, 0.6)),
            "plane_reflection",
        ),
        (
            gp.TransformedDensity(gp.DensityOf(_MN), gp.ops.ZStretch(0.7)),
            "zrotation_zreflection",
        ),
        # A turn about z is not noticed by a base invariant under it.
        (gp.TransformedPotential(_HERNQUIST, _SPIN), "spherical"),
        (gp.TransformedPotential(_MN, _SPIN), "zrotation_zreflection"),
        (gp.TransformedPotential(_TRIAXIAL, _SPIN), "zreflection"),
        (
            gp.TransformedPotential(
                gp.TranslatedPotential(base_potential=_HERNQUIST, translation=_SHIFT),
                _SPIN,
            ),
            "none",
        ),
        (gp.TransformedDensity(gp.DensityOf(_TRIAXIAL), _SPIN), "zreflection"),
        # A fixed rotation may tilt the axis: only a sphere doesn't notice.
        (gp.TransformedPotential(_HERNQUIST, _ROTATION), "spherical"),
        (gp.TransformedPotential(_MN, _ROTATION), "none"),
        (gp.ScaledPotential(_TRIAXIAL, scale=_WOBBLE), "plane_reflection"),
    ],
    ids=lambda x: x if isinstance(x, str) else _ids(x),
)
def test_derived_symmetry(pot: gp.AbstractPotential, expected: str) -> None:
    """Composites keep what their parts share; wrappers keep what they preserve."""
    assert pot.spatial_symmetry is gp.SpatialSymmetry(expected)


def test_undeclared_is_none() -> None:
    assert _SCF.spatial_symmetry is gp.SpatialSymmetry.NONE


# ============================================================================
# Symmetry-aware parsing


@pytest.mark.parametrize("pot", SPHERICAL_POTS, ids=lambda p: type(p).__name__)
@pytest.mark.parametrize("method", ["potential", "density", "gradient", "hessian"])
def test_radial_matches_cartesian(pot: gp.AbstractPotential, method: str) -> None:
    """A `RadialPos` gives the same answer as the equivalent Cartesian input."""
    assert jnp.all(getattr(pot, method)(R, T) == getattr(pot, method)(XYZ, T))


@pytest.mark.parametrize("method", ["potential", "density", "gradient", "hessian"])
def test_radial_on_nonspherical_raises(method: str) -> None:
    """A radius is ambiguous without spherical symmetry."""
    with pytest.raises(TypeError, match="RadialPos needs 'spherical'"):
        getattr(MIYAMOTO_NAGAI, method)(R, T)


def test_length_3_quantity_is_still_a_position() -> None:
    """A bare 1-D length-3 Quantity keeps meaning a single ``xyz``."""
    pot = SPHERICAL_POTS[1]
    xyz = u.Q([8.0, 0.0, 0.0], "kpc")
    assert jnp.all(pot.potential(xyz, T) == pot.potential(XYZ, T))


def test_symmetry_may_be_declared_as_a_plain_string() -> None:
    """Declaring `spatial_symmetry = "spherical"` is the natural thing to write.

    The class attribute is converted to the `SpatialSymmetry` member when the class is
    defined, so it is the member itself, and the `RadialPos` gate accepts it.
    """

    class StrDeclared(gp.KeplerPotential):
        spatial_symmetry = "spherical"

    assert StrDeclared.spatial_symmetry is gp.SpatialSymmetry.SPHERICAL
    pot = StrDeclared(m_tot=u.Q(1e12, "Msun"), units="galactic")
    radial = cx.vecs.RadialPos(r=u.Q(8.0, "kpc"))

    assert pot.spatial_symmetry is gp.SpatialSymmetry.SPHERICAL
    assert jnp.isclose(
        pot.potential(radial, t=0),
        pot.potential(u.Q([8.0, 0.0, 0.0], "kpc"), t=0),
        atol=u.Q(0.0, "kpc2 / Myr2"),
    )


def test_misspelled_symmetry_fails_when_the_class_is_defined() -> None:
    """A bad declaration must not masquerade as a non-spherical potential.

    Left as a string, a misspelling would merely compare unequal: a `RadialPos`
    caller would be told the potential is *ambiguous*, sending them to find a
    direction to pass, and `staeckel_fudge_delta` would quietly skip its
    spherical shortcut. Converting at class definition fails at the typo.
    """
    with pytest.raises(ValueError, match="Unknown symmetry 'sphericl'") as e:

        class Misspelled(gp.KeplerPotential):
            spatial_symmetry = "sphericl"

    assert "spherical" in str(e.value)  # the message names the valid values


def test_none_declaration_is_normalized_in_the_ambiguity_message() -> None:
    """`None` is a documented alias, so it must report as `none`, not `None`."""

    class NoneDeclared(gp.KeplerPotential):
        spatial_symmetry = None

    assert NoneDeclared.spatial_symmetry is gp.SpatialSymmetry.NONE
    pot = NoneDeclared(m_tot=u.Q(1e12, "Msun"), units="galactic")

    with pytest.raises(TypeError, match="declares symmetry 'none'"):
        pot.potential(cx.vecs.RadialPos(r=u.Q(8.0, "kpc")), t=0)


# ============================================================================
# Time symmetry

# Classes whose own code reads `t`, so constant parameters don't make them
# static.
NOT_STATIC = {gp.MonariEtAl2016BarPotential}

STATIC_POTS = [p for p in BUILTINS if type(p) not in NOT_STATIC]

T1 = u.Q(1.3, "Gyr")
_GROWING = gp.params.Linear(slope=u.Q(1e11, "Msun/Gyr"), point_value=M)


class _Rotating(gp.KeplerPotential):
    """Stands in for a rotating part; only its declared symmetries are used."""

    time_symmetry = gp.TimeSymmetry.ZROTATING


_ROT = _Rotating(m_tot=M, units=G)


def test_time_symmetry_may_be_declared_as_a_plain_string() -> None:
    """A class-level ``time_symmetry = "static"`` becomes the enum member.

    Left as a string it would fail every ``is TimeSymmetry.STATIC`` check, so
    a no-time call would raise, and a typo would pass unseen.
    """

    class StrDeclared(gp.KeplerPotential):
        time_symmetry = "static"

    assert StrDeclared.time_symmetry is gp.TimeSymmetry.STATIC
    pot = StrDeclared(m_tot=M, units=G)
    assert pot.potential(XYZ, None) == pot.potential(XYZ, 0)

    with pytest.raises(ValueError, match="'statc' is not a valid TimeSymmetry"):

        class Typo(gp.KeplerPotential):
            time_symmetry = "statc"


@pytest.mark.parametrize("pot", BUILTINS, ids=_ids)
def test_builtin_time_symmetry(pot: gp.AbstractPotential) -> None:
    """Every built-in made of `Constant` parameters is static, but Monari's bar."""
    expected = "none" if type(pot) in NOT_STATIC else "static"
    assert pot.time_symmetry is gp.TimeSymmetry(expected)


@pytest.mark.parametrize("pot", STATIC_POTS, ids=_ids)
def test_declared_static_is_time_independent(pot: gp.AbstractPotential) -> None:
    """A potential declared static has the same value at two different times."""
    assert jnp.array_equal(pot.potential(_XYZ, T), pot.potential(_XYZ, T1))


def test_time_dependent_parameter_is_not_static() -> None:
    assert gp.KeplerPotential(m_tot=_GROWING, units=G).time_symmetry is (
        gp.TimeSymmetry.NONE
    )


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        ([], "static"),
        ([_HERNQUIST, _MN], "static"),
        ([_ROT, _HERNQUIST, _MN], "zrotating"),
        ([_ROT], "zrotating"),
        # The other part isn't invariant under rotation about z.
        ([_ROT, _BAR], "none"),
        # Two pattern speeds can't be compared by type.
        ([_ROT, _ROT], "none"),
        ([_ROT, gp.KeplerPotential(m_tot=_GROWING, units=G)], "none"),
        ([_HERNQUIST, gp.KeplerPotential(m_tot=_GROWING, units=G)], "none"),
    ],
)
def test_common_time_symmetry(parts: list, expected: str) -> None:
    assert common_time_symmetry(parts) is gp.TimeSymmetry(expected)
    if parts:  # a `CompositePotential` takes its units from its first part
        pot = gp.CompositePotential({str(i): p for i, p in enumerate(parts)})
        assert pot.time_symmetry is gp.TimeSymmetry(expected)


_TRANSLATION = cx.ops.GalileanSpatialTranslation(_SHIFT)
_BOOST = cx.ops.GalileanBoost.from_([0, 200, 0], "km/s")
_PATH = gp.params.TimeDependentTranslationParameter.from_(
    u.Q(jnp.linspace(0, 1, 8), "Gyr"),
    u.Q(jnp.zeros((8, 3)), "kpc"),
    units=_HERNQUIST.units,
)


@pytest.mark.parametrize(
    ("pot", "expected"),
    [
        (gp.TransformedPotential(_HERNQUIST, cx.ops.Identity()), "static"),
        (gp.TransformedPotential(_ROT, cx.ops.Identity()), "zrotating"),
        (gp.TransformedPotential(_HERNQUIST, _ROTATION), "static"),
        (gp.TransformedPotential(_HERNQUIST, _TRANSLATION), "static"),
        (
            gp.TransformedPotential(
                _HERNQUIST, cx.ops.GalileanTranslation.from_([1, 0, 0, 0], "kpc")
            ),
            "static",
        ),
        (gp.TransformedPotential(_HERNQUIST, _ROTATION | _TRANSLATION), "static"),
        # A fixed rotation may move the axis a rotating base turns about.
        (gp.TransformedPotential(_ROT, _ROTATION), "none"),
        (gp.TransformedPotential(_ROT, _ROTATION | _TRANSLATION), "none"),
        (gp.TransformedPotential(_HERNQUIST, _BOOST), "none"),
        (gp.TransformedPotential(_HERNQUIST, _ROTATION | _BOOST), "none"),
        (
            gp.TransformedPotential(
                _HERNQUIST, cx.ops.GalileanOperator(rotation=_ROTATION)
            ),
            "none",
        ),
        (
            gp.TranslatedPotential(base_potential=_HERNQUIST, translation=_SHIFT),
            "static",
        ),
        (gp.TranslatedPotential(base_potential=_HERNQUIST, translation=_PATH), "none"),
        (gp.TranslatedPotential(base_potential=_ROT, translation=_SHIFT), "none"),
        (gp.TriaxialInThePotential(base_potential=_ROT, y_over_x=0.8), "none"),
        (
            gp.TriaxialInThePotential(
                base_potential=_HERNQUIST,
                y_over_x=gp.params.Custom(lambda t: 0.8 + 0 * t),
            ),
            "none",
        ),
        # Scaling z commutes with a rotation about z.
        (gp.FlattenedInThePotential(base_potential=_ROT, q_z=0.7), "zrotating"),
        (
            gp.FlattenedInThePotential(
                base_potential=_ROT, q_z=gp.params.Custom(lambda t: 0.7 + 0 * t)
            ),
            "none",
        ),
        (gp.DensityOf(_ROT), "zrotating"),
        # A stretch in y does not commute with a rotation about z; one in z does.
        (gp.TransformedPotential(_HERNQUIST, gp.ops.Stretch(0.8, 0.6)), "static"),
        (gp.TransformedPotential(_ROT, gp.ops.Stretch(0.8, 0.6)), "none"),
        (gp.TransformedPotential(_ROT, gp.ops.Stretch(1.0, 0.6)), "none"),
        (gp.TransformedPotential(_ROT, gp.ops.ZStretch(0.7)), "zrotating"),
        (
            gp.TransformedPotential(
                _HERNQUIST, gp.ops.Stretch(gp.params.Custom(lambda t: 0.8 + 0 * t))
            ),
            "none",
        ),
        (
            gp.TransformedPotential(
                _ROT, gp.ops.ZStretch(gp.params.Custom(lambda t: 0.7 + 0 * t))
            ),
            "none",
        ),
        (gp.TransformedDensity(gp.DensityOf(_ROT), gp.ops.ZStretch(0.7)), "zrotating"),
        (gp.TransformedDensity(gp.DensityOf(_ROT), gp.ops.Stretch(0.8)), "none"),
        # A fixed angle about z changes nothing, and two constant rates add.
        (gp.TransformedPotential(_TRIAXIAL, _TURN), "static"),
        (gp.TransformedPotential(_ROT, _TURN), "zrotating"),
        (gp.TransformedPotential(_TRIAXIAL, _SPIN), "zrotating"),
        (gp.TransformedPotential(_ROT, _SPIN), "zrotating"),
        (gp.TransformedDensity(gp.DensityOf(_TRIAXIAL), _SPIN), "zrotating"),
        (
            gp.TransformedPotential(gp.KeplerPotential(m_tot=_GROWING, units=G), _TURN),
            "none",
        ),
        (
            gp.TransformedPotential(gp.KeplerPotential(m_tot=_GROWING, units=G), _SPIN),
            "none",
        ),
        (
            gp.TransformedPotential(
                _TRIAXIAL,
                gp.ops.ZRotation(gp.params.Integrated(_SPIN.angle.slope, _PHASE)),
            ),
            "zrotating",
        ),
        # A pattern speed that changes, or an angle of unknown form.
        (gp.TransformedPotential(_TRIAXIAL, _SLOWING), "none"),
        (gp.TransformedPotential(_TRIAXIAL, _LIBRATING), "none"),
        # A static base that is invariant under the turn stays static.
        (gp.TransformedPotential(_MN, _SPIN), "static"),
        (gp.TransformedPotential(_MN, _LIBRATING), "static"),
        (gp.ScaledPotential(_ROT, scale=0.5), "zrotating"),
        (gp.ScaledPotential(_HERNQUIST, scale=_WOBBLE), "none"),
    ],
    ids=lambda x: x if isinstance(x, str) else _ids(x),
)
def test_derived_time_symmetry(pot: gp.AbstractMassModel, expected: str) -> None:
    """Wrappers keep the base's time symmetry only as far as their types prove."""
    assert pot.time_symmetry is gp.TimeSymmetry(expected)


def test_density_time_symmetry() -> None:
    rho = gp.HernquistDensity(m_tot=M, r_s=RS, units=G)
    assert rho.time_symmetry is gp.TimeSymmetry.STATIC
    rho = gp.HernquistDensity(m_tot=_GROWING, r_s=RS, units=G)
    assert rho.time_symmetry is gp.TimeSymmetry.NONE
    with pytest.raises(TypeError, match="Pass the time t"):
        rho.density(_XYZ, None)


# ----------------------------------------------------------------------------
# The no-time rule

XYZ_ARR = jnp.asarray([8.0, 0.0, 0.0])  # kpc, in the potential's units
_NOT_STATIC = gp.HernquistPotential(m_tot=_GROWING, r_s=RS, units=G)


@pytest.mark.parametrize("method", ["potential", "density", "gradient", "hessian"])
def test_static_may_leave_out_the_time(method: str) -> None:
    f = getattr(_HERNQUIST, method)
    assert jnp.array_equal(f(_XYZ, t=None), f(_XYZ, T))
    assert jnp.array_equal(f(_XYZ), f(_XYZ, T))
    for q in (
        cx.vecs.KinematicSpace(length=XYZ),
        cx.Coordinate({"length": XYZ}, frame=gc.frames.simulation_frame),
        gc.PhaseSpacePosition(q=XYZ, p=cx.vecs.CartesianVel3D.from_([0, 0, 0], "km/s")),
    ):
        got, exp = jax.tree.leaves(f(q)), jax.tree.leaves(f(q, T))
        assert all(map(jnp.array_equal, got, exp)), type(q)


@pytest.mark.parametrize("method", ["potential", "density", "gradient", "hessian"])
@pytest.mark.parametrize(
    "q",
    [
        _XYZ,
        _XYZ.ustrip("kpc"),
        XYZ,
        cx.vecs.KinematicSpace(length=XYZ),
        cx.Coordinate({"length": XYZ}, frame=gc.frames.simulation_frame),
        gc.PhaseSpacePosition(q=XYZ, p=cx.vecs.CartesianVel3D.from_([0, 0, 0], "km/s")),
    ],
    ids=[
        "Quantity",
        "Array",
        "CartesianPos3D",
        "KinematicSpace",
        "Coordinate",
        "PhaseSpacePosition",
    ],
)
def test_not_static_without_time_raises(method: str, q: object) -> None:
    with pytest.raises(TypeError, match=r"time symmetry 'none'.*Pass the time t"):
        getattr(_NOT_STATIC, method)(q)
    with pytest.raises(TypeError, match="Pass the time t"):
        getattr(_NOT_STATIC, method)(q, None)


@pytest.mark.parametrize("method", ["potential", "density", "gradient", "hessian"])
def test_not_static_reads_the_time_its_input_carries(method: str) -> None:
    f = getattr(_NOT_STATIC, method)
    wt = gc.PhaseSpaceCoordinate(
        q=XYZ, p=cx.vecs.CartesianVel3D.from_([0, 0, 0], "km/s"), t=T1
    )
    assert jnp.array_equal(f(wt), f(XYZ, T1))
    assert jnp.array_equal(f(cx.vecs.FourVector(q=XYZ, t=T1)), f(XYZ, T1))


def test_not_static_reads_the_time_of_a_txyz_array() -> None:
    t = T1.ustrip("Myr")
    got = _NOT_STATIC.potential(jnp.concat([t[None], XYZ_ARR]))
    exp = _NOT_STATIC.potential(XYZ_ARR, t)
    assert jnp.array_equal(u.ustrip(AllowValue, "kpc2 / Myr2", got), exp)


def test_unparsable_input_keeps_its_own_error() -> None:
    """Only a missing time is reported as one; a bad input fails dispatch."""
    q = cx.vecs.PolarPos(r=u.Q(1.0, "kpc"), phi=u.Q(0.0, "rad"))
    with pytest.raises(NotFoundLookupError):
        _NOT_STATIC.potential(q)


def test_no_time_rule_under_jit() -> None:
    """The rule is decided from types, so it holds while tracing."""
    with pytest.raises(TypeError, match="Pass the time t"):
        jax.jit(lambda p, x: p.potential(x))(_NOT_STATIC, _XYZ)
    phi = jax.jit(lambda p, x: p.potential(x))(_HERNQUIST, _XYZ)
    assert jnp.array_equal(phi, _HERNQUIST.potential(_XYZ, T))
