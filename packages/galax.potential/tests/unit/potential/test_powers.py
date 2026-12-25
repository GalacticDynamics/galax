"""Tests for the `Powers` note on a kernel's return annotation."""

import functools as ft
import inspect
import sys
import textwrap
import warnings

from jaxtyping import install_import_hook
from typing import Annotated

import jax
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
import galax.potential.custom_types as gt
from galax.potential._src.powers import noted


def test_dtype_bound():
    """The bound leaves two decades under the normal range of the dtype."""
    assert gp.precision.dtype_bound(jnp.float32) == 35
    assert gp.precision.dtype_bound(jnp.float64) == 305
    assert gp.precision.dtype_bound(jnp.bfloat16) == 35
    assert gp.precision.dtype_bound(jnp.float16) == 2


def test_fits_dtype_bfloat16():
    """bfloat16 has float32's exponent range, so a galactic NFW fits it too."""
    out = gp.precision.fits_dtype(GALACTIC_NFW, jnp.bfloat16, 1e-3, 1e3)
    assert set(out.values()) == {None}


def test_noted_keeps_custom_jvp_notes_apart():
    """`noted` puts the note on the one `jax.custom_jvp` it is given.

    On Python 3.14 a `jax.custom_jvp` has no annotations of its own, so writing
    to its ``__annotations__`` changed the class's, which every one shares.
    """
    a = noted(jax.custom_jvp(lambda x: x), gp.precision.Powers(length=1))
    b = noted(jax.custom_jvp(lambda x: x), gp.precision.Powers(length=2))
    assert gp.precision.powers_of(a) == gp.precision.Powers(length=1)
    assert gp.precision.powers_of(b) == gp.precision.Powers(length=2)
    assert "return" not in jax.custom_jvp.__annotations__


def test_powers_of_reads_through_custom_jvp_and_jit():
    """`powers_of` finds the note of a function wrapped in a jitted custom_jvp."""

    def f(x: float) -> Annotated[float, gp.precision.Powers(mass=2)]:
        return x

    assert gp.precision.powers_of(
        jax.jit(ft.wraps(f)(jax.custom_jvp(f)))
    ) == gp.precision.Powers(mass=2)


def test_powers_of_reads_jitted_annotation():
    """`powers_of` finds the note through `jax.jit`."""

    @jax.jit
    def f(p, r) -> Annotated[gt.FloatSz0, gp.precision.Powers(length=3)]:
        return r

    assert gp.precision.powers_of(f) == gp.precision.Powers(length=3)


def test_powers_of_none_without_note():
    """A function without a note gives `None`, annotated or not."""
    assert gp.precision.powers_of(jax.jit(lambda _, r: r)) is None

    def g(p, r) -> gt.FloatSz0:
        return r

    assert gp.precision.powers_of(g) is None


def test_powers_of_none_for_unresolved_annotation():
    """An annotation that doesn't resolve carries no note rather than raising.

    Such as a name imported only for type checking.
    """

    def h(p, r):
        return r

    h.__annotations__ = {"return": "NotImportedHere"}
    assert gp.precision.powers_of(h) is None


def test_annotation_passes_beartype_hook(tmp_path, monkeypatch):
    """A noted kernel runs under the beartype import hook and keeps its note."""
    pytest.importorskip("beartype")

    (tmp_path / "noted_kernel.py").write_text(
        textwrap.dedent(
            """
            from typing import Annotated
            import jax
            import jax.numpy as jnp
            from jaxtyping import Array, Float, Real
            import galax.potential as gp

            @jax.jit
            def potential(
                p: dict, r: Real[Array, ""], /
            ) -> Annotated[Float[Array, ""], gp.precision.Powers(length=2)]:
                return -p["G"] * p["m"] / jnp.sqrt(r**2 + p["r_s"] ** 2)
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with install_import_hook("noted_kernel", "beartype.beartype"):
        import noted_kernel

    try:
        assert gp.precision.powers_of(noted_kernel.potential) == gp.precision.Powers(
            length=2
        )
        p = {"G": 1.0, "m": 1.0, "r_s": 1.0}
        assert jnp.allclose(noted_kernel.potential(p, jnp.asarray(0.0)), -1.0)
    finally:
        sys.modules.pop("noted_kernel", None)


GALACTIC_NFW = gp.NFWPotential(
    m=u.Q(1e12, "Msun"), r_s=u.Q(20.0, "kpc"), units="galactic"
)


def test_fits_dtype_galactic_nfw():
    """A galaxy-mass NFW in galactic units fits float32 for every kernel."""
    out = gp.precision.fits_dtype(GALACTIC_NFW, jnp.float32, 1e-3, 1e3)
    assert set(out) >= {"potential", "density", "gradient", "hessian"}
    assert all(v is None for v in out.values()), out


def test_fits_dtype_si_galaxy_nfw_names_the_mass():
    """The same NFW in SI fails: 1e12 Msun in kg is beyond float32."""
    pot = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20.0, "kpc"), units="si")
    msg = gp.precision.fits_dtype(pot, jnp.float32, 3e16, 1e17)["potential"]
    assert msg == "m = 2.0e+42 (mass) is not a normal float32 number"


def test_fits_dtype_adds_the_dimensions():
    """Lengths and ``G * m`` share one budget, so two halves at their edges fail.

    ``4 * 8.5`` for the lengths and ``2 * 17`` for ``G * m`` each fit on their
    own, but their sum is over 35, and float32 Plummer density overflows there.
    """
    r_s = 3.2e-7
    pot = gp.PlummerPotential(
        m_tot=u.Q(1e17 / 4.498502151469554e-12, "Msun"),
        r_s=u.Q(r_s, "kpc"),
        units="galactic",
    )
    msg = gp.precision.fits_dtype(pot, jnp.float32, r_s / 100, r_s * 100)["density"]
    assert msg is not None
    assert msg.endswith("is over 35")


def test_fits_dtype_checks_g_against_the_tested_range():
    """A unit system with ``G`` outside the tested range doesn't fit."""
    pot = gp.PlummerPotential(
        m_tot=u.Q(1e3, "Msun"),
        r_s=u.Q(1.0, "pc"),
        units=u.unitsystem("AU", "kg", "day", "rad"),
    )
    msg = gp.precision.fits_dtype(pot, jnp.float32, 2e3, 2e7)["potential"]
    assert msg is not None
    assert msg.startswith("G = 1.5e-34 is outside the tested range")


def test_fits_dtype_flags_g_of_zero():
    """A ``G`` that underflowed to 0, as float32 storage can make it, doesn't fit."""
    with jax.enable_x64(new_val=False):
        pot = gp.PlummerPotential(
            m_tot=u.Q(1.0, "kg"),
            r_s=u.Q(1.0, "Mpc"),
            units=u.unitsystem("Mpc", "kg", "s", "rad"),
        )
        assert float(pot.params(0.0)["G"]) == 0.0
        msg = gp.precision.fits_dtype(pot, jnp.float32, 1e-2, 1e2)["potential"]
    assert msg is not None
    assert msg.startswith("G = 0.0e+00")


def test_fits_dtype_takes_a_static_g():
    """A ``G`` given as a `StaticQuantity`, like the default, is checked."""
    pot = gp.PlummerPotential(
        m_tot=u.Q(1e10, "Msun"),
        r_s=u.Q(1.0, "kpc"),
        units="galactic",
        constants={"G": u.StaticQuantity(4.5e-12, "kpc3 / (Msun Myr2)")},
    )
    out = gp.precision.fits_dtype(pot, jnp.float32, 1e-2, 1e2)
    assert all(v is None for v in out.values()), out


def test_fits_dtype_wants_normal_numbers():
    """A parameter that isn't a normal number of the dtype doesn't fit."""
    pot = gp.HarmonicOscillatorPotential(omega=u.Q(1e-40, "1/Myr"), units="galactic")
    msg = gp.precision.fits_dtype(pot, jnp.float32, 1e-3, 1e3)["potential"]
    assert msg == "omega = 1.0e-40 (frequency) is not a normal float32 number"


def test_fits_dtype_skips_zeros():
    """A parameter that is exactly zero has no magnitude to check."""
    pot = gp.HarmonicOscillatorPotential(
        omega=u.Q([0.0, 1.0, 2.0], "1/Myr"), units="galactic"
    )
    out = gp.precision.fits_dtype(pot, jnp.float32, 1e-3, 1e3)
    assert all(v is None for v in out.values()), out


def test_fits_dtype_array_parameter():
    """Every entry of an array parameter is checked."""
    bad = gp.HarmonicOscillatorPotential(
        omega=u.Q([1.0, 2.0, 1e40], "1/Myr"), units="galactic"
    )
    msg = gp.precision.fits_dtype(bad, jnp.float64, 1e-3, 1e3)
    assert all(v is None for v in msg.values()), msg
    msg = gp.precision.fits_dtype(bad, jnp.float32, 1e-3, 1e3)["potential"]
    assert msg is not None
    assert "omega" in msg


def test_fits_dtype_flags_nan():
    """A NaN parameter doesn't fit."""
    pot = gp.HarmonicOscillatorPotential(
        omega=u.Q([1.0, float("nan")], "1/Myr"), units="galactic"
    )
    msg = gp.precision.fits_dtype(pot, jnp.float32, 1e-3, 1e3)["potential"]
    assert msg is not None
    assert msg.startswith("omega = nan")


def test_fits_dtype_inverse_length_is_a_length():
    """``1 / length`` is checked with the length power, as the tests measure it."""
    pot = gp.HenonHeilesPotential(
        coeff=u.Q(1e20, "1/kpc"), timescale=u.Q(1.0, "Myr"), units="galactic"
    )
    msg = gp.precision.fits_dtype(pot, jnp.float32, 1e-3, 1e3)["gradient"]
    assert msg is not None
    assert msg.startswith("4 * 20.0 (coeff = 1.0e+20)")


def test_fits_dtype_counts_a_small_axis_ratio_as_a_longer_length():
    """The kernel forms ``z / q2``, so ``q2 = 0.02`` acts like a 50x longer length."""
    pot = gp.TriaxialNFWPotential(
        m=u.Q(1e12, "Msun"),
        r_s=u.Q(1.7e11, "kpc"),
        q1=0.5,
        q2=0.02,
        units="galactic",
    )
    r_min, r_max = 1.7e9, 1.7e11
    p = pot.params(0.0)
    xyz = jnp.asarray([2.0, 3.0, 6.0]) / 7 * r_max
    want = gp.triaxialnfw.gradient(p, xyz)
    p32 = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in p.items()}
    got = gp.triaxialnfw.gradient(p32, xyz.astype(jnp.float32))
    assert jnp.max(jnp.abs(got - want)) > 0.1 * jnp.max(jnp.abs(want))
    msg = gp.precision.fits_dtype(pot, jnp.float32, r_min, r_max)["gradient"]
    assert msg is not None
    assert "r_max * axis stretch" in msg


# At the edge of the budget with G = 1e-13: a small axis ratio also overflows
# near r_min (the density grows like 1 / q), and so does a large one (z / q
# acts like a shorter length).
_G_LOW = {"G": u.Q(1e-13, "kpc3 / (Msun Myr2)")}
_AT_THE_EDGE = {
    "r_s": u.Q(3.77167283310761e-9, "kpc"),
    "units": "galactic",
    "constants": _G_LOW,
}


@pytest.mark.parametrize(
    ("pot", "xyz"),
    [
        (
            gp.AxisymmetricGaussianPotential(
                m_tot=u.Q(44985021514695.55, "Msun"), q2=0.1, **_AT_THE_EDGE
            ),
            [1.0, 0.0, 0.0],
        ),
        (
            gp.TriaxialNFWPotential(
                m=u.Q(44985021514695.55, "Msun"), q1=1.0, q2=10.0, **_AT_THE_EDGE
            ),
            [0.0, 0.0, 1.0],
        ),
    ],
    ids=["flattened", "prolate"],
)
def test_fits_dtype_counts_axis_ratios_at_small_lengths(pot, xyz):
    """``r_min`` is moved by the axis ratios too, both below and above 1."""
    r_min, r_max = 3.771672833107609e-9, 3.771672833107609e-7
    module = getattr(gp, type(pot).__name__.removesuffix("Potential").lower())
    p = pot.params(0.0)
    x = jnp.asarray(xyz) * r_min
    p32 = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in p.items()}
    assert jnp.isfinite(module.density(p, x))
    assert jnp.isinf(module.density(p32, x.astype(jnp.float32)))
    msg = gp.precision.fits_dtype(pot, jnp.float32, r_min, r_max)["density"]
    assert msg is not None
    assert "r_min / axis stretch" in msg


def test_fits_dtype_axis_ratios_still_fit_a_galactic_disc():
    """A ``q2 = 0.1`` disc in galactic units from 0.01 to 100 kpc fits float32."""
    pot = gp.TriaxialHernquistPotential(
        m_tot=u.Q(1e11, "Msun"),
        r_s=u.Q(3.0, "kpc"),
        q1=1.0,
        q2=0.1,
        units="galactic",
    )
    out = gp.precision.fits_dtype(pot, jnp.float32, 1e-2, 1e2)
    assert all(v is None for v in out.values()), out


def test_axis_ratios_are_declared():
    """Each potential lists its dimensionless ``q...`` parameters as axis ratios."""
    for name in gp.__all__:
        cls = getattr(gp, name)
        if not (
            isinstance(cls, type)
            and issubclass(cls, gp.AbstractSinglePotential)
            and not inspect.isabstract(cls)
        ):
            continue
        qs = {
            k
            for k, f in cls.param_objs.items()
            if k.startswith("q") and str(f.dimensions) == "dimensionless"
        }
        assert qs == set(getattr(cls, "_axis_ratios", ())), name


def test_fits_dtype_skips_angles():
    """An angle doesn't change with the unit system, so a tiny one fits."""
    pot = gp.LongMuraliBarPotential(
        m_tot=u.Q(1e10, "Msun"),
        a=u.Q(4.0, "kpc"),
        b=u.Q(1.0, "kpc"),
        c=u.Q(1.0, "kpc"),
        alpha=u.Q(1e-40, "rad"),
        units="galactic",
    )
    out = gp.precision.fits_dtype(pot, jnp.float32, 1e-3, 1e1)
    assert all(v is None for v in out.values()), out


def test_fits_dtype_rejects_potentials_without_notes():
    """SCF has a public module, but no kernel with a note: `TypeError`."""
    nlm = jnp.zeros((2, 3, 3)).at[0, 0, 0].set(1.0)
    pot = gp.SCFPotential(
        m_tot=u.Q(1e12, "Msun"),
        r_s=u.Q(5.0, "kpc"),
        Snlm=nlm,
        Tnlm=jnp.zeros_like(nlm),
        units="galactic",
    )
    with pytest.raises(TypeError, match="scf"):
        gp.precision.fits_dtype(pot, jnp.float32, 1e-3, 1e3)


def test_fits_dtype_rejects_composites():
    """A potential with no kernel module raises `TypeError` naming its class."""
    pot = gp.CompositePotential(a=GALACTIC_NFW, b=GALACTIC_NFW)
    with pytest.raises(TypeError, match="CompositePotential"):
        gp.precision.fits_dtype(pot, jnp.float32, 1e-3, 1e3)


def test_fits_dtype_allows_r_min_zero():
    """``r_min = 0`` is allowed and raises no ``log10(0)`` warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = gp.precision.fits_dtype(GALACTIC_NFW, jnp.float32, 0.0, 1e3)
    assert all(v is None for v in out.values()), out
