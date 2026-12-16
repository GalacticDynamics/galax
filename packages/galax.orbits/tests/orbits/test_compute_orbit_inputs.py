"""`compute_orbit` takes `w0` as arrays or `(q, p)` quantities too."""

import jax
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp
from galax.orbits._src.legacy.funcs import evaluate_orbit

POT = gp.HernquistPotential(
    m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5.0, "kpc"), units="galactic"
)
TS = u.Q(jnp.linspace(0, 200, 5), "Myr")


def _qp(*, batch: bool):
    q = jnp.asarray([[8.0, 0, 1], [9.0, 1, 0]] if batch else [8.0, 0, 1])
    p = jnp.asarray([[0, 0.2, 0], [0, 0.25, 0.01]] if batch else [0, 0.2, 0])
    return q, p  # kpc, kpc/Myr


def _forms(q, p):
    """Return the new `w0` forms, built from `q`, `p` in the potential's units."""
    return {
        "array6": jnp.concat([q, p], axis=-1),
        "array tuple": (q, p),
        "quantity tuple": (u.Q(q, "kpc"), u.Q(p, "kpc/Myr")),
        "quantity tuple, other units": (
            u.Q(q * 1e3, "pc"),
            u.Q(p * 977.792221, "km/s"),
        ),
    }


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
@pytest.mark.parametrize("form", list(_forms(*_qp(batch=False))))
def test_same_orbit_as_phase_space_position(form: str, batch: bool):
    q, p = _qp(batch=batch)
    ref = go.compute_orbit(
        POT, gc.PhaseSpacePosition(q=u.Q(q, "kpc"), p=u.Q(p, "kpc/Myr")), TS
    )
    w0 = _forms(q, p)[form]

    orbit = go.compute_orbit(POT, w0, TS)
    jitted = jax.jit(lambda w: go.compute_orbit(POT, w, TS))(w0)

    assert orbit.shape == ref.shape
    for o in (orbit, jitted):
        assert jnp.allclose(
            u.ustrip("kpc", o.q.x), u.ustrip("kpc", ref.q.x), rtol=1e-5, atol=1e-5
        )
        assert jnp.allclose(
            u.ustrip("kpc/Myr", o.p.x),
            u.ustrip("kpc/Myr", ref.p.x),
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.parametrize("form", ["array6", "array tuple"])
def test_arrays_are_read_in_the_field_units(form: str):
    """Arrays are in the field's units, here pc and pc/Myr, not kpc and kpc/Myr."""
    pot_pc = gp.HernquistPotential(
        m_tot=u.Q(1e12, "Msun"),
        r_s=u.Q(5.0, "kpc"),
        units=u.unitsystem("pc", "Myr", "Msun", "rad"),
    )
    q, p = _qp(batch=True)
    ref = go.compute_orbit(POT, _forms(q, p)["quantity tuple"], TS)

    orbit = go.compute_orbit(pot_pc, _forms(q * 1e3, p * 1e3)[form], TS)

    assert jnp.allclose(
        u.ustrip("kpc", orbit.q.x), u.ustrip("kpc", ref.q.x), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("form", ["array6", "array tuple", "quantity tuple"])
@pytest.mark.parametrize("keyword_t", [False, True], ids=["t positional", "t keyword"])
def test_evaluate_orbit_takes_the_same_forms(form: str, *, keyword_t: bool):
    q, p = _qp(batch=True)
    w0 = _forms(q, p)[form]
    ref = go.compute_orbit(POT, w0, TS)

    orbit = evaluate_orbit(POT, w0, t=TS) if keyword_t else evaluate_orbit(POT, w0, TS)

    assert orbit.shape == ref.shape
    assert jnp.allclose(
        u.ustrip("kpc", orbit.q.x), u.ustrip("kpc", ref.q.x), rtol=1e-5, atol=1e-5
    )
