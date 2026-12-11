"""Real and imaginary parts of the spherical harmonics. Private API."""

__all__: tuple[str, ...] = ()

import math

from jaxtyping import Array, Float

import quaxed.numpy as jnp
from spexial import sph_harm_y_cart_all_terms

import galax.potential.custom_types as gt


def iter_Ylm(
    l_max: int, uvec: gt.BtSz3, /
) -> list[tuple[int, int, Float[Array, "*batch"], Float[Array, "*batch"]]]:
    r"""Give ``(l, m, Re Y_lm, Im Y_lm)`` for every ``0 <= m <= l <= l_max``.

    Evaluated from the Cartesian direction as :math:`N_{lm} p_l^m(z/r)
    ((x+iy)/r)^m`. That form is polynomial in :math:`x` and :math:`y`, so it
    is differentiable on the z-axis; a :math:`(\theta, \phi)` form is not,
    and autodiff through one returns ``nan`` for every term, :math:`m = 0`
    included.

    Uses `spexial`, not `jax.scipy.special.sph_harm_y`, which pairs ``l[i]``
    with ``theta[i]`` instead of broadcasting and whose pole derivatives are
    non-finite.

    Uses ``..._all_terms``, not ``..._all``: the stacked table stops XLA
    folding each term into the caller's summation, measured at 17.7 s against
    10 ms for ``l_max = 12`` over a million positions.
    """
    terms = sph_harm_y_cart_all_terms(l_max, l_max, uvec)
    return [
        (l, m, terms[l][m].real, terms[l][m].imag)
        for m in range(l_max + 1)
        for l in range(m, l_max + 1)
    ]


def iter_solid_harmonics(
    l_max: int, xyz: gt.BtSz3, /
) -> list[tuple[int, int, Float[Array, "*batch"], Float[Array, "*batch"]]]:
    r"""Give ``(l, m, Re R_l^m, Im R_l^m)`` for every ``0 <= m <= l <= l_max``.

    :math:`R_l^m(x) = r^l Y_l^m(\hat{x})` is the regular solid harmonic, a
    homogeneous polynomial of degree :math:`l` in :math:`x, y, z`. It is built
    from the position itself, with no unit direction, so it and all its
    derivatives are exact at the origin. `iter_Ylm` needs :math:`\hat{x}`,
    which has no limit at :math:`x = 0`.

    The recurrence is the one `iter_Ylm` runs through `spexial`, written on
    :math:`Q_l^m = r^{l-m} q_l^m(z/r)`:
    :math:`Q_l^m = a_{lm} (z Q_{l-1}^m - b_{lm} r^2 Q_{l-2}^m)`, from the
    constant :math:`Q_m^m = q_m^m`, and :math:`R_l^m = Q_l^m (x + iy)^m`.
    Same normalization, Condon-Shortley phase and order as `iter_Ylm`.
    """
    # ponytail: spexial's seed and step are private, so they are restated here;
    # move this to spexial as a public solid-harmonic table if a second user appears.
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    r2 = x * x + y * y + z * z
    out = []
    re_k, im_k = jnp.ones_like(x), jnp.zeros_like(x)
    for m in range(l_max + 1):
        if m > 0:  # (x + iy)^m, one complex multiply per order
            re_k, im_k = re_k * x - im_k * y, re_k * y + im_k * x
        log_seed = (
            0.5 * math.log((2 * m + 1) / (4 * math.pi))
            + 0.5 * math.lgamma(2 * m + 1)
            - m * math.log(2)
            - math.lgamma(m + 1)
        )
        q_prev = jnp.zeros_like(z)
        q_cur = jnp.full_like(z, (-1.0) ** m * math.exp(log_seed))
        for l in range(m, l_max + 1):
            if l == m + 1:  # b = 0 here; skipping it keeps 0 * inf out at huge |x|
                q_prev, q_cur = q_cur, math.sqrt(2 * m + 3) * z * q_cur
            elif l > m:
                a = math.sqrt((4 * l * l - 1) / (l * l - m * m))
                b = math.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1))
                q_prev, q_cur = q_cur, a * (z * q_cur - b * r2 * q_prev)
            out.append((l, m, q_cur * re_k, q_cur * im_k))
    return out
