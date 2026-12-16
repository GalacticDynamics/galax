r"""Radial Poisson solve for each spherical harmonic mode.

.. math::

    \Phi_{lm}(r) = -\frac{4\pi G}{2l+1} \left[
        r^{-(l+1)} \int_0^r \rho_{lm}(r') r'^{l+2} dr'
        + r^l \int_r^\infty \rho_{lm}(r') r'^{1-l} dr'
    \right]

Boundary tails
--------------
Truncating the grid at ``r_min`` and ``r_max`` biases both integrals. The
power-law slope of :math:`\rho_{lm}` is estimated at each boundary from three
grid points and an analytic tail appended. Both tails are guarded for
convergence, but the two boundary-value gates deliberately differ: the inner
one requires :math:`|\rho_{lm}(r_\min)|` to exceed ``_active_tol`` times the
per-mode scale, while the outer one requires only
:math:`\rho_{lm}(r_\max) \neq 0`. See "Outer-tail sign" for why the inner
threshold is not reused at the outer boundary.

Choosing ``n_r``
----------------
The interior rule is cubic-Hermite quadrature in :math:`\log r`: the
trapezoid plus the endpoint-slope correction that makes it exact for cubics,
taking its slopes from the same not-a-knot fit the profiles are stored with.
Error is :math:`O(h^4)`. It still samples the :math:`r^{l+2}` factor rather
than integrating it, so the error grows with :math:`l` while :math:`\rho`
stays fixed. Measured against the closed form for :math:`\rho = r^{-1.5}`,
interior knots only:

======= ========= ========= =========
l       n_r=256   n_r=512   n_r=1024
======= ========= ========= =========
2       5.7e-7    3.6e-8    2.2e-9
4       5.2e-6    3.3e-7    2.1e-8
8       5.9e-5    3.9e-6    2.5e-7
12      2.5e-4    1.8e-5    1.1e-6
======= ========= ========= =========

So ``n_r`` should still rise with ``l_max``, but far more slowly than under a
second-order rule: one halving of the step buys a factor of sixteen, which
covers roughly eight levels of :math:`l`.

In float32 -- which is `galax`'s default, while the test suite forces x64 --
the rule reaches its round-off floor of a few times ``eps``, about 3e-7 on
the monopole above, at ``n_r`` near 256; refining past that buys nothing.
The second-order rule it replaces never got close enough to the floor for it
to matter, so this ceiling is new. At ``n_r=256`` the same measurement is
1.1e-3 under the trapezoid against 3.2e-7 here.

Two alternatives were measured and rejected. Integrating :math:`r^{l+2}`
exactly while interpolating only :math:`\rho` removes the :math:`l`
dependence but is 4.5x *less* accurate on a Hernquist monopole, because real
:math:`\rho_{lm}` profiles curve in log-log while that rule assumes they do
not. The plain trapezoid in :math:`r` is :math:`O(h^2)`: on a Hernquist
monopole over a wide bracket it gives 6.8e-5 at ``n_r=1024`` where this rule
gives 1.5e-10.

Sampling :math:`\rho_{lm}` *inside* each interval -- Gauss-Legendre nodes
rather than knots alone -- reaches 3.5e-16 with four nodes on 128 intervals,
but needs the density evaluated off the knot grid, which only the caller can
do.

Outer-tail sign
---------------
The outer-tail gate tests :math:`\rho_{lm}(r_\max) \neq 0`, not
:math:`\rho_{lm}(r_\max) > 0`. The sign carries no information about whether
the tail converges -- that is what the exponent decides -- so gating on it
would silently drop the correction for every mode whose outermost coefficient
happens to be negative, which is routine for :math:`l \ge 1`. For a triaxial
NFW halo at :math:`l_\max = 8` that would be 6 of the 15 retained modes,
worth 40-47% in those :math:`\Phi_{lm}` near :math:`r_\max` and 1.7% in
:math:`|a|` at :math:`r = 250` with :math:`r_\max = 300`.

Note the inner gate's ``_active_tol * scale_in`` threshold is deliberately *not*
mirrored here. That normaliser is the maximum over the samples the solve
*retains*, :math:`[r_{i_0}, r_\max]` -- not over the band the inner tail
extrapolates across, which is the complement and holds no sample. For a cusp
it is therefore set by the innermost retained sample and is ~9 orders of
magnitude larger than :math:`\rho_{lm}(r_\max)`, so reusing it would disable
the outer tail entirely.
"""

__all__: tuple[str, ...] = ()


from jaxtyping import Array, Float
from typing import Any, Final

import jax
import numpy as np

import quaxed.numpy as jnp

import galax.potential.custom_types as gt
from .spline import fit_log_spline

_ANCHOR_MARGIN: Final[int] = 8
r"""Knots between the last untrustworthy density sample and the tail's anchor.

`fit_log_spline` is a global solve, so a zeroed band leaves a perturbed
derivative around its edge that decays by ~0.27 per knot. Anchoring inside
that region integrates a corrupted slope; eight knots puts the anchor where
the step is no longer the dominant error. See `solve_poisson_profiles`.

A count of knots is the right unit for the *perturbation*, which decays per
knot however the grid is spaced. It is the wrong unit for the margin's
*cost*: the knots it skips are good density, and what the tail must then
model in their place is a log range, not a count. The pad's step is
``reach / min(2 n_r, _PAD_KNOTS)``, so on a coarse grid eight knots is an
enormous distance -- 9.3 decades at ``n_r = 6`` -- and the band
:math:`[0, r_{i_0}]` the tail replaces is
:math:`\exp(\exp_{in} \cdot \Delta\log r)` times the band actually lost.
That factor reached 3.3e4, which is how a 3% slope error became a 3378x
regression. `solve_poisson_profiles`' anchoring gate is what weighs it.

Anchoring needs ``_ANCHOR_MARGIN < min(2 n_r, _PAD_KNOTS)`` to have any
effect at all, since `build_expansion` clamps the anchor to ``lo``: at
``n_r = 4`` the inner pad is exactly eight knots and anchoring is inert.
"""


def _log_rel(x: Float[Array, "..."], floor: float, /) -> Float[Array, "..."]:
    r"""``log(|x| + floor)`` less a power-of-two constant.

    The constant is not differentiated, and cancels in the slopes this feeds. It
    keeps the second derivative ``-(dx / x)^2`` finite in float32 for ``|x|``
    above ~1e19. A window spanning more than the dtype's range keeps the plain
    log.

    An exact zero has no tangent. A mode that is numerically zero (``m != 0`` of
    an axisymmetric density) is round-off that cancels to exactly ``0.0`` at
    some radii and not others, and its tangent -- round-off too -- does not
    cancel with it. ``d log(|x| + floor)`` is then ``dx / floor``, ~1e211 in
    float64, which made the gradient of a ``SpatialSymmetry.NONE`` build ~5e251. The
    tangent is cut on the output, not the input: zeroing ``x``'s tangent first
    leaves ``0 / floor`` in the chain, which XLA compiled to a ``nan``.
    """
    a = jnp.abs(x) + floor
    # Scale by the inverse, not divide by the constant: under `jit` XLA folds
    # the tangent ``(da / ref) / (a / ref)`` into ``da * ref / (a * ref)``, and
    # ``a * ref`` underflows to ``0`` once ``a`` is below ~1e-154 in float64,
    # so a column of that size had a ``nan`` tangent. ``a * inv`` stays O(1).
    # Capped so that ``inv`` stays a normal number: XLA flushes ``exp2(-126)``
    # (float32) and ``exp2(-1023)`` (float64) to ``0``, which left a column
    # near the dtype's maximum unscaled and its second derivative ``nan``.
    top = jnp.finfo(a.dtype).maxexp - 3
    k = jnp.minimum(jnp.floor(jnp.log2(jnp.max(a))), top)
    inv = jax.lax.stop_gradient(jnp.exp2(-k))
    fits = jax.lax.stop_gradient(jnp.min(a) * inv >= jnp.finfo(a.dtype).tiny)
    inv = jnp.where(fits, inv, 1.0)
    u = a * inv
    # Replace the argument, not only the output, at an exact zero: the
    # unselected ``log(u)`` there has the curvature ``-1 / u^2``, which
    # overflows at ``u ~ floor``, and the cut's zero cotangent times that
    # ``inf`` made every second derivative through an exact zero ``nan``.
    zero = x == 0.0
    out: Array = jnp.log(jnp.where(zero, 1.0, u)) + jnp.where(
        zero, jax.lax.stop_gradient(jnp.log(u)), 0.0
    )
    return out


def _log_floor(x: Float[Array, "..."], /) -> float:
    r"""Smallest density this module will treat as non-zero.

    Used twice: as a floor inside ``log|rho|`` so an identically-zero mode
    gives an ordinary number rather than ``-inf``, and as a floor on
    ``scale_in`` so the relative gate cannot divide by zero for an all-zero
    column.

    Sized from the working dtype, not fixed. A float64 constant such as
    ``1e-300`` underflows to *exactly zero* in float32 -- which is what a
    caller gets, since `galax` does not enable x64 on import -- so the floor
    silently stops flooring and an identically-zero mode, routine for
    :math:`l \ge 1`, takes ``log(0)`` and poisons the gradient.

    Sixteen times the smallest normal keeps it clear of denormals while
    staying far below any density a unit system produces.
    """
    return 16.0 * float(np.finfo(x.dtype).tiny)


_SLOPE_TOL: Final[float] = 1e-6
"""Floor on the magnitude of a tail's exponent denominator.

The tail integrals divide by an exponent that passes through zero as the
fitted slope crosses the convergence boundary. Clamping keeps the division
finite under ``jit``; the tail is then *dropped* rather than scaled, since a
clamped denominator no longer represents the integral (see
`solve_poisson_profiles`).
"""


def _scaled_prefix(
    mult: Float[Array, "n-1"], term: Float[Array, "n-1"], first: Float[Array, ""], /
) -> Float[Array, "n"]:
    r"""``y_i = mult_i y_{i-1} + term_i``, with ``y_0 = first``.

    The Green's-function solution needs :math:`I/x^{l+1}` and :math:`x^l I`,
    never :math:`I` itself -- and only :math:`I` has a dynamic-range problem.
    On the padded grid at :math:`l = 8`, :math:`I_\mathrm{in}` reaches
    :math:`e^{104}`, past float32's :math:`e^{88.7}`, while
    :math:`I_\mathrm{in}/x^{l+1}` sits at :math:`e^{-2.7}`: the overflow is
    an artifact of forming the prefix sum before dividing it, not of the
    answer.

    Carrying the scaled quantity instead turns the prefix sum into this
    recurrence, where ``mult`` is :math:`(x_{i-1}/x_i)^{l+1} \le 1` and
    ``term`` is the panel already divided by :math:`x_i^{l+1}`, which is
    :math:`O(\rho x^2)`. Nothing large is ever formed.

    The failure it removes was silent: the overflow landed in the padded
    region and was sliced off, so values looked right while ``cumsum``'s
    reverse rule turned the ``inf`` into ``nan`` cotangents that reached the
    interior. Gradients were `nan` for :math:`l \ge 5` in float32 on an
    ordinary ``[0.05, 20]`` grid.

    `jax.lax.associative_scan` keeps this at ``cumsum``'s cost -- measured
    0.46 ms against 0.46 ms at 768 knots and 81 modes, 1.06 against 1.00 at
    2560 -- because a first-order linear recurrence composes:
    :math:`(A_2, b_2) \circ (A_1, b_1) = (A_2 A_1,\, A_2 b_1 + b_2)`.
    """

    def compose(
        lo: tuple[Array, Array], hi: tuple[Array, Array], /
    ) -> tuple[Array, Array]:
        a_lo, b_lo = lo
        a_hi, b_hi = hi
        return a_hi * a_lo, a_hi * b_lo + b_hi

    # The scan's first component *is* the prefix product of `mult`, which is
    # what carries `first` forward -- taking it from here rather than a second
    # `cumprod` is the difference between one scan and two.
    prefix_mult, scanned = jax.lax.associative_scan(compose, (mult, term))
    out: Float[Array, "n"] = jnp.concat([first[None], first * prefix_mult + scanned])
    return out


def _active_tol(x: Float[Array, "..."], /) -> float:
    r"""Relative threshold for a non-negligible *inner* boundary value.

    ``sqrt(eps)``, which is where the fixed ``1e-8`` came from: that is
    ``sqrt(eps)`` in float64. Taken from the working dtype instead, since in
    float32 ``1e-8`` is 0.08 eps -- below round-off, so the gate degenerates
    from "negligible" to "exactly zero".

    Applies to the inner tail only -- the outer tail gates on
    :math:`\rho_{lm}(r_\max) \neq 0` instead, because this threshold is taken
    against ``scale_in``, the per-mode maximum over the samples the solve
    retains. For a cusp that is set by the innermost retained sample and
    would reject every mode at the outer boundary.
    """
    return float(np.sqrt(np.finfo(x.dtype).eps))


def gl_log_nodes(
    log_r: Float[Array, "n_r"], k: int, /
) -> tuple[Float[Array, "n_r-1 k"], Float[Array, "n_r-1 k"]]:
    r"""Gauss-Legendre nodes and weights for :math:`\int \cdot\, d(\log r)`.

    One ``k``-point rule per interval, so the caller can sample a density
    *between* knots. ``k`` is static: the Legendre abscissae come from `numpy`
    at trace time.

    Node positions are affine in ``log_r``, so evaluating this on raw
    :math:`\log r` and on the recentred :math:`\log x` gives the same nodes
    shifted by the same constant -- which is why `solve_poisson_profiles` can
    recompute them internally and still agree with a caller that used this
    helper to place its density samples.
    """
    # Cast to the caller's dtype: `leggauss` returns float64, and under
    # x64 that silently promotes a float32 `log_r` all the way through the
    # solve -- a dtype the caller did not ask for, at twice the cost.
    nodes, weights = (
        jnp.asarray(a, dtype=log_r.dtype) for a in np.polynomial.legendre.leggauss(k)
    )
    lo, hi = log_r[:-1, None], log_r[1:, None]
    half = 0.5 * (hi - lo)
    return 0.5 * (lo + hi) + half * nodes, half * weights


@jax.jit
def solve_poisson_profiles(
    r_knots: Float[Array, "n_r"],
    rho_lm: Float[Array, "n_r n_modes"],
    l_per_mode: Float[Array, "n_modes"],
    G: gt.Sz0,
    /,
    rho_gl: Float[Array, "n_r-1 k n_modes"] | None = None,
    first_ok: Float[Array, "n_modes"] | None = None,
) -> tuple[
    Float[Array, "n_r n_modes"],
    Float[Array, "n_r n_modes"],
    Float[Array, "n_r n_modes"],
]:
    r"""Solve the radial Poisson equation for every mode.

    ``l_per_mode`` carries :math:`l` as a float per column of ``rho_lm``, in
    the same order. The solve runs as a `jax.lax.scan` over modes rather than
    an unrolled Python loop: one compiled body instead of
    :math:`(l_\max+1)^2` XLA subgraphs, which dominates trace and compile time
    at :math:`l_\max = 8`.

    A `jax.vmap` of the same body is bit-identical and somewhat faster at
    runtime (measured: 81 modes at ``n_r=512``, 2.44 ms -> 1.99 ms; 289
    modes, 7.22 ms -> 4.35 ms) with comparable trace and compile time, so the
    scan is not a runtime optimization over `vmap` -- only over the unrolled
    loop. The gap is a few ms inside a one-off build compile, which is not
    worth the churn of changing it.

    Raises
    ------
    ValueError
        If ``r_knots`` has fewer than 3 entries, or if ``rho_gl`` is given
        and its shape is not ``(n_r - 1, k, n_modes)``. Both are checked at
        trace time, since both are shape errors; the second matters because
        a mismatched ``rho_gl`` broadcasts rather than failing, and would
        otherwise return finite numbers from the wrong integrals.

    Notes
    -----
    ``first_ok`` has one integer-valued entry per mode: the index of the first
    knot whose ``rho_lm`` can be trusted, with everything below it standing
    for samples the caller could not represent and zeroed. The inner tail is
    then anchored `_ANCHOR_MARGIN` knots above that one (on either path)
    instead of at knot 0, where the zeroed samples would switch it off.
    Omitting it, or an anchor the gate rejects, gives the unanchored solve.
    The profiles at knots below the anchor are not meaningful, since their
    inner integral is dropped, so the caller must discard them, as
    `build_expansion` does. Nothing validates ``first_ok``.

    Anchoring models ``[0, r_anchor]`` as the power law fitted at the anchor.
    That is a prior and not a measurement: a core or break inside the zeroed
    band is invisible to it and is over-counted as a cusp. See
    `MultipoleProfilePotential.from_density` for the size of the effect and
    the float64 workaround.
    """
    # Three knots is what the boundary slope fits need -- `rho_col[tri]`
    # inward, `rho_col[-3:]` outward. A short grid does not fail on its own:
    # static slicing clamps, so two knots give a silently 2-point fit and one
    # gives `nan`. `n_r` is a shape, so this is checked at trace time and
    # costs nothing at runtime.
    if (n_r := r_knots.shape[0]) < 3:
        msg = f"The radial Poisson solve needs at least 3 radial knots, got {n_r}."
        raise ValueError(msg)

    # Shapes are static, so this is a trace-time check that costs nothing at
    # runtime -- and it has to be explicit, because the failure it catches is
    # silent. A `rho_gl` whose interval axis is 1 broadcasts against the
    # `(n_r-1, k)` weights instead of failing, and the solve returns finite,
    # plausible numbers computed from the wrong integrals.
    if rho_gl is not None:
        # `rho_gl.shape[1]` is read to name `k` in the message below, so rank
        # is checked first -- otherwise a 1-D array dies with `IndexError:
        # tuple index out of range` from inside the guard meant to explain it.
        if rho_gl.ndim != 3:
            msg = (
                "rho_gl must be 3-D with shape (n_r - 1, k, n_modes), got "
                f"{rho_gl.ndim}-D with shape {rho_gl.shape}."
            )
            raise ValueError(msg)
        if rho_gl.shape[1] < 1:
            # Otherwise this reaches `leggauss` and dies with "deg must be a
            # positive integer", which names neither `rho_gl` nor the caller.
            msg = (
                "rho_gl must have at least one Gauss-Legendre node per "
                f"interval, got shape {rho_gl.shape}."
            )
            raise ValueError(msg)
        want = (n_r - 1, rho_gl.shape[1], rho_lm.shape[1])
        if rho_gl.shape != want:
            msg = (
                f"rho_gl must have shape (n_r - 1, k, n_modes) = {want} to "
                f"match r_knots and rho_lm, got {rho_gl.shape}."
            )
            raise ValueError(msg)

    # Work in x = r / r_c, with r_c the log-midpoint of the grid. Every
    # exponent below is then bounded by (l + 2) times *half* the grid's log
    # range instead of (l + 2) |log r|, which is what otherwise overflows:
    # `f_in` carries exp((l+2) log r) while `phi_col` divides it back out by
    # exp(-(l+1) log r), so the intermediate can exceed DBL_MAX even when the
    # ratio is perfectly ordinary, and inf * 0 is a nan. Unreachable in kpc,
    # but |log r| ~ 50 in metres puts l_max ~ 12 within reach of the cliff.
    #
    # The substitution is exact: under r -> e^c r at fixed rho, both
    # r^-(l+1) Int rho r'^(l+2) dr' and r^l Int rho r'^(1-l) dr' pick up
    # exactly e^(2c), so one factor restores the answer at the end.
    log_rc = 0.5 * (jnp.log(r_knots[0]) + jnp.log(r_knots[-1]))
    log_r = jnp.log(r_knots) - log_rc
    # Powers of x are the same for every mode, so they are formed once here
    # rather than inside the scan. Every power the body needs follows from
    # these by multiplication. Powers involving `l` are formed as scaled
    # exponentials inside the body instead -- see `_scaled_prefix` for why
    # the unscaled ones cannot be formed at all.
    x = jnp.exp(log_r)
    x2 = x * x
    du = jnp.diff(log_r)
    du2_12 = du * du / 12.0
    # Gauss-Legendre sampling, when the caller supplied it. The nodes are
    # recomputed here on the recentred `log_r`; `gl_log_nodes` is affine, so
    # these are the caller's nodes shifted by `log_rc`, which is exactly the
    # shift `x` already carries. Weights are interval widths and so are
    # unaffected by the shift.
    if rho_gl is not None:
        log_gl, w_gl = gl_log_nodes(log_r, rho_gl.shape[1])

    # One batched not-a-knot fit for every mode, hoisted out of the scan: the
    # integrands differ per mode only by a power of x, which differentiates
    # exactly, so d(rho x^k)/d(log x) = x^k (drho + k rho). Fitting rho once
    # here instead of each integrand inside the body turns two tridiagonal
    # solves per mode into one solve for all of them -- 32 ms -> 1.8 ms at 81
    # modes, n_r=512 -- and differentiates the smooth profile rather than the
    # steep integrand.
    drho_lm = fit_log_spline(log_r, rho_lm)

    def one_mode(
        _: None,
        xs: tuple[
            Float[Array, "n_r"],
            Float[Array, "n_r"],
            Any,
            Float[Array, ""],
            Float[Array, ""],
        ],
    ) -> tuple[None, tuple[Array, Array, Array]]:
        rho_col, drho_col, rho_gl_col, l, i0f = xs
        i0 = i0f.astype(jnp.int32)
        # Named for x, not r: `log_r` is already centred, so this is x^l.
        # Integrands for d(log x), not dx: the dx -> x d(log x) Jacobian is
        # folded in, so these carry one more power of x than the dr form.
        # Everything below is scaled: the *unscaled* I_in reaches log 104 at
        # l=8 on the padded grid, past float32's 88.7, while the quantity it
        # feeds -- I_in / x^(l+1) -- sits at log -2.7. See `_scaled_prefix`.
        # `du_in`/`du_out` are the log-distance from each knot to the right
        # and left end of its interval, both <= 0, so every exponent here is
        # bounded above by 2 log x.
        g_in = rho_col * x2  # rho x^2, after the x^(l+1) is divided out
        g_out = rho_col * x2
        # d(rho x^k)/d(log x), exact in the power, splined in rho.
        d_in = x2 * (drho_col + (l + 3.0) * rho_col)
        d_out = x2 * (drho_col + (2.0 - l) * rho_col)

        def panels(
            g: Float[Array, "n_r"],
            d: Float[Array, "n_r"],
            lo: Array,
            hi: Array,
            /,
        ) -> Array:
            """Per-interval integral of ``g`` against d(log x).

            The trapezoid plus the endpoint-slope correction that makes it
            exact for cubics. ``lo`` and ``hi`` scale each endpoint to the
            end of its own interval that the recurrence divides by, so they
            are per-interval vectors, not a matrix to take a diagonal of.
            """
            out: Array = 0.5 * (g[:-1] * lo + g[1:] * hi) * du - du2_12 * (
                d[1:] * hi - d[:-1] * lo
            )
            return out

        if rho_gl is not None:
            # Exact for anything the k-point rule integrates, which for a
            # smooth profile is machine precision -- the interpolation error
            # the Hermite rule carries is gone, because rho is *sampled*
            # inside the interval rather than reconstructed across it.
            # (l+1)(log x_node - log x_right) <= 0 and l(log x_left -
            # log x_node) <= 0, so both exponents are bounded by 2 log x.
            p_in = jnp.sum(
                w_gl
                * rho_gl_col
                * jnp.exp((l + 1.0) * (log_gl - log_r[1:, None]) + 2.0 * log_gl),
                axis=1,
            )
            p_out = jnp.sum(
                w_gl
                * rho_gl_col
                * jnp.exp(l * (log_r[:-1, None] - log_gl) + 2.0 * log_gl),
                axis=1,
            )
        else:
            # The knot-only rule scales the same way, and the scalings are
            # one-dimensional: the inner recurrence divides by the interval's
            # right end, so its left endpoint picks up exp(-(l+1) du) and its
            # right endpoint picks up 1; the outer divides by the left end,
            # so the roles swap with exponent l. Forming these as (n_r-1, n_r)
            # broadcasts and taking diagonals cost 52 MB per direction per
            # mode at n_r = 2560, for n values.
            ones = jnp.ones_like(du)
            p_in = panels(g_in, d_in, jnp.exp(-(l + 1.0) * du), ones)
            p_out = panels(g_out, d_out, ones, jnp.exp(-l * du))

        floor = _log_floor(rho_col)

        # -- inner tail (0 -> r_min), rho_lm ~ A_in r^alpha_in --------------
        # Anchor the tail at the first trustworthy knot, not at index 0.
        #
        # The pad is sampled from the caller's density, and where that density
        # is not representable those samples are zeroed (`_drop_nonfinite`).
        # Anchoring at index 0 regardless then fails twice over: the slope is
        # fitted to zeros, and the gate below sees `rho[0] == 0` and drops the
        # tail entirely -- so the band it should have covered is lost on top
        # of the zeroed samples. That compounding is what cost 11% of the
        # monopole on a steep cusp, and up to 100% when the unrepresentable
        # band sat mid-pad rather than at its edge.
        #
        # `i0` is the index just past the deepest untrustworthy sample, so
        # everything from there up is real. The tail then models `[0, r_i0]`
        # as the power law fitted at `i0`, which is the same model it always
        # used, just started where the data begins.
        #
        # The margin is not optional. `drho_lm` comes from `fit_log_spline`,
        # a *global* tridiagonal solve, so the zero-to-real step perturbs the
        # fitted derivative either side of it, decaying ~0.27 per knot. Panel
        # `i0` reads `d[i0]`, so anchoring at the step integrates a corrupted
        # slope; `_ANCHOR_MARGIN` documents the offset this buys.
        i0 = jnp.where(i0 > 0, i0 + _ANCHOR_MARGIN, 0)
        # An anchor past the data has no inner band left to model, so do not
        # anchor at all rather than slide it inward -- clipping to `n - 3`
        # would zero every panel and fit the whole integral at `r_max`. See
        # `test_an_out_of_range_anchor_falls_back_instead_of_sliding`.
        # Unreachable from `build_expansion`; guarded here because `first_ok`
        # is this function's own public parameter.
        i0 = jnp.where(i0 <= log_r.shape[0] - 3, i0, 0)
        tri = i0 + jnp.arange(3)
        log_r_in = log_r[tri]
        log_rho_in = _log_rel(rho_col[tri], floor)
        slopes_in = jnp.diff(log_rho_in) / jnp.diff(log_r_in)
        # Anchor only when doing so beats not doing so. Both sides are
        # known here, so this is a break-even test rather than a threshold.
        #
        # Cost: the tail is `rho_i0 r_i0^(l+3) / exp_in`, so a slope error
        # `d_alpha` is a relative error `d_alpha / exp_in`, and the two
        # pairwise slopes disagreeing *is* the fit's own estimate of
        # `d_alpha`. Call that `R`.
        #
        # Benefit: not anchoring loses `[0, r_first_ok]` outright, while
        # anchoring models the larger `[0, r_i0]` -- larger by
        # `exp(exp_in * span)` for `rho ~ r^alpha`, since the integral goes
        # as `r^exp_in`. So the error anchoring introduces, measured against
        # the error it removes, is `(R / exp_in) * exp(exp_in * span)`, and
        # anchoring is worth it exactly when that is below 1. Taken in logs
        # so the exponential cannot overflow before the comparison.
        #
        # The `/ exp_in` is the step above, not a detail: `R` is the absolute
        # slope error, and what the tail carries is the *relative* one. The
        # two differ by `exp_in`, which is 0.1 for a `gamma = 2.9` monopole,
        # so dropping it shifts the break-even point by an order of
        # magnitude. Removing the `- jnp.log(exp_cand)` term fails
        # `test_anchoring_is_never_worse_than_an_unanchored_solve` at
        # `gamma = 2.9, n_r = 5` and `6` and `gamma = 2.5, n_r = 7` -- the
        # steep cusps, where `exp_in` is smallest and the factor largest.
        #
        # The benefit term is understated: not anchoring leaves a *spurious*
        # contribution
        # in as well as losing the band: `drho_lm` is a global spline fit, so
        # the zeroed knots carry non-zero fitted derivative and panel
        # `first_ok - 1` straddles a zero-to-real step (see the panel-dropping
        # comment below). Anchoring removes that too, and it is not counted
        # here, so the rule errs toward declining. That is the safer
        # direction, and it is why this is written as a one-sided test rather
        # than a two-sided one.
        #
        # Bounding `R` alone against a constant cannot work: `R` does not see
        # `span`, so the same fit quality is worth having on a fine grid and
        # catastrophic on a coarse one, and the two populations overlap
        # completely in `R`.
        #
        # `exp_cand <= 0` is a divergent tail, rejected here rather than
        # downstream: the convergence gate below zeroes `dI_in` but cannot
        # un-zero the panels, which would discard the band and put nothing in
        # its place. The clause is explicit rather than load-bearing --
        # `jnp.log` already sends a negative `exp_cand` to `nan` and a zero
        # one to `-inf`, either of which fails the comparison -- but the
        # condition it states is the reason the comparison is safe, so it is
        # written down rather than left to be rediscovered. `nan` slopes, from
        # an out-of-range `tri`, land in the same fallback the same way.
        #
        # What this test CANNOT see: `slopes_in` is read at `i0` and above,
        # while the band the tail extrapolates across, `[0, r_i0]`, lies
        # entirely below it and holds no sample at all -- it is by
        # construction the band that was zeroed. So the fit's own
        # self-consistency bounds the model's *local* quality, never its
        # validity where it is actually used. A density that is a clean power
        # law above the overflow radius and something else below it passes
        # with `|s1 - s0|` at round-off, which is maximal confidence drawn
        # from an absence of data.
        #
        # The worst such density hides a core or break under the overflow
        # radius. Measured float32, [1e-4, 1e4]: a core at gamma = 2.99 is up
        # to 140x worse than not anchoring, and a broken power law up to 570x.
        # It is not a narrow resonance: once the core is well under the
        # overflow radius the samples above it are identical to a pure cusp's,
        # so the excess stays (still 8x at rc = 1e-18) and no gate can remove
        # it. Pinned by `_FAMILY` and the core test in `test_build_sweeps.py`, and
        # tracked in #958.
        #
        # The fallback is `i0 = 0`, not merely dropping the tail: anchoring
        # also zeroes every panel below the anchor, including panels over
        # density that is perfectly good.
        exp_cand = jnp.mean(slopes_in) + l + 3.0
        span = log_r[i0] - log_r[jnp.maximum(i0 - _ANCHOR_MARGIN, 0)]
        i0 = jnp.where(
            (exp_cand > 0.0)
            & (
                jnp.log(jnp.abs(slopes_in[1] - slopes_in[0]))
                - jnp.log(exp_cand)
                + exp_cand * span
                < 0.0
            ),
            i0,
            0,
        )
        tri = i0 + jnp.arange(3)
        log_r_in = log_r[tri]
        log_rho_in = _log_rel(rho_col[tri], floor)
        alpha_in = jnp.mean(jnp.diff(log_rho_in) / jnp.diff(log_r_in))
        exp_in = alpha_in + l + 3.0
        safe_in = jnp.where(jnp.abs(exp_in) > _SLOPE_TOL, exp_in, _SLOPE_TOL)
        # The amplitude never appears on its own. Writing the tail as
        # `A_in r_min^exp_in` with `A_in = rho_0 r_min^-alpha_in` would form
        # `exp(-alpha_in log r_min)` first, and `alpha_in` is a three-point
        # slope of a mode that may be pure round-off -- 400+ is routine, so
        # that intermediate overflows to `inf` and `inf * exp(-large)` gives
        # `nan`, poisoning the column and then, through `fit_log_spline`, the
        # whole build. The powers cancel exactly,
        #     A_in r_min^(alpha_in + l + 3) = rho_0 r_min^(l + 3) ,
        # so forming the product directly keeps the exponent bounded by
        # (l + 3) times half the grid's log range, the same bound the
        # recentering above already guarantees. This is also what the outer
        # tail below does.
        dI_in = rho_col[i0] * x2[i0] / safe_in  # already / x_i0^(l+1)
        # The clamp keeps the division finite under jit, but a clamped
        # denominator no longer represents the integral: at exp_in = 1e-9 the
        # true tail is ~1e3 times what `_SLOPE_TOL` yields. Inside the clamped
        # window the tail is therefore dropped, not scaled -- the same
        # conservative treatment as just across the exp_in <= 0 boundary.
        # Normalise by the retained column, not the whole one. Zeroing leaves
        # the whole column's maximum at `first_ok`, its deepest surviving
        # sample, which for a cusp is the largest by far; `rho_col[i0]` sits
        # `_ANCHOR_MARGIN` knots above that, smaller by
        # `exp(-alpha * margin * step)`. Once the ratio falls below
        # `sqrt(eps)` the gate rejects and the tail is dropped -- the exact
        # failure the anchor exists to prevent, re-created by its own margin.
        # Before anchoring, `i0` was always 0 and the two were the same
        # quantity, so the gate could never fire this way.
        #
        # This is the activity test -- "is there any density here at all" --
        # not a test on the modelled band, so the retained column is the
        # right reference and it is strictly more permissive than the whole
        # one. What bounds the *modelled* band is the anchoring test above.
        scale_in = (
            jnp.max(
                jnp.where(jnp.arange(rho_col.shape[0]) >= i0, jnp.abs(rho_col), 0.0)
            )
            + floor
        )
        dI_in = jnp.where(
            (jnp.abs(rho_col[i0]) > _active_tol(rho_col) * scale_in)
            & (exp_in > _SLOPE_TOL),
            dI_in,
            0.0,
        )
        # Feed the tail in at `i0` rather than seeding index 0, and drop every
        # panel at or below it. `_scaled_prefix`'s `term[j]` lands in `y[j+1]`,
        # so `term[i0-1]` is the one that carries `y[i0]`.
        #
        # Injecting rather than seeding keeps the scaling local: the seed would
        # have to be divided back through the prefix product of `mult`, which
        # is `(x_i0/x_0)^(l+1)` and overflows for exactly the deep `i0` this
        # exists to handle. The panel is already in `x_i0^(l+1)` units.
        #
        # Every panel below the anchor goes because `dI_in` replaces them: it
        # carries the whole of `[0, r_i0]`, so anything left under `i0` would
        # be counted twice. That sweep also removes panel `first_ok - 1`, the
        # one that straddles the zero-to-real step -- `p_in[i0-1]` itself does
        # not, since the margin puts both its samples above `first_ok`.
        panel_idx = jnp.arange(p_in.shape[0])
        p_in = jnp.where(panel_idx < i0, 0.0, p_in)
        p_in = p_in + dI_in * (panel_idx == i0 - 1)
        a_in = _scaled_prefix(
            jnp.exp(-(l + 1.0) * du), p_in, jnp.where(i0 == 0, dI_in, 0.0)
        )

        # -- outer tail (r_max -> inf), rho_lm ~ A_out r^alpha_out ----------
        log_rho_out = _log_rel(rho_col[-3:], floor)
        alpha_out = jnp.mean(jnp.diff(log_rho_out) / jnp.diff(log_r[-3:]))
        active_out = jnp.abs(rho_col[-1]) > 0.0
        denom = l - alpha_out - 2.0
        safe_out = jnp.where(jnp.abs(denom) > _SLOPE_TOL, denom, _SLOPE_TOL)
        dI_out = rho_col[-1] * x2[-1] / safe_out  # already * x_-1^l
        # Same reasoning as the inner tail: `denom` in (0, _SLOPE_TOL] passes
        # the convergence test but is clamped in the division, so drop the
        # tail there rather than under-weight it by an arbitrary factor.
        dI_out = jnp.where(active_out & (denom > _SLOPE_TOL), dI_out, 0.0)
        a_out = _scaled_prefix(jnp.exp(-l * du)[::-1], p_out[::-1], dI_out)[::-1]

        # The two integrals carry the derivatives too. Differentiating
        #     Phi = pref (x^-(l+1) I_in + x^l I_out)
        # in log x, the dI/d(log x) terms are +rho x^2 and -rho x^2 and cancel
        # exactly, so dPhi needs no new quadrature; the second derivative
        # keeps one surviving rho x^2, which is just Poisson's equation.
        pref = -4.0 * jnp.pi * G / (2.0 * l + 1.0)
        phi_col = pref * (a_in + a_out)
        dphi_col = pref * (-(l + 1.0) * a_in + l * a_out)
        d2phi_col = pref * ((l + 1.0) ** 2 * a_in + l * l * a_out) + (
            4.0 * jnp.pi * G * rho_col * x2
        )
        return None, (phi_col, dphi_col, d2phi_col)

    gl_T = (
        jnp.zeros((l_per_mode.size, 0, 0))
        if rho_gl is None
        else jnp.moveaxis(rho_gl, -1, 0)
    )
    # Index from which each mode's density is trustworthy; 0 when all of it
    # is. Anchors the inner tail -- see `one_mode`.
    ok0 = (
        jnp.zeros_like(l_per_mode)
        if first_ok is None
        else jnp.clip(first_ok, 0, rho_lm.shape[0] - 3).astype(l_per_mode.dtype)
    )
    _, cols = jax.lax.scan(one_mode, None, (rho_lm.T, drho_lm.T, gl_T, l_per_mode, ok0))
    # Every profile scales the same way under the recentring: Phi picks up
    # exp(2 log_rc), and d/d(log x) = d/d(log r) leaves that factor alone.
    scale = jnp.exp(2.0 * log_rc)
    phi, dphi, d2phi = (c.T * scale for c in cols)
    return phi, dphi, d2phi


@jax.jit
def solve_poisson_lm(
    r_knots: Float[Array, "n_r"],
    rho_lm: Float[Array, "n_r n_modes"],
    l_per_mode: Float[Array, "n_modes"],
    G: gt.Sz0,
    /,
) -> Float[Array, "n_r n_modes"]:
    r""":math:`\Phi_{lm}` alone, for callers that do not need the derivatives.

    See `solve_poisson_profiles`, which this delegates to unchanged.
    """
    phi: Float[Array, "n_r n_modes"] = solve_poisson_profiles(
        r_knots, rho_lm, l_per_mode, G
    )[0]
    return phi
