#!/usr/bin/env bash
# Verify the install shapes that matter:
#   1. a bare `pip install galax` gives a working core plus the astropy interop
#   2. a single interop package installs on its own
#   3. `galax.coordinates` installs on its own, without the heavier portions
#   4. `galax.potential` installs with coordinates but without dynamics
#   5. `galax.dynamics` installs on its own, pulling the portions below it
#   6. `galax.actionangle` installs on its own, without dynamics
#   7. `galax.fields` installs on its own, without dynamics
#   8. `galax.orbits` installs with fields, coordinates and potential, without dynamics
#   9. `galax.nbody` installs with orbits and the portions below it, without dynamics
#  10. `galax.streams` installs with orbits and the portions below it, without dynamics
#  11. `galax.df` installs with coordinates and potential, without orbits or dynamics
#  12. `galax.interop.expcode` installs with potential, without dynamics or other interop
#  13. `galax.simulation` installs on its own, without another portion
#
# Both need a clean environment: the dev venv has every extra installed, so it
# cannot tell a required dependency from an optional one.
set -euo pipefail

WHEELS=$(mktemp -d)

# hatchling's version-file hook writes `_version.py` into each package's source
# tree, and those gitignored files back the editable dev install. Building as
# 999.0.0 (below) would leave `galax.interop.<lib>.__version__` reading 999.0.0
# after every run, so put them back on exit.
VERSION_FILES=()
for p in packages/*/; do
  # galax.interop.gala -> galax/interop/gala; galax.coordinates -> galax/coordinates
  leaf=$(basename "$p")
  VERSION_FILES+=("${p}src/${leaf//.//}/_version.py")
done
BACKUP=$(mktemp -d)
for f in "${VERSION_FILES[@]}"; do
  if [[ -e "$f" ]]; then cp -p "$f" "$BACKUP/$(echo "$f" | tr / _)"; fi
done
restore_version_files() {
  for f in "${VERSION_FILES[@]}"; do
    saved="$BACKUP/$(echo "$f" | tr / _)"
    if [[ -e "$saved" ]]; then cp -p "$saved" "$f"; else rm -f "$f"; fi
  done
  rm -rf "$WHEELS" "$BACKUP"
}
trap restore_version_files EXIT

# Build every distribution as 999.0.0, a final release above anything published.
# This does three jobs at once: a published PyPI version can never satisfy an
# install by name (so we cannot test the wrong artifact), the `>0.0.3` pins between
# distributions resolve from the local build, and no `--prerelease=allow` is
# needed -- which would also let the resolver pick pre-release *third-party*
# versions, and a pre-release dependency can break `import galax` outright.
export SETUPTOOLS_SCM_PRETEND_VERSION=999.0.0

echo "== building wheels and sdists =="
# Both, because an sdist can be broken in ways a wheel is not: hatchling's
# default sdist include differs from the wheel's `packages = [...]`, so a
# package can build a correct wheel and an sdist that omits its own source.
uv build -o "$WHEELS" .
for p in packages/*/; do
  uv build -o "$WHEELS" "$p"
done

echo "== every distribution produced both artifacts =="
for p in . packages/*/; do
  name=$(basename "$(cd "$p" && pwd)")
  [[ "$p" == "." ]] && name="galax"
  norm="${name//./_}"
  ls "$WHEELS/${norm}"-*.whl    >/dev/null || { echo "no wheel for $name"; exit 1; }
  ls "$WHEELS/${norm}"-*.tar.gz >/dev/null || { echo "no sdist for $name"; exit 1; }
done

echo "== every package wheel actually contains its source =="
# `uv build` builds each wheel *from* its sdist, so an sdist that omits its source
# gives an empty wheel. Shapes 1 and 2 only import galax, astropy and gala; this
# covers galpy and matplotlib too.
#
# The root is skipped deliberately: it is metadata-only, and the assertion just
# below is its exact opposite. Package wheels are named `galax_<portion>-`, the
# root `galax-<version>`, so the case glob distinguishes them.
for whl in "$WHEELS"/*.whl; do
  case "$(basename "$whl")" in
    galax-[0-9]*) continue ;;
  esac
  unzip -Z1 "$whl" | grep -E '^galax/.*\.py$' | grep -v '/_version\.py$' >/dev/null \
    || { echo "$(basename "$whl") contains no galax source (only _version.py, or nothing)"; exit 1; }
done

echo "== the root wheel ships no Python at all =="
# Spec acceptance criterion 1: after phase 2 the root is metadata only. The
# per-portion assertions below are implied by this one, and kept because each
# names the specific double-write that portion would cause.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '\.py$' >/dev/null; then
  echo "the root galax wheel still contains Python files:"
  unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '\.py$'
  exit 1
fi

echo "== the root wheel ships no galax/interop/ =="
# Every `galax>0.0.3` floor in packages/ assumes the first post-split root
# release has no interop tree. A root wheel that still shipped it would let
# `galax` and `galax.interop.*` write the same files, which is what the strict
# floor exists to prevent.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '^galax/interop/' >/dev/null; then
  echo "the root galax wheel still contains galax/interop/ files"; exit 1
fi

echo "== the root wheel ships no galax/coordinates/ =="
# `galax.coordinates` owns that leaf now. A root wheel still carrying it would
# let two distributions write the same files.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '^galax/coordinates/' >/dev/null; then
  echo "the root galax wheel still contains galax/coordinates/ files"; exit 1
fi

echo "== the root wheel ships no galax/potential/ =="
# `galax.potential` owns that leaf now. A root wheel still carrying it would
# let two distributions write the same files.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '^galax/potential/' >/dev/null; then
  echo "the root galax wheel still contains galax/potential/ files"; exit 1
fi

echo "== the root wheel ships no galax/dynamics/ =="
# `galax.dynamics` owns that leaf now. A root wheel still carrying it would
# let two distributions write the same files.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '^galax/dynamics/' >/dev/null; then
  echo "the root galax wheel still contains galax/dynamics/ files"; exit 1
fi

echo "== the root wheel ships no galax/actionangle/ =="
# `galax.actionangle` owns that leaf. A root wheel carrying it would let two
# distributions write the same files.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '^galax/actionangle/' >/dev/null; then
  echo "the root galax wheel contains galax/actionangle/ files"; exit 1
fi

echo "== the root wheel ships no galax/fields/ =="
# `galax.fields` owns that leaf. A root wheel carrying it would let two
# distributions write the same files.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '^galax/fields/' >/dev/null; then
  echo "the root galax wheel contains galax/fields/ files"; exit 1
fi

echo "== the root wheel ships no galax/orbits/ =="
# `galax.orbits` owns that leaf. A root wheel carrying it would let two
# distributions write the same files.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '^galax/orbits/' >/dev/null; then
  echo "the root galax wheel contains galax/orbits/ files"; exit 1
fi

echo "== the root wheel ships no galax/nbody/ =="
# `galax.nbody` owns that leaf. A root wheel carrying it would let two
# distributions write the same files.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '^galax/nbody/' >/dev/null; then
  echo "the root galax wheel contains galax/nbody/ files"; exit 1
fi

echo "== the root wheel ships no galax/streams/ =="
# `galax.streams` owns that leaf, like `galax.nbody` above.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '^galax/streams/' >/dev/null; then
  echo "the root galax wheel contains galax/streams/ files"; exit 1
fi

echo "== the root wheel ships no galax/df/ =="
# `galax.df` owns that leaf. A root wheel carrying it would let two
# distributions write the same files.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '^galax/df/' >/dev/null; then
  echo "the root galax wheel contains galax/df/ files"; exit 1
fi

echo "== the root wheel ships no galax/simulation/ =="
# `galax.simulation` owns that leaf, like `galax.df` above.
if unzip -Z1 "$WHEELS"/galax-[0-9]*.whl | grep -E '^galax/simulation/' >/dev/null; then
  echo "the root galax wheel contains galax/simulation/ files"; exit 1
fi

echo "== shape 1: bare \`pip install galax\` =="
# Install the freshly built root wheel *by path*, so a published PyPI version
# cannot satisfy it; --find-links resolves its inter-distribution pins from the
# same directory.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax-[0-9]*.whl)" \
  python - <<'PY'
import importlib.util
from importlib.metadata import entry_points

import astropy.units as apyu
import numpy as np

# The core portions must all import on a bare install; `galax.actionangle`,
# `galax.coordinates`, `galax.df`, `galax.dynamics`, `galax.fields`,
# `galax.nbody`, `galax.simulation`, `galax.streams` and `galax.orbits` are
# imported for that alone. `galax.df` and `galax.simulation` arrive through
# `galax.dynamics`, not as root dependencies.
import galax.actionangle
import galax.coordinates
import galax.df
import galax.dynamics
import galax.fields
import galax.nbody
import galax.orbits
import galax.potential as gp
import galax.simulation
import galax.streams

# astropy interop is a REQUIRED dependency, so it must register with no extras.
eps = {ep.name for ep in entry_points(group="galax.potential.interop")}
assert "astropy" in eps, f"astropy interop missing from a bare install: {eps}"

# Registered is not the same as working. Evaluating a potential at an astropy
# Quantity dispatches only if the plugin really loaded; without it plum raises.
pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
pot.potential(np.array([8.0, 0.0, 0.0]) * apyu.kpc, 0 * apyu.Myr)

# and the heavy ones must NOT have come along
for absent in ("gala", "galpy", "matplotlib"):
    assert absent not in eps, f"{absent} should not be installed by a bare galax"
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("bare install OK")
PY

echo "== shape 2: \`galax.interop.gala\` alone =="
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_interop_gala-*.whl)" \
  python - <<'PY'
from importlib.metadata import entry_points

import gala.potential as galap
from gala.units import galactic

import galax.interop.gala.optional_deps as od
import galax.potential as gp

eps = {ep.name for ep in entry_points(group="galax.potential.interop")}
assert "gala" in eps, f"gala interop did not register: {eps}"
assert "galpy" not in eps, "galpy must not be pulled in by the gala package"
assert isinstance(od.GSL_ENABLED, bool)

# Registered is not the same as working: do a real gala -> galax conversion.
converted = gp.io.convert_potential(
    gp.io.GalaxLibrary, galap.NFWPotential(m=1e12, r_s=20, units=galactic)
)
assert isinstance(converted, gp.NFWPotential), type(converted)
print("subset install OK")
PY

echo "== shape 3: \`galax.coordinates\` alone =="
# The leaf must install without dragging in the potential or dynamics stacks.
# Installed by path so a published version cannot satisfy it.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_coordinates-*.whl)" \
  python - <<'PY'
import importlib.util

import unxt as u

import galax.coordinates as gc

# Registered is not the same as working: build a coordinate and read it back.
w = gc.PhaseSpacePosition(q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0.0, 220, 0], "km/s"))
assert w.q.shape == (), w.q.shape

# and the heavier portions must NOT have come along
for absent in ("galax.potential", "galax.df", "galax.simulation",
               "galax.dynamics", "diffrax", "optimistix"):
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("coordinates-only install OK")
PY

echo "== shape 4: \`galax.potential\` alone =="
# The portion must install with `galax.coordinates` but without the dynamics
# stack. Installed by path so a published version cannot satisfy it.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_potential-*.whl)" \
  python - <<'PY'
import importlib.util

import unxt as u

import galax.potential as gp

# `astropy` is a required dependency, not an extra: `_src/base.py` imports `G`
# at module scope, so the import above would already have failed without it.
# Evaluate a potential to show the portion actually works.
pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
pe = pot.potential(u.Q([8.0, 0, 0], "kpc"), t=u.Q(0, "Myr"))
# Assert on the unit string, not `physical_type`: astropy reports that as
# "dose of ionizing radiation/specific energy", which is a surprising thing to
# hard-code and an easy way to write a test that never passes.
assert str(pe.unit) == "kpc2 / Myr2", pe.unit
assert float(pe.value) < 0, pe  # a Kepler well is negative outside the origin

# `galax.coordinates` came along, because this portion declares it.
import galax.coordinates  # noqa: F401

# The annotation contract from #912 names `unxts.parametric` in its error
# message, so a user following that message needs it present.
assert importlib.util.find_spec("unxts.parametric") is not None

# and none of galax.df, galax.simulation or the dynamics stack must have come
# along
for absent in ("galax.df", "galax.simulation", "galax.dynamics", "diffrax",
               "optimistix"):
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("potential-only install OK")
PY

echo "== shape 5: \`galax.dynamics\` alone =="
# This portion must install standalone, pulling eight other portions
# (coordinates, potential, df, fields, orbits, nbody, streams and simulation) and
# nothing from the interop layer. This shape (with shapes 8 and 9) exercises the solver
# stack, so a missing `diffrax`/`diffraxtra`/`optimistix` pin in this portion's
# metadata fails here rather than at a user's.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_dynamics-*.whl)" \
  python - <<'PY'
import importlib.util

import unxt as u

# The portions below came along, because this portion declares them.
import galax.coordinates as gc
import galax.df  # installed by the umbrella, not imported by it
import galax.dynamics as gd
import galax.potential as gp
import galax.simulation  # installed by the umbrella, not imported by it

# Integrate a real orbit: importing proves nothing, and this shape (with shape 8)
# touches the solver stack.
pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
w0 = gc.PhaseSpaceCoordinate(
    q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0.0, 220, 0], "km/s"), t=u.Q(0.0, "Myr")
)
orbit = gd.compute_orbit(pot, w0, u.Q([0.0, 100.0], "Myr"))
assert orbit.q.shape == (2,), orbit.q.shape

# and the interop layer must NOT have. `galax.interop`, not a leaf below it:
# `find_spec` imports the parent package, so a dotted name whose intermediate
# parent is absent raises ModuleNotFoundError instead of returning None.
for absent in ("galax.actionangle", "galax.interop", "gala", "galpy", "matplotlib"):
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("dynamics-only install OK")
PY

echo "== shape 6: \`galax.actionangle\` alone =="
# Pulls coordinates and potential, which it declares, and neither
# `galax.dynamics` (test-only) nor anything from the interop layer.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_actionangle-*.whl)" \
  python - <<'PY'
import importlib.util

import unxt as u

import galax.actionangle as gaa
import galax.potential as gp

pot = gp.IsochronePotential(m_tot=u.Q(1e11, "Msun"), r_s=u.Q(2.0, "kpc"),
                            units="galactic")
res = gaa.isochrone_actions_angles_freqs(
    pot, u.Q([8.0, 0, 1], "kpc"), u.Q([0.0, 0.15, 0.01], "kpc/Myr"), u.Q(0.0, "Myr")
)
assert res.actions.shape == (3,), res.actions.shape

for absent in ("galax.df", "galax.simulation", "galax.dynamics",
               "galax.interop", "gala", "galpy", "matplotlib"):
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("actionangle-only install OK")
PY

echo "== shape 7: \`galax.fields\` alone =="
# Declares no galax dependency, so neither another portion nor anything from
# the interop layer comes with it.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_fields-*.whl)" \
  python - <<'PY'
import importlib.util

import quaxed.numpy as jnp

import galax.fields as gf

field = gf.CustomField(lambda t, y, args: -y)
out = field(0.0, jnp.array([1.0, 2.0]))
assert jnp.allclose(out, jnp.array([-1.0, -2.0])), out

for absent in (
    "galax.coordinates", "galax.potential", "galax.df", "galax.simulation",
    "galax.dynamics",
    "galax.actionangle", "galax.interop", "gala", "galpy", "matplotlib",
):
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("fields-only install OK")
PY

echo "== shape 8: \`galax.orbits\` alone =="
# Pulls fields, coordinates and potential, which it declares, and neither
# `galax.dynamics` nor `galax.actionangle`. Importing `galax.orbits` registers the
# `HamiltonianField.terms` dispatch for `galax.fields.Leapfrog`, so integrating
# with it checks that too.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_orbits-*.whl)" \
  python - <<'PY'
import importlib.util

import diffrax as dfx
import jax.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.fields as gf
import galax.orbits as go
import galax.potential as gp

pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
w0 = gc.PhaseSpaceCoordinate(
    q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0.0, 220, 0], "km/s"), t=u.Q(0.0, "Myr")
)
ts = u.Q([0.0, 100.0], "Myr")
orbit = go.compute_orbit(pot, w0, ts)
assert orbit.q.shape == (2,), orbit.q.shape

solver = go.OrbitSolver(gf.Leapfrog(), stepsize_controller=dfx.ConstantStepSize())
orbit = go.compute_orbit(pot, w0, ts, solver=solver, dt0=u.Q(1, "Myr"))
assert orbit.q.shape == (2,), orbit.q.shape

# The legacy integrator and `angular_speed` live in `galax.orbits` too.
orbit = go.integrate.evaluate_orbit(pot, w0, ts)
assert orbit.q.shape == (2,), orbit.q.shape
assert float(go.angular_speed(jnp.array([8.0, 0, 0]), jnp.array([0.0, 8, 0]))) == 1.0

for absent in ("galax.df", "galax.simulation", "galax.dynamics", "galax.actionangle",
               "galax.interop", "gala", "galpy", "matplotlib"):
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("orbits-only install OK")
PY

echo "== shape 9: \`galax.nbody\` alone =="
# Pulls orbits and the portions below it, which it declares, and neither
# `galax.dynamics` nor `galax.actionangle`. Solving a two-body problem checks
# that the field works with the solver it gets from `galax.orbits`.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_nbody-*.whl)" \
  python - <<'PY'
import importlib.util

import unxt as u

import galax.nbody as gn
import galax.orbits as go
import galax.potential as gp

field = gn.NBodyField(
    masses=u.Q([1, 1], "Msun"),
    eps=u.Q(1e-4, "AU"),
    external_potential=gp.NullPotential(units="solarsystem"),
)
q = u.Q([[-0.5, 0, 0], [0.5, 0, 0]], "AU")
p = u.Q([[0, -25, 0], [0, 25, 0]], "km/s")
soln = go.OrbitSolver().solve(field, (q, p), u.Q(0, "yr"), u.Q(1, "yr"))
assert soln.ys[0].shape == (2, 1, 3), soln.ys[0].shape  # (particle, time, 3)

for absent in ("galax.df", "galax.simulation", "galax.dynamics", "galax.actionangle",
               "galax.interop", "gala", "galpy", "matplotlib"):
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("nbody-only install OK")
PY

echo "== shape 10: \`galax.streams\` alone =="
# Pulls orbits and the portions below it, which it declares, and neither
# `galax.dynamics` nor `galax.actionangle`. Streams are made with the spray
# simulator, once with each release model, and with the legacy generator.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_streams-*.whl)" \
  python - <<'PY'
import importlib.util

import jax.numpy as jnp
import jax.random as jr

import unxt as u

import galax.coordinates as gc
import galax.potential as gp
import galax.streams as gs

pot = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
w_today = jnp.array([30.0, 10.0, 20.0, 0.01, -0.15, -0.02])
schedule = gs.spray.Uniform(jnp.asarray(300.0), 4, 5)
for df in (gs.spray.Fardal2015DF(), gs.spray.Chen2024DF()):
    sim = gs.spray.SpraySimulator(df, gs.spray.WholeStream())
    res = sim(jr.key(0), pot, w_today, jnp.asarray(1e5), schedule)
    assert res.lead.shape == (4, 6), res.lead.shape
    assert bool(jnp.all(jnp.isfinite(res.lead)))

# The legacy generator, with two particles.
w0 = gc.PhaseSpaceCoordinate(
    q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0.0, 220, 0], "km/s"), t=u.Q(0.0, "Myr")
)
gen = gs.legacy.MockStreamGenerator(gs.legacy.FardalStreamDF(), pot)
stream, _ = gen.run(
    jr.key(0), u.Q(jnp.linspace(-100.0, 0.0, 2), "Myr"), w0, u.Q(1e4, "Msun")
)
assert stream["lead"].q.shape == (2,), stream["lead"].q.shape

for absent in ("galax.df", "galax.simulation", "galax.dynamics", "galax.actionangle",
               "galax.interop", "gala", "galpy", "matplotlib"):
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("streams-only install OK")
PY

echo "== shape 11: \`galax.df\` alone =="
# Pulls coordinates and potential, which it declares, and nothing above them.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_df-*.whl)" \
  python - <<'PY'
import importlib.util

import unxt as u

import galax.df as gdf
import galax.potential as gp

pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
                            units="galactic")
sigma = gdf.radial_velocity_dispersion(pot, gdf.SphericalTracer(), u.Q(10, "kpc"),
                                       u.Q(0, "Gyr"))
assert sigma.shape == (), sigma.shape

for absent in ("galax.fields", "galax.orbits", "galax.nbody", "galax.streams",
               "galax.simulation", "galax.dynamics", "galax.actionangle", "galax.interop", "gala",
               "galpy", "matplotlib"):
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("df-only install OK")
PY

echo "== shape 12: \`galax.interop.expcode\` alone =="
# Pulls potential and h5py, which it declares, and neither the dynamics stack
# nor another interop library. Reading a coefficient file's `Units` table
# checks that h5py and the unit handling work.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_interop_expcode-*.whl)" \
  python - <<'PY'
import importlib.util
import pathlib
import tempfile

import h5py
import numpy as np

import galax.interop.expcode as gxe

path = pathlib.Path(tempfile.mkdtemp()) / "coefs.h5"
with h5py.File(path, "w") as f:
    f["Units"] = np.array(
        [("length", "kpc", 1), ("mass", "Msun", 1e10)],
        dtype=[("name", "S16"), ("unit", "S16"), ("value", "<f4")],
    )
usys = gxe.exp_units(path)
assert abs(usys["time"].to("Myr") - 4.71483) < 1e-4, usys["time"]

for absent in ("galax.fields", "galax.orbits", "galax.nbody", "galax.streams",
               "galax.df", "galax.simulation", "galax.actionangle", "galax.dynamics",
               "galax.interop.astropy", "galax.interop.gala",
               "galax.interop.galpy", "galax.interop.matplotlib", "gala",
               "galpy", "matplotlib", "pyEXP"):
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("expcode-only install OK")
PY

echo "== shape 13: \`galax.simulation\` alone =="
# Declares no galax dependency yet, so no other portion comes with it.
uv run --isolated --no-project \
  --find-links "$WHEELS" \
  --with "$(echo "$WHEELS"/galax_simulation-*.whl)" \
  python - <<'PY'
import importlib.util

import galax.simulation as gsim

for name in gsim.__all__:
    assert hasattr(gsim, name), name

for absent in ("galax.coordinates", "galax.potential", "galax.df", "galax.fields",
               "galax.orbits", "galax.nbody", "galax.streams", "galax.dynamics",
               "galax.actionangle", "galax.interop", "gala", "galpy", "matplotlib"):
    assert importlib.util.find_spec(absent) is None, f"{absent} is importable"

print("simulation-only install OK")
PY

echo "all install shapes OK"
