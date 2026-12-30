"""Testing :mod:`galax.streams` module."""

import ast
import re
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest

import unxt as u
from unxt.quantity import AllowValue

import galax.potential as gp
import galax.streams as gs
from galax.streams._src.legacy.mockstream import df, mockstream_generator
from galax.streams._src.mockstream import arm, core

ROOT = Path(__file__).parents[2]


def test_all() -> None:
    """Test the `galax.streams` API."""
    assert set(gs.__all__) == {
        "MockStream",
        "MockStreamArm",
        "cluster",
        "spray",
        "legacy",
    }
    for name in gs.__all__:
        assert hasattr(gs, name)


def test_cluster_surface() -> None:
    """`gs.cluster` exports the cluster modules, solver, fields and functions."""
    assert set(gs.cluster.__all__) == {
        "radius",
        "relax_time",
        "default_solver",
        "MassSolver",
        "MassVectorField",
        "AbstractMassRateField",
        "CustomMassRateField",
        "ZeroMassRate",
        "ConstantMassRate",
        "Baumgardt1998MassLossRate",
        "TidalPowerLawMassRate",
        "MassBelowThreshold",
        "ReleaseTimeSampler",
        "lagrange_points",
        "tidal_radius",
        "tidal_strength",
        "relaxation_time",
    }
    for name in gs.cluster.__all__:
        assert hasattr(gs.cluster, name)


def test_cluster_functions_resolve() -> None:
    """The cluster functions work with only `galax.streams` imported.

    The values are the ones the same calls gave before the cluster code moved
    here out of the dynamics portion.
    """
    pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    x = u.Q([8.0, 0, 0], "kpc")
    v = u.Q([0.0, 220, 0], "km/s")
    kw = {"mass": u.Q(1e4, "Msun"), "t": u.Q(0, "Myr")}

    king = gs.cluster.tidal_radius(pot, x, v, **kw)
    assert float(u.ustrip(AllowValue, "kpc", king)) == pytest.approx(
        0.0134805, rel=1e-5
    )

    hoerner = gs.cluster.tidal_radius(gs.cluster.radius.Hoerner1957, pot, x, **kw)
    assert float(u.ustrip(AllowValue, "kpc", hoerner)) == pytest.approx(
        0.01367981, rel=1e-6
    )

    l1, l2 = gs.cluster.lagrange_points(pot, x, v, **kw)
    assert float(u.ustrip(AllowValue, "kpc", l1[0])) == pytest.approx(
        7.9865193, rel=1e-6
    )
    assert float(u.ustrip(AllowValue, "kpc", l2[0])) == pytest.approx(8.01348, rel=1e-6)

    trh = gs.cluster.relaxation_time(
        u.Q(1e5, "Msun"),
        u.Q(5, "pc"),
        u.Q(0.5, "Msun"),
        G=u.Q(0.00449, "pc3/(Msun Myr2)"),
    )
    assert float(u.ustrip(AllowValue, "Myr", trh)) == pytest.approx(1289.898, rel=1e-6)


def test_spray_surface() -> None:
    """`gs.spray` exports the simulator, modes, schedules and release models."""
    assert set(gs.spray.__all__) == {
        "SpraySimulator",
        "SprayResult",
        "WholeStream",
        "PerParticle",
        "Copies",
        "SharedTrack",
        "Uniform",
        "Times",
        "to_mockstream",
        "AbstractKinematicDF",
        "Fardal2015DF",
        "Chen2024DF",
        "sample_releases",
    }
    for name in gs.spray.__all__:
        assert hasattr(gs.spray, name)


def test_spray_builds_the_package_mockstream() -> None:
    """The spray simulator's `MockStream` is `gs.MockStream`."""
    from galax.streams._src.spray import simulator

    assert simulator.MockStream is gs.MockStream
    assert simulator.MockStreamArm is gs.MockStreamArm


def test_spray_does_not_import_legacy() -> None:
    """Nothing in `gs.spray` imports `gs.legacy`, so removing `legacy` is a delete."""
    paths = [*(ROOT / "src/galax/streams/_src/spray").rglob("*.py")]
    paths.append(ROOT / "src/galax/streams/spray.py")
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                mod = ("." * node.level) + (node.module or "")
            elif isinstance(node, ast.Import):
                mod = " ".join(a.name for a in node.names)
            else:
                continue
            assert "legacy" not in mod, (path, mod)


def test_legacy_surface() -> None:
    """`gs.legacy` exports the old stream simulators."""
    assert set(gs.legacy.__all__) == {
        "MockStreamGenerator",
        "AbstractStreamDF",
        "FardalStreamDF",
        "ChenStreamDF",
        "ProgenitorMassCallable",
        "ConstantMassProtenitor",
        "StreamSimulator",
    }
    for name in gs.legacy.__all__:
        assert hasattr(gs.legacy, name)
    assert set(df.__all__) | set(mockstream_generator.__all__) <= set(gs.legacy.__all__)
    assert set(arm.__all__) | set(core.__all__) <= set(gs.__all__)


def test_import_alone_registers_dispatches_without_dynamics() -> None:
    """`import galax.streams` alone is enough to use the cluster functions.

    A fresh interpreter, so nothing else has registered the `plum` dispatches
    and `galax.dynamics` is not in `sys.modules`.
    """
    code = textwrap.dedent(
        """
        import sys
        import unxt as u
        from unxt.quantity import AllowValue
        import galax.potential as gp
        import galax.streams as gs

        pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
        x, v = u.Q([8.0, 0, 0], "kpc"), u.Q([0.0, 220, 0], "km/s")
        kw = {"mass": u.Q(1e4, "Msun"), "t": u.Q(0, "Myr")}
        r = gs.cluster.tidal_radius(pot, x, v, **kw)
        assert float(u.ustrip(AllowValue, r.unit, r)) > 0
        l1, l2 = gs.cluster.lagrange_points(pot, x, v, **kw)
        assert "galax.dynamics" not in sys.modules
        assert "galax.nbody" not in sys.modules
        """
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_imports_are_declared_dependencies() -> None:
    """Every package the source imports is in ``[project].dependencies``."""
    with (ROOT / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)
    declared = {
        re.match(r"[A-Za-z0-9._-]+", d)[0] for d in project["project"]["dependencies"]
    }
    # `ast` finds imports anywhere, including indented ones in functions and
    # `with` blocks. Relative imports (level > 0) stay inside the package.
    mods = []
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                mods.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mods.append(node.module)
    imported = set()
    for mod in mods:
        parts = mod.split(".")
        name = ".".join(parts[:2]) if parts[0] == "galax" else parts[0]
        if name not in sys.stdlib_module_names and name not in {
            "galax.streams",
            "__future__",
        }:
            imported.add(name)
    assert imported - declared == set()
    sources = project["tool"]["uv"]["sources"]
    assert {d for d in declared if d.startswith("galax.")} <= set(sources)
