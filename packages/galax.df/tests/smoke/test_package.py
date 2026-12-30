"""Testing :mod:`galax.df` module."""

import ast
import re
import sys
import tomllib
from pathlib import Path

import galax.df as gdf


def test_all() -> None:
    """Test the `galax.df` API."""
    assert gdf.__all__ == [
        "AbstractDF",
        "AbstractSphericalDF",
        "AxisymmetricTracer",
        "CuddefordProblem",
        "Eddington",
        "SphericalDF",
        "SphericalTracer",
        "aperture_velocity_dispersion",
        "check_potential",
        "density",
        "distribution_function",
        "mean_velocity",
        "projected_mean_velocity",
        "projected_velocity_dispersion",
        "radial_velocity_dispersion",
        "solve",
        "tangential_velocity_dispersion",
        "velocity_dispersion_tensor",
    ]
    assert gdf.anisotropy.__all__ == [
        "AbstractAnisotropy",
        "BaesVanHese",
        "Constant",
        "Cuddeford",
        "OsipkovMerritt",
        "beta",
        "log_jeans_factor",
    ]
    for mod in (gdf, gdf.anisotropy):
        for name in mod.__all__:
            assert hasattr(mod, name)


def test_imports_are_declared_dependencies() -> None:
    """Every package the source imports is in ``[project].dependencies``."""
    root = Path(__file__).parents[2]
    with (root / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)
    declared = {
        re.match(r"[A-Za-z0-9._-]+", d)[0] for d in project["project"]["dependencies"]
    }
    # `ast` finds imports anywhere, including indented ones in functions and
    # `with` blocks. Relative imports (level > 0) stay inside the package.
    mods = []
    for path in (root / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                mods.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mods.append(node.module)
    imported = set()
    for mod in mods:
        parts = mod.split(".")
        name = ".".join(parts[:2]) if parts[0] == "galax" else parts[0]
        if name not in sys.stdlib_module_names and name != "galax.df":
            imported.add(name)
    assert imported - declared == set()
    sources = project["tool"]["uv"]["sources"]
    assert {d for d in declared if d.startswith("galax.")} <= set(sources)
