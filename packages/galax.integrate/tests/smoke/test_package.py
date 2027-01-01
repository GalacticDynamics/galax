"""Testing :mod:`galax.integrate` module."""

import ast
import re
import sys
import tomllib
from pathlib import Path

import galax.integrate as gi
import galax.integrate.utils as giu


def test_all() -> None:
    """Test the `galax.integrate` API."""
    assert set(gi.__all__) == {
        "AbstractField",
        "AbstractSolver",
        "CustomField",
        "IVP",
        "Leapfrog",
        "Plan",
        "Result",
        "SolveState",
        "default_solver",
        "integrate_field",
        "parse_time_specification",
        "solve",
    }
    for name in gi.__all__:
        assert hasattr(gi, name)


def test_utils_all() -> None:
    """Test the `galax.integrate.utils` API."""
    assert set(giu.__all__) == {
        "nan_where_failed",
        "numbers_to_arrays",
        "parse_saveat",
        "resolve_solver",
        "solve_field",
    }
    for name in giu.__all__:
        assert hasattr(giu, name)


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
        if name not in sys.stdlib_module_names and name != "galax.integrate":
            imported.add(name)
    assert imported - declared == set()
    sources = project["tool"].get("uv", {}).get("sources", {})
    assert {d for d in declared if d.startswith("galax.")} <= set(sources)
