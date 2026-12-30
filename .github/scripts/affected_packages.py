"""Print the packages whose tests a change needs, as a JSON array for `ci.yml`.

    python .github/scripts/affected_packages.py         # every package
    python .github/scripts/affected_packages.py HEAD^1  # what the diff needs

The hierarchy is read from each `packages/*/pyproject.toml`, so a new package is
picked up without an edit here. A package is selected when the change is in

- the package itself, or one it depends on, directly or through others;
- a package its dependency groups ask for, for its tests, or one below that.
  When the package asked for is itself built on this one, as
  `galax.interop.astropy` is on `galax.potential`, only a change in the package
  asked for counts. Otherwise everything between the two would select this one;
- a package that plugs into it through an entry point, such as a
  `galax.potential.interop` one, since it loads whenever this one is imported.

A path outside `packages/` selects every package, unless it is in
`NO_PACKAGE` or is a `.md` file.
"""

import json
import re
import subprocess
import sys
import tomllib
from itertools import chain
from pathlib import Path

from collections.abc import Iterable

ROOT = Path(__file__).parents[2]

# No package's tests read these, and what does check them runs on every
# non-draft PR: the `docs` and `install-shapes` jobs, and `docs` and `tests` in
# the whole-suite jobs.
NO_PACKAGE = (
    "docs/",
    "graphify-out/",
    "overrides/",
    "scripts/api_pages.toml",
    "scripts/check_install_shapes.sh",
    "tests/",
    "zensical.toml",
)


def needs(root: Path = ROOT) -> dict[str, set[str]]:
    """Map each package to the packages whose changes its tests have to see."""
    projects = {
        f.parent.name: tomllib.loads(f.read_text(encoding="utf-8"))
        for f in sorted(root.glob("packages/*/pyproject.toml"))
    }

    def named(requirements: Iterable[object]) -> set[str]:
        # A group can also hold an `{include-group = ...}` table: skip it, since
        # every group is read anyway.
        names = {
            re.split(r"[^\w.-]", r.strip(), maxsplit=1)[0]
            for r in requirements
            if isinstance(r, str)
        }
        return names & projects.keys()

    def below(package: str) -> set[str]:
        """`package` and everything it depends on."""
        seen: set[str] = set()
        todo = [package]
        while todo:
            if (name := todo.pop()) not in seen:
                seen.add(name)
                todo += named(projects[name]["project"].get("dependencies", ()))
        return seen

    out = {name: below(name) for name in projects}
    for name, config in projects.items():
        for other in named(chain(*config.get("dependency-groups", {}).values())):
            lower = below(other)
            out[name] |= {other} if name in lower else lower
        hooks = config["project"].get("entry-points", {})
        for host in projects:
            if any(hook.startswith(f"{host}.") for hook in hooks):
                out[host].add(name)
    return out


def select(paths: Iterable[str], needed: dict[str, set[str]]) -> list[str]:
    """Return the packages that a change to `paths` has to test."""
    changed = set()
    for path in paths:
        if path.startswith("packages/"):
            package = path.split("/")[1]
            if package not in needed:
                return list(needed)
            changed.add(package)
        elif not (path.startswith(NO_PACKAGE) or path.endswith(".md")):
            return list(needed)
    return [name for name, lower in needed.items() if lower & changed]


def changed_paths(base: str, root: Path = ROOT) -> list[str]:
    """Return the paths that differ between `base` and `HEAD`.

    `--no-renames` lists a moved file under its old path as well as its new one.
    """
    cmd = ["git", "diff", "--name-only", "--no-renames", "-z", base, "HEAD"]
    diff = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True)  # noqa: S603
    return diff.stdout.split("\0")[:-1]


if __name__ == "__main__":
    needed = needs()
    packages = select(changed_paths(sys.argv[1]), needed) if sys.argv[1:] else [*needed]
    print(json.dumps(packages))
