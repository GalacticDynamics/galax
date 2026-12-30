"""Dot paths into galax trees.

A path such as `"halo.m"` names one leaf. Each segment is a key of a mapping or
a composite potential, or else an attribute. A path stops at the user-facing
parameter (`"halo.m"`, not `"halo.m.value"`), but may go on into one of its
parts (`"halo.m.slope"` of a `Linear` parameter).
"""

__all__: tuple[str, ...] = ()

import dataclasses
import sys

from collections.abc import Iterable, Mapping
from typing import Any

import equinox as eqx
import jax

import unxt as u


def _is_parameter(obj: object) -> bool:
    # A parameter can only exist once galax.potential is imported, so this
    # needs no galax dependency.
    gp = sys.modules.get("galax.potential")
    return gp is not None and isinstance(obj, gp.params.AbstractParameter)


def _is_leaf(obj: object) -> bool:
    return _is_parameter(obj) or (
        isinstance(obj, u.AbstractQuantity | jax.Array | float | int)
        and not isinstance(obj, bool)
    )


def _step(obj: Any, segment: str) -> Any:
    """Take one segment: a mapping key, else an attribute, else a key."""
    if isinstance(obj, Mapping):
        return obj[segment]
    try:
        return getattr(obj, segment)
    except AttributeError:
        if hasattr(obj, "__getitem__"):
            return obj[segment]
        raise


def _children(obj: Any) -> list[tuple[str, Any]]:
    if isinstance(obj, Mapping):
        items = list(obj.items())
    else:
        items = []
        if hasattr(obj, "keys") and hasattr(obj, "__getitem__"):  # a composite
            items = [(k, obj[k]) for k in obj.keys()]  # noqa: SIM118
        if dataclasses.is_dataclass(obj):
            seen = {k for k, _ in items}
            items += [
                (f.name, getattr(obj, f.name))
                for f in dataclasses.fields(obj)
                if not f.name.startswith("_") and f.name not in seen
            ]
    for key, _ in items:
        if isinstance(key, str) and "." in key:
            msg = f"a key in a path cannot contain a dot: {key!r}"
            raise ValueError(msg)
    return [(k, v) for k, v in items if isinstance(k, str)]


def valid_paths(tree: Any) -> list[str]:
    """Return the path of every leaf in `tree`."""
    out: list[str] = []

    def walk(obj: Any, prefix: str) -> None:
        for key, child in _children(obj):
            path = f"{prefix}{key}"
            if _is_leaf(child):
                out.append(path)
            else:
                walk(child, f"{path}.")

    walk(tree, "")
    return out


def chain(tree: Any, path: str) -> list[Any]:
    """Return the objects from the root to the leaf of `path`, root first."""
    objs = [tree]
    try:
        for segment in path.split("."):
            objs.append(_step(objs[-1], segment))
    except (AttributeError, KeyError, TypeError):
        msg = f"no path {path!r}; valid paths are {valid_paths(tree)}"
        raise KeyError(msg) from None
    return objs


def get_leaf(tree: Any, path: str) -> Any:
    """Return the leaf at `path`."""
    return chain(tree, path)[-1]


def set_leaf(tree: Any, path: str, new: Any) -> Any:
    """Return `tree` with the leaf at `path` replaced by `new`.

    A path to a `constants` entry also writes `new` into that entry of every
    component under the object, so a composite and its parts agree.
    """
    objs = chain(tree, path)
    segments = path.split(".")

    def where(t: Any) -> Any:
        for segment in segments:
            t = _step(t, segment)
        return t

    tree = eqx.tree_at(where, tree, new)
    if len(segments) >= 2 and segments[-2] == "constants":
        owner, head = objs[-3], segments[:-2]
        if hasattr(owner, "keys") and not isinstance(owner, Mapping):
            for key in owner.keys():  # noqa: SIM118
                if segments[-1] in getattr(owner[key], "constants", {}):
                    sub = ".".join([*head, key, *segments[-2:]])
                    tree = set_leaf(tree, sub, new)
    return tree


def check_paths(paths: Iterable[str]) -> None:
    """Raise `ValueError` if two paths are equal or one lies inside another."""
    seen: list[str] = []
    for p in paths:
        for q in seen:
            if p == q or p.startswith(f"{q}.") or q.startswith(f"{p}."):
                msg = f"paths {q!r} and {p!r} overlap"
                raise ValueError(msg)
        seen.append(p)
