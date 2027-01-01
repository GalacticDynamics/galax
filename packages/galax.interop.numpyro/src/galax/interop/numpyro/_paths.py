"""Dot paths into galax trees.

A path such as `"halo.m"` names one leaf. Each segment is a key of a mapping, or
an attribute, or a key of a composite potential. A path is written to the
user-facing parameter (`"halo.m"`), but may go on into one of its parts
(`"halo.m.slope"` of a `Linear` parameter). It never goes past a quantity.
"""

__all__: tuple[str, ...] = ()

import dataclasses
import sys

from collections.abc import Iterable, Mapping
from typing import Any

import equinox as eqx

import unxt as u


def _is_parameter(obj: object) -> bool:
    # A parameter can only exist once galax.potential is imported, so this
    # needs no galax dependency.
    gp = sys.modules.get("galax.potential")
    return gp is not None and isinstance(obj, gp.params.AbstractParameter)


def _is_leaf(obj: object) -> bool:
    return (
        _is_parameter(obj)
        or isinstance(obj, u.AbstractQuantity)
        or (eqx.is_array_like(obj) and not isinstance(obj, bool))
    )


def _fields(obj: Any) -> list[str]:
    """Return the public, non-static fields of a dataclass.

    These are the only attributes a path takes. Properties are left out: they
    can return another object's parts, which `eqx.tree_at` would not write back.
    """
    return [
        f.name
        for f in dataclasses.fields(obj)
        if not f.name.startswith("_") and not f.metadata.get("static", False)
    ]


def _is_composite(obj: Any) -> bool:
    """Whether `obj` has components by key and fields, like a composite potential.

    A plain dict has no fields.
    """
    return hasattr(obj, "keys") and dataclasses.is_dataclass(obj)


def _step(obj: Any, segment: str) -> Any:
    """Take one segment: a mapping key, else a field, else a composite's key."""
    if isinstance(obj, Mapping) and (segment in obj or not _is_composite(obj)):
        return obj[segment]
    if dataclasses.is_dataclass(obj) and segment in _fields(obj):
        return getattr(obj, segment)
    if _is_composite(obj) and segment in obj:
        return obj[segment]
    raise AttributeError(segment)


def _children(obj: Any) -> list[tuple[str, Any]]:
    items = []
    if hasattr(obj, "keys") and hasattr(obj, "__getitem__"):  # a mapping or composite
        items = [(k, obj[k]) for k in obj.keys()]  # noqa: SIM118
    if dataclasses.is_dataclass(obj):
        seen = {k for k, _ in items}
        items += [(k, getattr(obj, k)) for k in _fields(obj) if k not in seen]
    # A key with a dot cannot be written in a path.
    return [(k, v) for k, v in items if isinstance(k, str) and "." not in k]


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


def _walk(tree: Any, path: str) -> list[Any] | None:
    """Return the objects from the root to the leaf of `path`, else `None`."""
    objs = [tree]
    try:
        for segment in path.split("."):
            if isinstance(objs[-1], u.AbstractQuantity):
                return None  # a path stops at a quantity, never at its stored value
            objs.append(_step(objs[-1], segment))
    except (AttributeError, KeyError, TypeError):
        return None
    return objs if _is_leaf(objs[-1]) else None


def resolves(tree: Any, path: str) -> bool:
    """Whether `path` names a leaf of `tree`."""
    return _walk(tree, path) is not None


def chain(tree: Any, path: str) -> list[Any]:
    """Return the objects from the root to the leaf of `path`, root first."""
    objs = _walk(tree, path)
    if objs is None:
        msg = f"no path {path!r}; valid paths are {valid_paths(tree)}"
        raise KeyError(msg)
    return objs


def get_leaf(tree: Any, path: str) -> Any:
    """Return the leaf at `path`."""
    return chain(tree, path)[-1]


def _at(segments: list[str]) -> Any:
    """Return the `where` function `eqx.tree_at` needs for a path."""

    def where(t: Any) -> Any:
        for segment in segments:
            t = _step(t, segment)
        return t

    return where


def set_leaf(tree: Any, path: str, new: Any) -> Any:
    """Return `tree` with the leaf at `path` replaced by `new`.

    A path to a `constants` entry of a composite also writes `new` into that
    entry of every object under it, however deep, so the composite and its
    parts agree.
    """
    objs = chain(tree, path)
    segments = path.split(".")
    tree = eqx.tree_at(_at(segments), tree, new)
    if len(segments) >= 2 and segments[-2] == "constants":
        owner, head = objs[-3], segments[:-2]
        if _is_composite(owner):
            for sub in valid_paths(owner):
                parts = sub.split(".")
                if len(parts) > 2 and parts[-2:] == segments[-2:]:
                    tree = eqx.tree_at(_at([*head, *parts]), tree, new)
    return tree


def _inside(p: str, q: str) -> bool:
    """Whether path `p` lies inside path `q`, or is `q` (`""` is the root)."""
    return q in ("", p) or p.startswith(f"{q}.")


def _spreads(tree: Any, owner: str) -> bool:
    """Whether the object at `owner` is a composite, which spreads its constants."""
    obj = tree
    try:
        for segment in owner.split(".") if owner else []:
            obj = _step(obj, segment)
    except (AttributeError, KeyError, TypeError):
        return False
    return _is_composite(obj)


def _constants_overlap(tree: Any, p: str, q: str) -> bool:
    """Whether `X.constants.k` and `X.<...>.constants.k` both appear.

    `set_leaf` writes the first into every component under `X`, when `X` is a
    composite.
    """
    sp, sq = p.split("."), q.split(".")
    if len(sp) < 2 or len(sq) < 2 or sp[-2] != "constants" or sq[-2] != "constants":
        return False
    op, oq = ".".join(sp[:-2]), ".".join(sq[:-2])
    if sp[-1] != sq[-1]:
        return False
    if _inside(oq, op):
        return _spreads(tree, op)
    return _inside(op, oq) and _spreads(tree, oq)


def check_paths(tree: Any, paths: Iterable[str]) -> None:
    """Raise `ValueError` if two paths are equal or one lies inside another."""
    seen: list[str] = []
    for p in paths:
        for q in seen:
            if _inside(p, q) or _inside(q, p) or _constants_overlap(tree, p, q):
                msg = f"paths {q!r} and {p!r} overlap"
                raise ValueError(msg)
        seen.append(p)
