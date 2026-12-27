"""The order in which a simulation runs its groups."""

__all__ = ["Plan"]

import json
import operator
import pathlib
from dataclasses import asdict, dataclass

from collections.abc import Iterable, Mapping
from types import NoneType
from typing import Any, SupportsIndex

Names = tuple[str, ...]
Pair = tuple[str, str]
Feels = tuple[tuple[str, Names], ...]
Forces = tuple[tuple[str, Pair], ...]
#: Names by name, as a mapping or as pairs.
Graph = Mapping[str, Iterable[str]] | Iterable[tuple[str, Iterable[str]]]

_VERSION = 1
#: The types that `json` gives the fields. It gives `True` for `true`, so compare
#: with `type`, not `isinstance`.
_IN_JSON: dict[str, tuple[type, ...]] = {
    "stages": (list,),
    "lag": (list,),
    "segments": (int, NoneType),
    "feels": (dict, NoneType),
    "forces": (dict, NoneType),
}


def _dict(items: Mapping[str, Any] | Iterable[tuple[str, Any]], /) -> dict[str, Any]:
    """Return `dict(items)`, but refuse a name that is given twice."""
    if isinstance(items, Mapping):
        return dict(items)
    pairs = list(items)
    out = dict(pairs)
    if len(out) < len(pairs):
        names = [name for name, _ in pairs]
        msg = f"{next(n for n in names if names.count(n) > 1)!r} is given twice"
        raise ValueError(msg)
    return out


def _names(names: object, /, *, ordered: bool = True) -> Names:
    """Return the names, sorted and without repeats if their order has no meaning."""
    # A string would be read as one name per letter, and a mapping would lose its
    # values. The order of a set changes from one process to the next.
    refused = str | Mapping | set | frozenset if ordered else str | Mapping
    if isinstance(names, Iterable) and not isinstance(names, refused):
        names = tuple(names)
        if all(isinstance(name, str) for name in names):
            return names if ordered else tuple(sorted(set(names)))
    order = " in order" if ordered else ""
    msg = f"expected names{order}, such as a tuple, got {names!r}"
    raise ValueError(msg)


def _pair(pair: Iterable[str], /) -> Pair:
    names = _names(pair)
    if len(names) != 2:
        msg = f"expected a pair (target, source), got {names}"
        raise ValueError(msg)
    return names


def _feels(feels: Graph, /) -> Feels:
    return tuple((k, _names(v, ordered=False)) for k, v in _dict(feels).items())


def _forces(forces: Graph | None, /) -> Forces:
    return tuple((k, _pair(v)) for k, v in _dict(forces or {}).items())


def _needs(feels: Feels, forces: Forces, /) -> dict[str, set[str]]:
    """Return the names each group needs: those it feels and its forces' sources."""
    needs = {name: set(sources) for name, sources in feels}
    for force, (target, source) in forces:
        if target not in needs:
            msg = f"force {force!r} acts on {target!r}, which is not a group"
            raise ValueError(msg)
        needs[target].add(source)
    return needs


def _loops(needs: Mapping[str, set[str]], /) -> list[Names]:
    """Return the groups that need each other, each loop after the ones it needs."""
    # Everything each name needs, directly or through others (Warshall's algorithm).
    reach = {v: {v} | needs[v] for v in needs}
    for k in needs:
        for v in needs:
            if k in reach[v]:
                reach[v] |= reach[k]

    loops = {v: tuple(w for w in needs if reach[w] == reach[v]) for v in needs}
    # A group needs all that the groups it needs do, so sorting by how many puts
    # each loop after the ones it needs.
    order = sorted(needs, key=lambda v: len(reach[v]))
    return list(dict.fromkeys(loops[w] for v in needs for w in order if w in reach[v]))


@dataclass(frozen=True, init=False)
class Plan:
    """The stages of a simulation, in the order they run.

    Each stage is solved on its own, and reads the paths of the massive groups
    of earlier stages. Groups that feel each other belong in one stage.
    [`from_graph`][galax.simulation.Plan.from_graph] works the stages out. Write
    a plan by hand to run the groups in another order.

    Parameters
    ----------
    stages
        The names of the groups in each stage.
    lag
        Pairs `(target, source)` in which the target feels the source's
        potential as it was at the start of the current segment, moved along at
        the velocity the source had then. The source may then be in a later
        stage. No simulation runs such a plan yet.
    segments
        The number of segments the span is cut into. Give it together with
        `lag`.
    feels, forces
        The graph the plan was made for, as in `from_graph`. A plan that records
        them is refused by a simulation with another graph.

    Examples
    --------
    >>> import galax.simulation as gsim

    The Milky Way and the LMC feel each other, and the clusters feel both:

    >>> feels = {"gcs": ("mw", "lmc"), "mw": ("lmc",), "lmc": ("mw",)}
    >>> gsim.Plan.from_graph(feels).stages
    (('mw', 'lmc'), ('gcs',))

    Solve everything together instead:

    >>> plan = gsim.Plan([("mw", "lmc", "gcs")])
    >>> plan.check(feels)

    """

    # Tuples make the plan hashable, which a static field has to be.
    stages: tuple[Names, ...]
    lag: tuple[Pair, ...]
    segments: int | None
    feels: Feels | None
    forces: Forces | None

    def __init__(
        self,
        stages: Iterable[Iterable[str]],
        *,
        lag: Iterable[Iterable[str]] = (),
        segments: SupportsIndex | None = None,
        feels: Graph | None = None,
        forces: Graph | None = None,
    ) -> None:
        stages = tuple(_names(stage) for stage in stages)
        if () in stages:
            msg = f"a stage is empty: {stages}"
            raise ValueError(msg)
        segments = None if segments is None else operator.index(segments)
        lag = tuple(sorted({_pair(pair) for pair in lag}))
        if (segments or 0) < 1 if lag else segments is not None:
            msg = "a plan has `segments`, at least one, exactly when it has a `lag`"
            raise ValueError(msg)
        for name, value in (
            ("stages", stages),
            ("lag", lag),
            ("segments", segments),
            ("feels", None if feels is None else _feels(feels)),
            ("forces", None if forces is None else _forces(forces)),
        ):
            object.__setattr__(self, name, value)

    @classmethod
    def from_graph(
        cls,
        feels: Graph,
        forces: Graph | None = None,
        external: Iterable[str] = (),
    ) -> "Plan":
        """Return the plan with the smallest stages.

        Parameters
        ----------
        feels
            The names whose gravity each group feels.
        forces
            The target and the source of each force, by the force's name.
        external
            Names that are not simulated. Their paths come from elsewhere, so
            they get no stage.

        Examples
        --------
        >>> import galax.simulation as gsim

        >>> feels = {"gcs": (), "mw": ()}
        >>> gsim.Plan.from_graph(feels, forces={"push": ("gcs", "mw")}).stages
        (('mw',), ('gcs',))

        """
        feels, forces = _feels(feels), _forces(forces)
        plan = cls(_loops(_needs(feels, forces)), feels=feels, forces=forces)
        plan.check(feels, forces, external)
        return plan

    def check(
        self,
        feels: Graph,
        forces: Graph | None = None,
        external: Iterable[str] = (),
    ) -> None:
        """Raise `ValueError` if the plan cannot run this graph.

        The arguments are those of `from_graph`.

        Examples
        --------
        >>> import galax.simulation as gsim

        >>> plan = gsim.Plan([("gcs",), ("mw",)])
        >>> try:
        ...     plan.check({"gcs": ("mw",), "mw": ()})
        ... except ValueError as e:
        ...     print(e)
        'gcs' needs 'mw', which runs in a later stage

        """
        feels, forces = _feels(feels), _forces(forces)
        for kind, made_for, given in (
            ("feels", self.feels, feels),
            ("forces", self.forces, forces),
        ):
            if made_for is not None and dict(made_for) != dict(given):
                differ = sorted({name for name, _ in {*made_for} ^ {*given}})
                msg = f"the plan was made for another graph: `{kind}` of {differ}"
                raise ValueError(msg)

        needs = _needs(feels, forces)
        external = _names(external, ordered=False)
        if both := needs.keys() & external:
            msg = f"{sorted(both)} cannot be both simulated and external"
            raise ValueError(msg)
        for target, source in self.lag:
            if source not in needs.get(target, ()):
                msg = f"the lag {(target, source)} is not in the graph"
                raise ValueError(msg)

        runs = [name for stage in self.stages for name in stage]
        if sorted(runs) != sorted(needs):
            msg = f"the plan must run each of {list(needs)} once; it runs {runs}"
            raise ValueError(msg)

        when = dict.fromkeys(external, -1)
        when |= {name: i for i, stage in enumerate(self.stages) for name in stage}
        for name, source in (
            (k, v) for k, sources in needs.items() for v in sorted(sources)
        ):
            if source not in when:
                msg = f"{name!r} needs {source!r}, which is not a group"
                raise ValueError(msg)
            if when[source] > when[name] and (name, source) not in self.lag:
                msg = f"{name!r} needs {source!r}, which runs in a later stage"
                raise ValueError(msg)

    def save(self, path: str | pathlib.Path, /) -> None:
        """Write the plan to a JSON file.

        Examples
        --------
        >>> import pathlib
        >>> import tempfile
        >>> import galax.simulation as gsim

        >>> plan = gsim.Plan([("mw", "lmc"), ("gcs",)])
        >>> with tempfile.TemporaryDirectory() as d:
        ...     plan.save(pathlib.Path(d) / "plan.json")
        ...     loaded = gsim.Plan.load(pathlib.Path(d) / "plan.json")
        >>> loaded == plan
        True

        """
        data = {"version": _VERSION, **asdict(self)}
        for name in ("feels", "forces"):
            data[name] = None if data[name] is None else dict(data[name])
        pathlib.Path(path).write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | pathlib.Path, /) -> "Plan":
        """Read a plan that `save` wrote.

        Examples
        --------
        >>> import pathlib
        >>> import tempfile
        >>> import galax.simulation as gsim

        A plan can also be written by hand:

        >>> text = '{"version": 1, "stages": [["mw", "lmc"], ["gcs"]]}'
        >>> with tempfile.TemporaryDirectory() as d:
        ...     _ = (pathlib.Path(d) / "plan.json").write_text(text)
        ...     plan = gsim.Plan.load(pathlib.Path(d) / "plan.json")
        >>> plan.stages
        (('mw', 'lmc'), ('gcs',))

        """
        path = pathlib.Path(path)
        try:
            data = json.loads(path.read_bytes(), object_pairs_hook=_dict)
            if not isinstance(data, dict):
                msg = f"expected a JSON object, got {type(data).__name__}"
                raise TypeError(msg)  # noqa: TRY301
            version = data.pop("version", None)
            if version is True or version != _VERSION:
                msg = f"version {version!r}; this galax reads version {_VERSION}"
                raise ValueError(msg)  # noqa: TRY301
            for name, types in _IN_JSON.items():
                if name in data and type(data[name]) not in types:
                    msg = f"`{name}` cannot be {data[name]!r}"
                    raise ValueError(msg)  # noqa: TRY301
            return cls(**data)
        except (RecursionError, TypeError, ValueError) as e:
            msg = f"cannot read the plan file {path}: {e}"
            raise ValueError(msg) from e
