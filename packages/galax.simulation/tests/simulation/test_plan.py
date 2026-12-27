"""Tests of the order in which a simulation runs its groups."""

import itertools
import json
import re

import numpy as np
import pytest

import galax.simulation as gsim

GAL = {"mw": ("lmc", "sgr"), "lmc": ("mw", "sgr"), "sgr": ("mw", "lmc")}
FEELS = {
    "gd1": ("mw", "lmc", "sgr", "pert"),
    "gcs": ("mw", "lmc"),
    "pert": ("mw", "lmc", "sgr"),
    **GAL,
}
#: The error for something that is not a list of names, without or with the
#: type-checking hook.
NAMES = "(expected names, |Type-check error)"


def lagged() -> gsim.Plan:
    """Return a plan that cuts the loop between the MW, the LMC and Sgr."""
    return gsim.Plan(
        [("mw", "lmc"), ("sgr",)], lag={("mw", "sgr"), ("lmc", "sgr")}, segments=200
    )


def test_default_order() -> None:
    """Groups that feel each other share a stage, after the stages they need."""
    stages = (("mw", "lmc", "sgr"), ("pert",), ("gd1",), ("gcs",))
    assert gsim.Plan.from_graph(FEELS).stages == stages


def test_names_in_a_stage_keep_the_order_of_the_graph() -> None:
    """A loop is listed as in `feels`, not in the order it was walked."""
    feels = {"a": ("c",), "b": ("a",), "c": ("b",)}
    assert gsim.Plan.from_graph(feels).stages == (("a", "b", "c"),)


def test_the_order_of_what_a_group_feels_does_not_matter() -> None:
    """Otherwise a set would give another plan in another process."""
    a = gsim.Plan.from_graph({"gcs": ("mw", "lmc"), "mw": (), "lmc": ()})
    b = gsim.Plan.from_graph({"gcs": ("lmc", "mw", "mw"), "mw": (), "lmc": ()})
    assert a.stages == (("mw",), ("lmc",), ("gcs",))
    assert a.feels[0] == ("gcs", ("lmc", "mw"))
    assert a == b


def test_a_graph_may_hold_iterators() -> None:
    """A generator can be read only once, and must not lose dependencies."""

    def graph() -> dict:
        return {"gcs": (n for n in ["mw"]), "mw": ()}

    assert gsim.Plan.from_graph(graph()).stages == (("mw",), ("gcs",))
    with pytest.raises(ValueError, match="'gcs' needs 'mw'"):
        gsim.Plan([("gcs",), ("mw",)]).check(graph())


def test_a_long_chain_of_groups() -> None:
    """The depth of the graph is not limited by Python's recursion limit."""
    names = [f"g{i}" for i in range(1100)]
    feels = {name: (below,) for name, below in itertools.pairwise(names)}
    plan = gsim.Plan.from_graph({**feels, names[-1]: ()})
    assert plan.stages == tuple((name,) for name in reversed(names))


def test_a_force_is_a_dependency() -> None:
    """The target of a force runs with or after its source."""
    feels = {"gcs": (), "mw": ()}
    assert gsim.Plan.from_graph(feels).stages == (("gcs",), ("mw",))
    plan = gsim.Plan.from_graph(feels, {"push": ("gcs", "mw")})
    assert plan.stages == (("mw",), ("gcs",))


@pytest.mark.parametrize("external", [("mw",), {"mw"}])
def test_external_names_are_not_staged(external) -> None:
    """An external name is already done, so it needs no stage."""
    plan = gsim.Plan.from_graph({"gcs": ("mw",)}, external=external)
    assert plan.stages == (("gcs",),)


@pytest.mark.parametrize("external", [("mw",), "mw"])
def test_a_simulated_name_cannot_be_external(external) -> None:
    """A name has one source. A string is not a list of names here either."""
    with pytest.raises(ValueError, match="'mw'"):
        gsim.Plan.from_graph({"mw": (), "gcs": ("mw",)}, external=external)


@pytest.mark.parametrize(
    ("feels", "forces", "match"),
    [
        ({"gcs": ("m31",)}, {}, "m31"),
        ({"gcs": ()}, {"push": ("gcs", "m31")}, "m31"),
        ({"gcs": ()}, {"push": ("m31", "gcs")}, "m31"),
        ({"gcs": "mw", "mw": ()}, {}, "'mw'"),  # a string instead of a tuple
        ({"gcs": ()}, {"push": ("gcs",)}, "target, source"),
        ({"gcs": (), "mw": ()}, {"push": {"gcs", "mw"}}, "order"),  # a set has none
        # the last one would win, as in a dict
        ([("mw", ()), ("gcs", ("mw",)), ("gcs", ())], {}, "'gcs' is given twice"),
        ({"gcs": ()}, [("push", ("gcs", "gcs"))] * 2, "'push' is given twice"),
    ],
)
def test_bad_graphs_raise(feels, forces, match) -> None:
    """A name that is nowhere in the graph is an error, not a new group."""
    with pytest.raises(ValueError, match=match):
        gsim.Plan.from_graph(feels, forces)


def test_a_malformed_pair_is_named() -> None:
    """The type-checking hook looks at one pair at random, so it may miss this one."""
    with pytest.raises(
        (ValueError, TypeError), match="element #1 has|Type-check error"
    ):
        gsim.Plan.from_graph([("mw", ()), ("gcs",)])


@pytest.mark.parametrize(
    ("stages", "match"),
    [
        # needs a later stage
        ([("gcs",), ("mw", "lmc", "sgr"), ("pert",), ("gd1",)], "gcs.*lmc"),
        # splits a loop
        ([("mw", "lmc"), ("sgr",), ("pert",), ("gd1",), ("gcs",)], "sgr"),
        # leaves one out
        ([("mw", "lmc", "sgr"), ("pert",), ("gd1",)], "gcs"),
        # lists one twice
        ([("mw", "lmc", "sgr", "mw"), ("pert",), ("gd1",), ("gcs",)], "mw"),
        # names an unknown group
        ([("mw", "lmc", "sgr"), ("pert",), ("gd1",), ("gcs",), ("m31",)], "m31"),
    ],
)
def test_bad_plans_raise(stages, match) -> None:
    """A plan written by hand must fit the graph."""
    with pytest.raises(ValueError, match=match):
        gsim.Plan(stages).check(FEELS)


def test_a_stage_must_not_be_a_string() -> None:
    """`["mw"]` would otherwise mean the groups "m" and "w"."""
    with pytest.raises(ValueError, match="'mw'"):
        gsim.Plan(["mw"])


def test_a_stage_must_not_be_a_set() -> None:
    """Its order would change from one process to the next."""
    with pytest.raises(ValueError, match="order"):
        gsim.Plan([{"mw", "lmc"}])


def test_a_stage_must_not_be_empty() -> None:
    """There would be nothing to solve in it."""
    with pytest.raises(ValueError, match="empty"):
        gsim.Plan([("mw",), ()])


def test_segments_must_be_an_integer() -> None:
    """A NumPy integer is one, and is saved as one."""
    lag = [("mw", "sgr")]
    plan = gsim.Plan([("mw",), ("sgr",)], lag=lag, segments=np.int64(3))
    assert type(plan.segments) is int
    with pytest.raises(TypeError):
        gsim.Plan([("mw",), ("sgr",)], lag=lag, segments=2.5)


def test_one_stage_for_everything_is_allowed() -> None:
    """Solving everything together needs no order."""
    gsim.Plan([tuple(FEELS)]).check(FEELS)


def test_lag_cuts_a_loop() -> None:
    """A lagged pair may need a later stage; the others still may not."""
    lagged().check(GAL)
    only_mw = gsim.Plan([("mw", "lmc"), ("sgr",)], lag={("mw", "sgr")}, segments=200)
    with pytest.raises(ValueError, match="'lmc' needs 'sgr'"):
        only_mw.check(GAL)


@pytest.mark.parametrize(
    "kw",
    [
        {"lag": {("mw", "sgr")}},
        {"lag": {("mw", "sgr")}, "segments": 0},
        {"segments": 200},
        {"segments": 0},
    ],
)
def test_lag_and_segments_go_together(kw) -> None:
    """Each one means nothing without the other."""
    with pytest.raises(ValueError, match="segments"):
        gsim.Plan([("mw", "lmc"), ("sgr",)], **kw)


def test_a_lag_is_a_pair() -> None:
    """Anything but a target and a source is an error."""
    with pytest.raises(ValueError, match="target, source"):
        gsim.Plan([("mw",), ("sgr",)], lag=[("mw", "sgr", "lmc")], segments=10)


def test_a_lag_must_be_in_the_graph() -> None:
    """A lagged pair written the wrong way round is an error."""
    plan = gsim.Plan([("mw",), ("gcs",)], lag={("mw", "gcs")}, segments=10)
    with pytest.raises(ValueError, match=re.escape("('mw', 'gcs')")):
        plan.check({"mw": (), "gcs": ("mw",)})


@pytest.mark.parametrize(
    "plan",
    [gsim.Plan.from_graph(FEELS, {"drag": ("lmc", "mw")}), lagged()],
    ids=["from_graph", "lagged"],
)
def test_save_and_load(plan, tmp_path) -> None:
    """A loaded plan is the saved one, and works in its place as a dict key."""
    plan.save(tmp_path / "plan.json")
    # Files of version 1 hold the graph as JSON objects.
    data = json.loads((tmp_path / "plan.json").read_bytes())
    assert all(isinstance(data[k], dict | None) for k in ("feels", "forces"))
    loaded = gsim.Plan.load(tmp_path / "plan.json")
    assert loaded == plan
    assert hash(loaded) == hash(plan)


def test_plans_that_differ_are_unequal() -> None:
    """`jax.jit` compares static fields, so every field must count."""
    a = lagged()
    b = gsim.Plan(a.stages, lag=a.lag, segments=100)
    assert a != b
    # The lagged pairs have no order, and naming one twice changes nothing.
    assert a == gsim.Plan(a.stages, lag=[*a.lag[::-1], a.lag[0]], segments=200)
    assert gsim.Plan([("mw",), ("gcs",)]) != gsim.Plan([("gcs",), ("mw",)])


def test_a_plan_can_be_rebuilt_from_its_fields() -> None:
    """For example to merge two stages and keep the graph."""
    a = gsim.Plan.from_graph(FEELS, {"drag": ("lmc", "mw")})
    b = gsim.Plan([tuple(FEELS)], feels=a.feels, forces=a.forces)
    assert (b.feels, b.forces) == (a.feels, a.forces)


def test_loading_into_a_different_graph_raises(tmp_path) -> None:
    """A plan made for one graph is refused by another."""
    forces = {"drag": ("lmc", "mw")}
    gsim.Plan.from_graph(FEELS, forces).save(tmp_path / "plan.json")
    plan = gsim.Plan.load(tmp_path / "plan.json")
    plan.check({k: FEELS[k][::-1] for k in reversed(FEELS)}, forces)  # order is free
    with pytest.raises(ValueError, match="gcs"):
        plan.check({**FEELS, "gcs": ("mw",)}, forces)
    for other in ({}, {"drag": ("mw", "lmc")}):  # no force, or the other way round
        with pytest.raises(ValueError, match="drag"):
            plan.check(FEELS, other)


def test_unknown_file_version_raises(tmp_path) -> None:
    """A file from a later galax is not read as if it were today's format."""
    (tmp_path / "plan.json").write_text('{"version": 99, "stages": []}')
    with pytest.raises(ValueError, match="99"):
        gsim.Plan.load(tmp_path / "plan.json")


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "Expecting value"),
        pytest.param("[" * 100_000, "", id="nested too deeply"),
        ("[]", "JSON object, got list"),
        ('{"stages": []}', "version None"),
        ('{"version": true, "stages": []}', "version True"),
        ('{"version": "1", "stages": []}', "version '1'"),
        ('{"version": 1}', "stages"),
        ('{"version": 1, "stages": [], "stage": []}', "'stage'"),
        ('{"version": 1, "stages": null}', "`stages` cannot be None"),
        ('{"version": 1, "stages": {}}', "`stages` cannot be {}"),
        ('{"version": 1, "stages": [], "lag": {}}', "`lag` cannot be {}"),
        ('{"version": 1, "stages": [], "segments": "3"}', "`segments` cannot be '3'"),
        ('{"version": 1, "stages": [], "segments": true}', "`segments` cannot be True"),
        ('{"version": 1, "stages": [], "feels": []}', r"`feels` cannot be \[\]"),
        ('{"version": 1, "stages": [], "forces": []}', r"`forces` cannot be \[\]"),
        ('{"version": 1, "stages": [["mw", 1]]}', "1"),
        (
            '{"version": 1, "stages": [], "feels": {"mw": null}}',
            f"{NAMES}.*None",
        ),
        ('{"version": 1, "stages": [{"mw": 1}]}', "(names in order|Type-check error)"),
        ('{"version": 1, "stages": [], "feels": {"mw": {"lmc": 1}}}', NAMES),
        ('{"version": 1, "stages": [], "feels": {"a": [], "a": []}}', "'a' is given"),
    ],
)
def test_malformed_files_raise(text, match, tmp_path) -> None:
    """The error names the file and what is wrong in it."""
    (tmp_path / "plan.json").write_text(text)
    with pytest.raises(ValueError, match=rf"(?s)plan\.json: .*{match}"):
        gsim.Plan.load(tmp_path / "plan.json")
