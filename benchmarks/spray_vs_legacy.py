"""Time and memory of `galax.streams.spray` against `galax.streams.legacy`.

Every implementation runs the same stream: 1002 particles (501 releases) over
5 Gyr, Leapfrog at a fixed 0.5 Myr step, with one of two setups.

- ``chen``: Chen+24 with a 4 pc Plummer progenitor potential. Spray's modes
  against the legacy `MockStreamGenerator`. The legacy `StreamSimulator` has
  no progenitor potential, so it isn't in this setup.
- ``fardal``: Fardal+15 with no progenitor potential. Spray's modes against
  both legacy simulators. `StreamSimulator`'s ``VMap`` gradient is NaN here:
  its solve for the release at ``t1`` has zero length.

Each case is a forward run or the gradient of the summed positions with
respect to the host's mass scale, the progenitor's state today and ``t_age``.
Each repeat of each case is its own process with XLA's Eigen thread pool off
and no compilation cache, and the repeats are interleaved across cases, so load
on the machine hits every case alike. A process reports the compile time, the
wall and CPU time of the first call, the compiled program's
``memory_analysis`` temp, its peak RSS and the 1-minute load when it ends.
XLA:CPU still runs independent operations of a call on several threads (this
jaxlib has no switch for that), so the CPU column shows each call's total work.
The table gives the worst of the kept repeats, rounded up: a bound, not a
typical value. A measurement is dropped if the load from outside it, its load
less its own mean busy threads (CPU over wall time), was above the machine's
core count, which each measurement records.
That estimate is rough, since the 1-minute average lags. A case with fewer than
two kept repeats is flagged. A case whose every repeat failed is left out of
the table; the run prints each failure. Run with::

    uv run python benchmarks/spray_vs_legacy.py --host nfw --out nfw.jsonl
    uv run python benchmarks/spray_vs_legacy.py --report nfw.jsonl
"""

import os

os.environ.setdefault("JAX_ENABLE_X64", "True")  # must precede jax import

import argparse
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

import diffrax as dfx
import jax
import jax.numpy as jnp
import jax.random as jr
import jaxmore.loop_strategies as lstrat

import diffraxtra as dfxtra
import unxt as u
from xmmutablemap import ImmutableMap

import galax.coordinates as gc
import galax.fields as gf
import galax.orbits as go
import galax.potential as gp
import galax.streams as gs

SETUPS = {
    "chen": [
        "spray-whole",
        "spray-copies-vmap",
        "spray-copies-scan",
        "spray-copies-chunk64",
        "spray-track-vmap",
        "spray-track-scan",
        "spray-track-chunk64",
        "mockstream-vmap",
        "mockstream-scan",
    ],
    "fardal": [
        "spray-whole",
        "spray-copies-vmap",
        "spray-copies-scan",
        "spray-copies-chunk64",
        "mockstream-vmap",
        "mockstream-scan",
        "streamsim-vmap",
        "streamsim-scan",
    ],
}
# 10_000 steps of 0.5 Myr; SPRAY_BENCH_SMALL=1 runs 5 releases over 200 Myr,
# to check the cases quickly.
SMALL = os.environ.get("SPRAY_BENCH_SMALL") not in (None, "", "0")
N_RELEASE, STEPS_PER_RELEASE, T_AGE = (5, 4, 200.0) if SMALL else (501, 20, 5000.0)
H = T_AGE / ((N_RELEASE - 1) * STEPS_PER_RELEASE)  # Myr
ENV = {
    "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false",
    "JAX_ENABLE_COMPILATION_CACHE": "false",
}
USYS = u.unitsystem("galactic")
MSAT = jnp.asarray(1e5)
# The inputs (host mass scale, progenitor's state today, t_age).
X = (
    jnp.asarray(1.0),
    jnp.concat(
        [
            jnp.asarray([30.0, 10.0, 20.0]),
            u.ustrip("kpc/Myr", u.Q(jnp.asarray([10.0, -150.0, -20.0]), "km/s")),
        ]
    ),
    jnp.asarray(T_AGE),
)


def build(host_name: str, setup: str, impl: str):  # noqa: C901
    """Return ``loss(s, w_today, t_age)``."""
    chen = setup == "chen"

    def host(s):
        if host_name == "nfw":
            return gp.NFWPotential(m=1e12 * s, r_s=15.0, units=USYS)
        mw = gp.MilkyWayPotential(units=USYS)
        halo = gp.NFWPotential(m=5.4e11 * s, r_s=15.62, units=USYS)
        return gp.CompositePotential(
            **{k: v for k, v in mw.items() if k != "halo"}, halo=halo
        )

    def plummer(m):
        return gp.PlummerPotential(m_tot=m, r_s=4e-3, units=USYS)

    def total(*ws):
        return sum(jnp.sum(w[:, :3]) for w in ws)

    def schedule(t_age):
        return gs.spray.Uniform(t_age, N_RELEASE, STEPS_PER_RELEASE)

    family, *rest = impl.split("-")
    if family == "spray":
        gsp = gs.spray
        kind = rest[0]
        if kind == "whole":
            mode = gsp.WholeStream()
        else:
            prog = gsp.Copies() if kind == "copies" else gsp.SharedTrack()
            loop = lstrat.VMap if rest[1] == "vmap" else lstrat.Scan
            # Without `batch_size`, so `--before` runs on code that lacks it.
            chunk = rest[1].removeprefix("chunk")
            batch = () if chunk == rest[1] else (int(chunk),)
            mode = gsp.PerParticle(prog, loop, *batch)
        sim = gsp.SpraySimulator(
            gsp.Chen2024DF() if chen else gsp.Fardal2015DF(),
            mode,
            progenitor_potential=plummer if chen else None,
        )

        def loss(s, w, t_age):
            r = sim(jr.key(0), host(s), w, MSAT, schedule(t_age))
            return total(r.lead, r.trail)

        return loss

    # The legacy simulators: Leapfrog at the same fixed step, with the adjoint
    # and integer `max_steps` that reverse mode needs.
    leap = {
        "solver": gf.Leapfrog(),
        "stepsize_controller": dfx.ConstantStepSize(),
        "adjoint": dfx.RecursiveCheckpointAdjoint(),
        "max_steps": int(T_AGE / H) + 100,
    }
    vmapped = rest[0] == "vmap"
    if family == "mockstream":
        df = gs.legacy.ChenStreamDF() if chen else gs.legacy.FardalStreamDF()
        integ = go.OrbitSolver(**leap)

        def loss(s, w, t_age):
            gen = gs.legacy.MockStreamGenerator(
                df,
                host(s),
                progenitor_potential=plummer(MSAT) if chen else None,
                progenitor_integrator=integ,
                stream_integrator=integ,
                dt0=H,
            )
            w0 = gc.PhaseSpaceCoordinate(
                q=u.Q(w[:3], "kpc"), p=u.Q(w[3:], "kpc/Myr"), t=u.Q(0.0, "Myr")
            )
            ts = u.Q(schedule(t_age).release_times(), "Myr")
            mock, _ = gen.run(jr.key(0), ts, w0, u.Q(MSAT, "Msun"), vmapped=vmapped)
            return total(mock["lead"].w(units=USYS), mock["trail"].w(units=USYS))

        return loss

    # `StreamSimulator` takes its solver options as a static, so hashable, mapping.
    solver, kw = dfxtra.DiffEqSolver(**leap), ImmutableMap({"dt0": H})
    loop = lstrat.VMap if vmapped else lstrat.Scan
    ssim = gs.legacy.StreamSimulator()

    def loss(s, w, t_age):
        pot = host(s)
        ics = ssim.init(
            pot,
            (w[:3], w[3:]),
            0.0,
            release_times=schedule(t_age).release_times(),
            Msat=MSAT,
            kinematic_df=gs.spray.Fardal2015DF(),
            key=jr.key(0),
            solver=solver,
            solver_kwargs=kw,
        )
        lead, trail = ssim.run(loop, pot, ics, t1=0.0, solver=solver, solver_kwargs=kw)
        return total(jnp.concat(lead, axis=-1), jnp.concat(trail, axis=-1))

    return loss


def peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10  # B vs KiB


def child(host: str, setup: str, impl: str, what: str) -> None:
    """Measure one case in this process and print it as one JSON line."""
    loss = build(host, setup, impl)
    fn = loss if what == "fwd" else jax.grad(loss, argnums=(0, 1, 2))
    t = time.perf_counter()
    compiled = jax.jit(fn).lower(*X).compile()
    compile_s = time.perf_counter() - t
    t, c = time.perf_counter(), time.process_time()
    out = jax.block_until_ready(compiled(*X))
    run_s, cpu_s = time.perf_counter() - t, time.process_time() - c
    finite = all(bool(jnp.all(jnp.isfinite(a))) for a in jax.tree.leaves(out))
    print(
        json.dumps(
            {
                "host": host,
                "setup": setup,
                "impl": impl,
                "what": what,
                "compile_s": compile_s,
                "run_s": run_s,
                "cpu_s": cpu_s,
                "temp_mib": compiled.memory_analysis().temp_size_in_bytes / 2**20,
                "rss_mib": peak_rss_mib(),
                "finite": finite,
                "load": os.getloadavg()[0],
                "cpus": os.cpu_count(),
            }
        )
    )


def report(path: str) -> None:
    """Print the worst of the kept repeats per case, rounded up, as a table."""
    with Path(path).open() as f:
        runs = [json.loads(line) for line in f]
    rows: dict[tuple[str, ...], list[dict]] = {}
    for r in runs:
        key = (r["host"], r["setup"], r["impl"], r["what"])
        rows.setdefault(key, [])
        # a run from before "cpus" was recorded gets the reporting machine's
        if r["load"] - r["cpu_s"] / r["run_s"] <= r.get("cpus", os.cpu_count()):
            rows[key].append(r)
    print(
        "kept: load - run CPU / run <= the cores of the machine that ran it; "
        "raw load column is the worst kept"
    )

    def up(v: float, digits: int = 2) -> str:
        """``v`` rounded up to ``digits`` significant figures."""
        if v <= 0:
            return "0"
        scale = 10 ** (math.floor(math.log10(v)) - digits + 1)
        return f"{math.ceil(v / scale) * scale:.6g}"

    cols = "compile (s) | run (s) | run CPU (s) | temp (MiB) | peak RSS (MiB) | load"
    print(f"| host | setup | impl | what | n | {cols} |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for (host, setup, impl, what), rs in rows.items():
        if len(rs) < 2:
            blank = " |" * 6  # the table's other columns
            print(
                f"| {host} | {setup} | {impl} | {what} | {len(rs)} (too few) |{blank}"
            )
            continue
        worst = {
            k: max(r[k] for r in rs)
            for k in ("compile_s", "run_s", "cpu_s", "temp_mib", "rss_mib", "load")
        }
        bad = "" if all(r["finite"] for r in rs) else " (non-finite!)"
        keys = ("compile_s", "run_s", "cpu_s", "temp_mib", "rss_mib")
        nums = " | ".join(up(worst[k]) for k in keys)
        print(
            f"| {host} | {setup} | {impl}{bad} | {what} | {len(rs)} | {nums} "
            f"| {worst['load']:.0f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", choices=["nfw", "mw"], default="nfw")
    parser.add_argument(
        "--setups", nargs="+", choices=list(SETUPS), default=list(SETUPS)
    )
    parser.add_argument("--impls", nargs="+", help="a subset of each setup's impls")
    parser.add_argument(
        "--what", nargs="+", choices=["fwd", "grad"], default=["fwd", "grad"]
    )
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--out", help="write each measurement here, as JSON lines")
    parser.add_argument(
        "--before",
        metavar="PYTHON",
        help="also run the spray cases (but chunks) with this interpreter, as "
        "'IMPL (before)', interleaved: e.g. the .venv of a worktree at main",
    )
    parser.add_argument(
        "--report", metavar="JSONL", help="only print the table of a run"
    )
    parser.add_argument("--child", nargs=4, metavar=("HOST", "SETUP", "IMPL", "WHAT"))
    args = parser.parse_args()

    if args.child:
        child(*args.child)
        return
    if args.report:
        report(args.report)
        return
    if not args.out:
        parser.error("--out is required to run")

    cases = [
        (args.host, s, i, w)
        for s in args.setups
        for i in SETUPS[s]
        if not args.impls or i in args.impls
        for w in args.what
    ]
    runs = []  # each case next to its "(before)" twin
    for c in cases:
        runs.append((sys.executable, "", c))
        if args.before and c[2].startswith("spray") and "chunk" not in c[2]:
            runs.append((args.before, " (before)", c))
    env = os.environ | ENV
    Path(args.out).write_text("")
    for rep in range(args.reps):  # interleaved: every case once per repeat
        print(f"rep {rep} start: load {os.getloadavg()}", flush=True)
        for python, tag, case in runs:
            proc = subprocess.run(  # noqa: S603
                [python, __file__, "--child", *case],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
            if proc.returncode != 0 or not line.startswith("{"):
                print(f"FAILED rep {rep} {case}:\n{proc.stderr[-2000:]}", flush=True)
                continue
            r = json.loads(line)
            r["impl"] += tag
            r["rep"] = rep
            with Path(args.out).open("a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"rep {rep} {' '.join(case)}{tag}: {line}", flush=True)
        print(f"rep {rep} end: load {os.getloadavg()}", flush=True)
    report(args.out)


if __name__ == "__main__":
    main()
