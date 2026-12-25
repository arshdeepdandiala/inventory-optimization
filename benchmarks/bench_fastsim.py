"""Time the C++ core against NumPy on the same work, and check they agree.

    python benchmarks/bench_fastsim.py          # a few minutes; writes results/cpp_benchmark.csv
    python benchmarks/bench_fastsim.py --quick  # fewer items and repeats, a smoke test

Fair-comparison rules (docs/cpp-core.md):
- Same inputs: every engine gets the same stored demand array, so outputs must be identical, and
  the script stops if they are not. Sampling is timed separately (end-to-end rows).
- Two NumPy baselines: the repo's existing ``simulate_periodic``, and ``fastsim``'s NumPy engine,
  which already uses the C++ core's algorithm (running on-order total, ring buffer, all items and
  policies vectorised). The C++ speed-up is quoted against the faster of the two (for the replay,
  fastsim's NumPy engine returns totals rather than a daily trace).
- C++ single-threaded and on all cores, so the kernel gain and the threading gain show apart.
- Wall-clock median of several runs after one warm-up run; nothing else heavy running.

Items are synthetic but shaped like the CA_1 food store (823 items, median 0.8 units a day, a
long right tail, variance 1-5x the mean), from a fixed seed.
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inventory_optimization import fastsim
from inventory_optimization.simulate import simulate_periodic

REVIEW, LEAD, WARMUP = 7, 3, 28
OUT = Path("results/cpp_benchmark.csv")


def items(n: int, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mean = np.clip(rng.lognormal(np.log(0.8), 1.1, n), 0.02, 80.0)
    var = mean * (1.0 + rng.lognormal(0.0, 0.6, n))
    return mean, var


def timed(fn, repeats: int) -> tuple[float, object]:
    out = fn()  # warm-up (imports, page faults, thread start-up)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def same(a, b, what: str) -> None:
    for x, y in zip(a, b, strict=True):
        if not np.array_equal(x, y):
            raise AssertionError(f"engines disagree on {what}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if not fastsim.has_cpp():
        raise SystemExit("install the C++ core first: pip install ./cpp")

    n_items = 200 if args.quick else 823
    days = 2100  # 300 weeks, as in simopt.in_model_fill
    slow_reps, fast_reps = (1, 3) if args.quick else (3, 7)
    cores = os.cpu_count() or 1
    mean, var = items(n_items)
    spec = fastsim.Sampled(mean, var, days, seed=7)
    demand = fastsim.sample_demand(spec, backend="numpy")
    s, S = fastsim.policy_grid(mean, var, REVIEW, LEAD)
    level = S[:, fastsim.Z_GRID.tolist().index(1.5) * len(fastsim.GAP_GRID)]  # z = 1.5, (R, S)
    rows = []

    def record(workload: str, engine: str, seconds: float, sim_days: float) -> None:
        rows.append(
            {
                "workload": workload,
                "engine": engine,
                "seconds": round(seconds, 4),
                "ns_per_policy_day": round(seconds / sim_days * 1e9, 2),
            }
        )
        print(f"{workload:<34} {engine:<22} {seconds:9.3f} s")

    # 1. One (R, S) level per item, full daily trace.
    levels = np.repeat(level[:, None], days // REVIEW + 1, axis=1)
    work = n_items * days
    t, ref = timed(lambda: simulate_periodic(demand, levels, REVIEW, LEAD), slow_reps)
    record("replay: 1 policy/item", "numpy simulate_periodic", t, work)
    ref = (ref.sold, ref.lost, ref.on_hand)
    t, totals = timed(
        lambda: fastsim.evaluate(demand, level - 1, level, REVIEW, LEAD, 0, "numpy"), slow_reps
    )
    same(
        (ref[0].sum(axis=1), ref[2].sum(axis=1)),
        (totals.sold[:, 0], totals.on_hand[:, 0]),
        "totals",
    )
    record("replay: 1 policy/item", "numpy fastsim (totals)", t, work)
    for engine, threads in (("cpp 1 thread", 1), (f"cpp {cores} threads", 0)):
        t, out = timed(
            lambda th=threads: fastsim.replay_periodic(demand, levels, REVIEW, LEAD, "cpp", th),
            fast_reps,
        )
        same(ref, (out.sold, out.lost, out.on_hand), "replay")
        record("replay: 1 policy/item", engine, t, work)

    # 2. The whole cost-search grid on stored demand: every (s, S) for every item.
    work = n_items * s.shape[1] * days
    label = f"grid: {s.shape[1]} policies/item"
    t, ref = timed(lambda: fastsim.evaluate(demand, s, S, REVIEW, LEAD, WARMUP, "numpy"), slow_reps)
    record(label, "numpy fastsim", t, work)
    ref = (ref.sold, ref.lost, ref.on_hand, ref.orders)
    for engine, threads in (("cpp 1 thread", 1), (f"cpp {cores} threads", 0)):
        t, out = timed(
            lambda th=threads: fastsim.evaluate(demand, s, S, REVIEW, LEAD, WARMUP, "cpp", th),
            fast_reps,
        )
        same(ref, (out.sold, out.lost, out.on_hand, out.orders), "grid")
        record(label, engine, t, work)
    if cores >= 2:
        for threads in sorted({2, 4, cores} - {1, cores}):
            t, _ = timed(
                lambda th=threads: fastsim.evaluate(demand, s, S, REVIEW, LEAD, WARMUP, "cpp", th),
                fast_reps,
            )
            record(label, f"cpp {threads} threads", t, work)

    # 3. End to end from a demand model: sampling included, each engine with its own generator.
    def search(engine: str):
        return fastsim.search_cost(spec, mean, var, REVIEW, LEAD, 0.01, 1.0, 2.0, WARMUP,
                                   backend=engine)  # fmt: skip

    t, _ = timed(lambda: search("numpy"), slow_reps)
    record("cost search, sampling included", "numpy fastsim", t, work)
    t, _ = timed(lambda: search("cpp"), fast_reps)
    record("cost search, sampling included", f"cpp {cores} threads", t, work)

    # 4. Smallest level per item for a 95% fill target, by bisection.
    hi = S.max(axis=1)
    t, ref = timed(
        lambda: fastsim.search_fill(demand, 0.95, REVIEW, LEAD, hi, WARMUP, "numpy"), slow_reps
    )
    steps = n_items * days * (np.log2(hi.max()) + 1)
    record("fill search (bisection)", "numpy fastsim", t, steps)
    for engine, threads in (("cpp 1 thread", 1), (f"cpp {cores} threads", 0)):
        t, out = timed(
            lambda th=threads: fastsim.search_fill(
                demand, 0.95, REVIEW, LEAD, hi, WARMUP, "cpp", th
            ),
            fast_reps,
        )
        same(ref, out, "fill search")
        record("fill search (bisection)", engine, t, steps)

    df = pd.DataFrame(rows)
    df["machine"] = f"{platform.machine()} {platform.system()}, {cores} cores"
    df["items"] = n_items
    df["days"] = days
    if not args.quick:
        OUT.parent.mkdir(exist_ok=True)
        df.to_csv(OUT, index=False)
        print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
