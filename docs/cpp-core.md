# C++ simulation core (v2.1)

Simulation is this library's referee: every service claim is checked by a day-by-day lost-sales simulation, and
M4 tunes policies by simulating them ([simopt](simopt.md)). That makes the simulator the bottleneck as soon as you
search over policies. v2.1 adds an optional C++20 core that simulates many (s, S) policies per item on all cores,
behind one Python module, `inventory_optimization.fastsim`. The NumPy engine stays as the reference and the
fallback.

**Headline (823 items, 300 weeks of daily demand, 4-vCPU cloud VM):**

| Workload | NumPy | C++ 1 thread | C++ 4 threads |
|---|---|---|---|
| Cost search: 328 (s, S) policies per item, 567M policy-days | 4.34 s | 0.46 s (**9.5×**) | 0.16 s (**28×**) |
| Same, with demand sampling included | 3.95 s | | 0.15 s (**27×**) |
| Fill-target search: smallest (R, S) level for 95% fill, by bisection | 0.15 s | 0.036 s (4.2×) | 0.014 s (11×) |
| One policy per item, full daily trace (vs `simulate_periodic`) | 0.155 s | 0.017 s (8.9×) | 0.014 s (11×) |
| M4 study end to end (`python -m inventory_optimization.simopt_study`) | 28.9 s before, 7–9 s after the NumPy fix | | 5.7 s |

Every row gives identical results with both engines, so the script stops if they ever differ. The numbers come
from `results/cpp_benchmark.csv` (`python benchmarks/bench_fastsim.py`).

The last row matters most for this repo, and most of its gain is **not** C++. Profiling showed the M4 study
drew the same 300 weeks of random demand 21 times, once per multiplier. Drawing once and scoring all
multipliers in one vectorised pass cut it from 28.9 s to 7–9 s in plain NumPy. The C++ core then took it to
5.7 s. What remains is mostly imports and the fill-rate formula, not simulation.

## What it does

```python
import inventory_optimization.fastsim as fs

spec = fs.Sampled(mean_per_day, var_per_day, days=2100, seed=7)  # daily count demand
best = fs.search_cost(
    spec,
    mean_per_day,
    var_per_day,
    review=7,
    lead=3,
    holding=0.01,
    lost_penalty=1.0,
    order_cost=2.0,
    warmup=28,
)
best.s, best.S, best.cost, best.fill  # cheapest (s, S) per item

level, fill = fs.search_fill(spec, 0.95, review=7, lead=3, s_hi=200)  # smallest (R, S) for 95% fill
fs.resolve_backend()  # 'cpp' if installed, else 'numpy'
```

- **Simulation** (`evaluate`). The rules are those of `simulate_periodic` (IOMS ch. 5.3), generalised to (s, S)
  (IOMS ch. 8). Review every R days. Order up to S when the inventory position is at or below s. The order
  lands L + 1 days later, and demand the shelf can't meet is lost. With whole units, `s = S - 1` is (R, S).
  It returns units sold, units lost, average stock on hand and the number of orders, for every policy of
  every item.
- **Policy grid** (`policy_grid`). It uses the books' units, so one grid fits fast and slow movers.
  S = mean over R + L plus z standard deviations, with z from −1 to 4 in steps of 0.125. s sits a gap below S,
  measured in review-period demands from 0 to 3. Gap 0 is (R, S), and larger gaps skip reviews to save
  ordering cost. That gives 41 × 8 = 328 candidates per item.
- **Cost search** (`search_cost`). The cost per day is holding × average on hand + penalty × units lost +
  order cost × orders, with an optional fill floor. Every policy of an item sees the same demand path
  (common random numbers), so the cheapest policy wins on merit, not on luck.
- **Fill search** (`search_fill`). This finds the smallest whole S whose simulated fill reaches the target. On
  a fixed demand path fill rises with S, so bisection needs about log₂(S_max) simulations instead of S_max.
  A test checks it against a linear scan.
- `simopt.in_model_fills` and `fastsim.replay_periodic` are drop-in replacements that the M4 study now uses.
  Its `results/simopt.csv` is byte-identical before and after.

## Design decisions (and why)

1. **Profile before rewriting.** `cProfile` on the M4 study showed 30% of the time went to redrawing the same
   random numbers and 50% to `simulate_periodic`. Fixing the redraws first was free and portable. C++ only went
   where the simulation itself was the cost.
2. **Optional core, one API.** The C++ core is a separate package (`cpp/`, built by scikit-build-core). The
   library still installs with `pip install .` and no compiler. The forecasting engine, the sourcing repo and
   the decision app keep working unchanged. `backend="auto"` uses C++ when present. `IOPT_BACKEND=numpy`
   forces the reference.
3. **pybind11.** It is the most widely used binding library, and it has first-class NumPy arrays and
   CMake support. nanobind is a little faster to call, but there are only a handful of calls per study, so
   call overhead doesn't matter. Numba would have meant a second implementation language inside the Python
   package, plus a JIT dependency for every user.
4. **Threads with `std::thread`, not OpenMP.** Apple clang ships without OpenMP, and libc++ lacks parallel
   `std::execution`. A 40-line pool (`parallel_for`) hands out items from an atomic counter. That is dynamic
   scheduling, because items cost different amounts: sampling a fast mover takes longer, and bisection steps
   vary. Each item writes only its own output slots, so the hot path has no locks. Exceptions in a worker reach
   the caller. The GIL is released while the core runs.
5. **Own random numbers.** `<random>`'s engines are specified exactly, but its distributions are not:
   libstdc++ (Linux) and libc++ (Mac) return different gamma and Poisson draws from the same seed. The core uses
   Xoshiro256** with one SplitMix-seeded stream per item. Gamma comes from Marsaglia–Tsang, and Poisson from
   multiplication below λ = 10 and PTRS above it (the same methods NumPy uses). The stream depends only on
   (seed, item), so **results don't depend on the thread count**, and a test checks that. One caveat:
   `std::log` can differ in the last bit between C libraries, which could very rarely flip one draw between a
   Mac and Linux.
6. **A faster algorithm before faster hardware.** `simulate_periodic` sums the whole arrival array on every
   review day, which is O(days²/R). Both new engines keep a running on-order total and an (L + 1)-slot ring
   of arrivals, which is O(days).
7. **Policies side by side (structure of arrays).** One policy's day loop is latency-bound, because each day
   waits for yesterday's stock. The kernel runs 16 policies of one item in lanes, so the compiler emits SIMD
   and the CPU overlaps 16 dependency chains. Measured on 256 items × 64 policies × 2,100 days with Google
   Benchmark (`cpp/bench`):

   | Lanes | 1 | 4 | 8 | 16 | 32 |
   |---|---|---|---|---|---|
   | ms, 1 thread | 130 | 71 | 74 | **56** | 64 |

   `-march=native` gained only 4% (56 → 54 ms), so the default build stays portable.
8. **Bit-identical by construction.** Both engines do the same floating-point operations in the same order.
   `-ffp-contract=off` stops the compiler from fusing multiply-adds, and ties go to the first grid column. So
   on the same demand array the engines agree exactly, not within a tolerance. With `Sampled` demand, each
   engine uses its own generator, so they agree statistically. The tests check the moments, P(D = 0), the 95th
   percentile and the fill rate.

## How correctness is checked

- **C++ (GoogleTest, 26 tests):** sampler moments for every Poisson branch and gamma shape, hand-worked
  simulations, a block of 16 lanes against 16 one-at-a-time runs, bisection against a linear scan, the same
  results on 1 and 4 threads, and exceptions crossing threads. CI runs them under ASan + UBSan (GCC and
  Clang) and ThreadSanitizer.
- **Python (`tests/test_fastsim*.py`, 18 tests):** the NumPy engine against `simulate_periodic`, then C++
  against NumPy. That covers grid evaluation (whole and fractional demand), both searches, the daily trace
  with changing levels, thread-count independence, and the sampler's distribution. Without the core, the 9
  parity tests skip and everything else still runs.
- **CI:** a plain install with no compiler (Python 3.11 and 3.12), then the core on Ubuntu (GCC) and macOS
  (Apple clang, arm64) with parity tests and a benchmark smoke run.

## Reading the speed-ups

- **Against the right baseline.** The C++ numbers are quoted against `fastsim`'s NumPy engine, which already
  has the better algorithm and is vectorised over items × policies. Against the old `simulate_periodic`, the
  gaps would look larger.
- **Thread scaling is 1.95× on 2 threads and 2.9× on 4.** The work per item is independent, so the shortfall
  at 4 comes from the machine, not from locking. A cloud VM's vCPUs share the host's caches and memory
  bandwidth, and they may be hyper-threads, which the VM doesn't show. Which of these applies here is not
  verified. A laptop with more performance cores should scale further. To measure it, run
  `python benchmarks/bench_fastsim.py`, which writes the machine into the CSV.
- **Fill search gains less (4× on one thread).** Bisection is sequential, so it can't use the 16 lanes,
  while NumPy vectorises it across all items at once.
- **The daily trace barely gains from threads.** It writes three item × day arrays, so memory bandwidth, not
  arithmetic, sets the pace.

## What the speed buys

A per-item (s, S) search over 328 policies and 300 weeks takes 0.15 s for this store's 823 items. A planner
could re-tune 100,000 SKUs overnight in about 20 seconds on a laptop, against roughly 9 minutes in NumPy. It
also makes room for things that were too slow before: more demand paths per item, tuning the DC and store
levers of the network by simulation (the open item from M3), and pooled tuning for slow movers.

## Limitations and next steps

- **One site only.** The two-echelon network simulator (`simulate.simulate`, with DC rationing) is still
  NumPy, and it is the next candidate.
- **Fixed lead times**, as in the NumPy simulator. Stochastic lead times (IOMS ch. 6) would fit the same kernel
  with a per-order lead-time draw.
- **The grid search is exhaustive.** That is fine at 328 points, and it's what makes it exact and easy to
  defend. A finer grid would call for a local search around the grid optimum.
- **Measured on one x86 cloud VM.** Apple-silicon numbers should be added from a run on a Mac.

## How to run

```bash
pip install -e ".[dev]" ./cpp                     # library + C++ core (Xcode command-line tools on a Mac)
pytest                                            # 76 tests; parity tests run because the core is installed
python benchmarks/bench_fastsim.py                # timings + agreement check -> results/cpp_benchmark.csv
cmake -S cpp -B cpp/build -G Ninja -DIOPT_BUILD_BENCH=ON && cmake --build cpp/build
ctest --test-dir cpp/build && cpp/build/iopt_bench   # GoogleTest suite and micro-benchmarks
```
