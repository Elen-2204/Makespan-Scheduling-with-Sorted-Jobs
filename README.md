# Makespan Scheduling with Sorted Jobs (P || Cmax)

Advanced Algorithms project (UFAR, M1). This is the scheduling engine (Stage 2). It covers greedy heuristics with and without sorting, an exact solver and genetic algorithms, together with tests and a reproducible experiment runner.

## Quick start

```bash
python -m pytest -q                                   # 1026 tests, about 2 s
python -m experiments.run_experiments --smoke         # end-to-end pipeline check, seconds
python -m experiments.run_experiments --exp A B C D   # full experiments (Stage 3)
```

Stage 3 (experiments, analysis, app):

```bash
python -m experiments.run_experiments --exp A B C D   # about 5 min on 2 cores; writes results/exp*.csv
python -m experiments.analysis                        # results/summary/*.csv, results/summary.md, results/figures/*.png
streamlit run app.py                                  # interactive demo in the browser
```

The `results/` folder in this package already contains the full runs used in the report, so the app's "Experiment results" page works straight away. Re-running the experiments regenerates them with identical makespans (runtimes depend on the machine).

The engine (`scheduling/`) uses only the Python standard library (Python >= 3.10). The other packages in `requirements.txt` are for the tests and for the Stage 3 app.

```python
from scheduling import Instance, lpt, branch_and_bound, evaluate
inst = Instance((5, 5, 4, 4, 3, 3, 3), m=3)      # Graham's LPT worst case for m = 3
print(lpt(inst).makespan)                          # 11
print(branch_and_bound(inst).makespan)             # 9  -> ratio 11/9 = 4/3 - 1/(3*3)
```

## Project layout

| File | Contents |
| --- | --- |
| `scheduling/core.py` | `Instance`, `Schedule`, loads, lower bounds, proven bound formulas, evaluation metrics |
| `scheduling/heuristics.py` | Shared `list_schedule` rule; LS, SPT, LPT; MULTIFIT with First-Fit Decreasing |
| `scheduling/exact.py` | Branch-and-bound (exact, with time limit); brute force (used by the tests) |
| `scheduling/ga.py` | GA and hybrid GA (LPT seeding + local search), with convergence history |
| `scheduling/instances.py` | Seeded random instances (4 distributions), Graham tight instances, demo set |
| `scheduling/registry.py` | One table of all algorithms with family, job order and proven guarantee |
| `experiments/config.py` | The fixed experimental protocol (grids, seeds, budgets) |
| `experiments/run_experiments.py` | Runs experiments A–D and writes one raw CSV row per execution |
| `tests/test_scheduling.py` | Correctness, edge cases, bounds, B&B vs brute force, GA properties |

## Algorithms

All of them solve the same model: P || Cmax, with identical machines and independent, non-preemptive jobs.

| Algorithm | Job order | Proven worst-case ratio | Time |
| --- | --- | --- | --- |
| LS | given (unsorted) | 2 − 1/m, tight (Graham 1966) | O(n log m) |
| SPT | non-decreasing p | 2 − 1/m (designed for ΣCj, not Cmax) | O(n log n) |
| **LPT** | **non-increasing p (sorted)** | **4/3 − 1/(3m), tight (Graham 1969)** | O(n log n) |
| MULTIFIT | non-increasing p (FFD) | 13/11 + 2^−k (CGJ 1978, Yue 1990), k = 10 | O(n log n + k·n·m) |
| GA | none | none | budget-limited |
| Hybrid GA | LPT seed + local search | ≤ LPT, so 4/3 − 1/(3m) | budget-limited |
| B&B | non-increasing p (branching) | optimal if it finishes | exponential worst case |

**List scheduling (`list_schedule`).** Jobs are taken in list order. Each one goes on the currently least-loaded machine, found with a min-heap of (load, machine); ties go to the lowest machine index. LS, SPT and LPT all call this one function and differ only in the list order. This isolates the effect of sorting.

**MULTIFIT.** Binary search on a capacity C between C_L = max(P/m, p_max) and C_U = max(2P/m, p_max). For each C, First-Fit Decreasing tries to pack the jobs into at most m bins of size C. After k halvings, the last successful packing is returned.

**Branch-and-bound.** Depth-first search that places the jobs in sorted order. The starting incumbent is the best of LPT and MULTIFIT, polished by local search. The search stops as soon as the incumbent equals the lower bound LB. Pruning rules, each of which discards only branches that cannot beat the incumbent:

1. **Placement.** A job goes to a machine only if the load stays ≤ UB − 1 (integer data).
2. **Capacity.** Prune if the total free room below the target is smaller than the remaining work.
3. **Symmetry.** Among machines with equal load, only one is tried.
4. **Transposition table.** The same multiset of loads at the same depth is never explored twice.

If the time limit is reached, the best schedule found is returned with `meta["optimal"] = False`.

**Lower bound.** LB = max(⌈P/m⌉, p_max, p_m + p_{m+1}, generalized pigeonhole). The last term works like this: among the k·m + 1 longest jobs, some machine gets k + 1 of them. If any algorithm's result equals LB, that result is optimal.

**GA.** Encoding: gene j = machine of job j. Fitness: (Cmax, Σ L_i²) compared lexicographically; the second term breaks ties on plateaus. Operators: tournament selection (size 3), uniform crossover (0.9), mutation that moves each job with probability 1/n, and elitism (2). The run stops at the generation budget, the stall limit, the time limit, or when Cmax = LB.

**Hybrid GA.** The initial population contains the LPT schedule. Every child is improved by local search: moves and swaps out of the most-loaded machine, accepted only if both affected loads end below the old maximum. Because of LPT seeding and elitism, the result is never worse than LPT.

## Metrics

Each run reports:

- makespan
- LB and OPT, plus whether OPT is proven
- Cmax/OPT and Cmax/LB
- imbalance = Cmax / (P/m)
- utilization = P / (m · Cmax)
- idle time = m · Cmax − P
- runtime
- the proven bound
- the number of jobs on the critical machine

**When OPT is not proven** (B&B timed out), the true ratio lies between Cmax/best-known and Cmax/LB, so both are reported.

## Reproducibility

Instance seeds are strings such as `"2026|n=25|m=10|U(1,100)|rep=3"`, given to `random.Random`, which is deterministic across platforms. GA seeds are 0..9 for every instance. `results/environment.txt` records the Python version, CPU and master seed, because runtimes depend on the machine.
