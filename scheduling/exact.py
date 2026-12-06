"""Exact algorithms for P || Cmax (ground truth for small instances).

branch_and_bound: depth-first search over job->machine assignments, jobs taken
in sorted (non-increasing) order, with these ingredients:

  * initial upper bound UB = best of LPT and MULTIFIT (a good incumbent prunes early);
  * global lower bound LB = max(P/m, p_max, p_m + p_{m+1}); search stops as
    soon as UB == LB (the incumbent is then proven optimal);
  * placement rule: job k may go to machine i only if L_i + p_k <= T, where
    T is the best makespan still worth finding (UB - 1 for integer data);
  * capacity rule: prune if the free room below T on all machines,
    sum_i max(0, T - L_i), is smaller than the remaining work;
  * symmetry rule: machines with equal current load are interchangeable,
    so only one of them is tried.

All pruning rules only discard branches that cannot contain a schedule
better than the incumbent, so the result is optimal whenever the search
finishes within the time limit (meta["optimal"] = True).
"""
from __future__ import annotations

import itertools
import time

from .core import Instance, Schedule, lower_bound, machine_loads
from .ga import local_search
from .heuristics import lpt, multifit

MEMO_LIMIT = 2_000_000  # max stored states in the transposition table


class _Stop(Exception):
    """Raised to unwind the recursion (time limit reached or UB == LB)."""


def branch_and_bound(instance: Instance, time_limit: float = 10.0) -> Schedule:
    t0 = time.perf_counter()
    p, m, n = instance.p, instance.m, instance.n
    lb = lower_bound(instance)

    # Incumbent: best of LPT and MULTIFIT, polished by the same local search the hybrid GA uses.
    start = min((lpt(instance), multifit(instance)), key=lambda s: s.makespan)
    best_assignment = list(start.assignment)
    ub = start.makespan
    if n and ub > lb:
        polished, loads0 = local_search(p, list(best_assignment), machine_loads(p, best_assignment, m), m, 10 * n)
        if max(loads0) < ub:
            best_assignment, ub = polished, max(loads0)
    meta = {"lb": lb, "initial_ub": ub, "initial_from": start.algorithm,
            "nodes": 0, "optimal": False, "timed_out": False}

    if n == 0 or ub <= lb:
        meta["optimal"] = True
        return Schedule(instance, best_assignment, "B&B (exact)", time.perf_counter() - t0, meta)

    integer = instance.is_integer
    order = sorted(range(n), key=lambda j: (-p[j], j))  # sorted jobs again
    q = [p[j] for j in order]
    remaining = [0] * (n + 1)  # remaining[k] = sum of q[k:]
    for k in range(n - 1, -1, -1):
        remaining[k] = remaining[k + 1] + q[k]

    loads = [0] * m
    current = [-1] * n  # current[k] = machine of the k-th job in sorted order
    deadline = t0 + time_limit
    state = {"ub": ub, "target": (ub - 1) if integer else ub - 1e-9, "nodes": 0}
    seen: set = set()

    def record_solution() -> None:
        nonlocal best_assignment
        new_ub = max(loads)
        state["ub"] = new_ub
        state["target"] = (new_ub - 1) if integer else new_ub - 1e-9
        assignment = [-1] * n
        for k, i in enumerate(current):
            assignment[order[k]] = i
        best_assignment = assignment
        if new_ub <= lb:  # matches the lower bound: proven optimal
            raise _Stop

    def dfs(k: int) -> None:
        state["nodes"] += 1
        if state["nodes"] & 4095 == 0 and time.perf_counter() > deadline:
            meta["timed_out"] = True
            raise _Stop
        if k == n:
            record_solution()
            return
        target = state["target"]
        # capacity rule
        room = 0
        for L in loads:
            if L < target:
                room += target - L
        if room + 1e-9 < remaining[k]:
            return
        # transposition rule: the same multiset of loads at the same depth was
        # already explored with a target >= the current one and gave nothing better
        state_key = (k, tuple(sorted(loads)))
        if state_key in seen:
            return
        if len(seen) < MEMO_LIMIT:
            seen.add(state_key)
        pk = q[k]
        tried = set()
        for i in sorted(range(m), key=loads.__getitem__):  # least-loaded first
            L = loads[i]
            if L in tried:  # symmetry rule
                continue
            tried.add(L)
            if L + pk > state["target"] + 1e-9:  # placement rule (sorted: later machines are fuller)
                break
            loads[i] = L + pk
            current[k] = i
            dfs(k + 1)
            loads[i] = L

    try:
        dfs(0)
        meta["optimal"] = True  # search space exhausted: incumbent is optimal
    except _Stop:
        meta["optimal"] = not meta["timed_out"]
    except RecursionError:  # pragma: no cover - n is far below the recursion limit in practice
        meta["timed_out"] = True
    meta["nodes"] = state["nodes"]
    dt = time.perf_counter() - t0
    return Schedule(instance, best_assignment, "B&B (exact)", dt, meta)


def brute_force(instance: Instance) -> Schedule:
    """Enumerate all m^(n-1) assignments (job 0 fixed on machine 0). Tests only, n <= ~10."""
    t0 = time.perf_counter()
    p, m, n = instance.p, instance.m, instance.n
    if n == 0:
        return Schedule(instance, [], "brute force", 0.0, {"optimal": True})
    best, best_a = None, None
    for rest in itertools.product(range(m), repeat=n - 1):
        a = (0,) + rest
        loads = [0] * m
        for j, i in enumerate(a):
            loads[i] += p[j]
        c = max(loads)
        if best is None or c < best:
            best, best_a = c, a
    return Schedule(instance, list(best_a), "brute force", time.perf_counter() - t0, {"optimal": True})
