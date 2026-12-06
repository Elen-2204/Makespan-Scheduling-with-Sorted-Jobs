"""Greedy heuristics for P || Cmax.

All list-scheduling variants share ONE procedure (`list_schedule`); they differ
only in the order of the job list. This is the point of the project:

    LS   - list in the given (unsorted) order          -> ratio <= 2 - 1/m
    SPT  - list sorted by non-decreasing p_j            -> ratio <= 2 - 1/m
    LPT  - list sorted by non-increasing p_j ("sorted") -> ratio <= 4/3 - 1/(3m)

MULTIFIT also uses the sorted (non-increasing) order, through First-Fit
Decreasing bin packing inside a binary search on the makespan.
"""
from __future__ import annotations

import heapq
import random
import time
from typing import Sequence

from .core import Instance, Schedule


# ----------------------------------------------------------------------------
# The shared greedy rule
# ----------------------------------------------------------------------------
def list_schedule(p: Sequence, m: int, order: Sequence[int]) -> tuple[list, list]:
    """Graham's list scheduling.

    Take the jobs in the order given by `order`; put each job on the machine
    with the currently smallest load (ties -> lowest machine index).

    Returns (assignment, sequence): assignment[j] = machine of job j,
    sequence[i] = jobs on machine i in the order they were placed.
    Running time O(n log m) with a binary heap of (load, machine).
    """
    heap = [(0, i) for i in range(m)]  # already a valid heap
    assignment = [-1] * len(p)
    sequence: list = [[] for _ in range(m)]
    for j in order:
        load, i = heapq.heappop(heap)
        assignment[j] = i
        sequence[i].append(j)
        heapq.heappush(heap, (load + p[j], i))
    return assignment, sequence


def lpt_order(p: Sequence) -> list:
    """Job indices sorted by non-increasing processing time (ties: lower index first)."""
    return sorted(range(len(p)), key=lambda j: (-p[j], j))


def spt_order(p: Sequence) -> list:
    """Job indices sorted by non-decreasing processing time (ties: lower index first)."""
    return sorted(range(len(p)), key=lambda j: (p[j], j))


def _run_list(instance: Instance, order: Sequence[int], name: str, meta: dict | None = None) -> Schedule:
    t0 = time.perf_counter()
    assignment, sequence = list_schedule(instance.p, instance.m, order)
    dt = time.perf_counter() - t0
    return Schedule(instance, assignment, name, dt, meta or {}, sequence)


# ----------------------------------------------------------------------------
# Public algorithms
# ----------------------------------------------------------------------------
def ls(instance: Instance) -> Schedule:
    """List Scheduling in the order the jobs are given (unsorted baseline)."""
    return _run_list(instance, range(instance.n), "LS")


def ls_random(instance: Instance, seed: int = 0) -> Schedule:
    """List Scheduling on a uniformly random permutation (unsorted, seeded)."""
    order = list(range(instance.n))
    random.Random(seed).shuffle(order)
    return _run_list(instance, order, "LS-random", {"seed": seed})


def spt(instance: Instance) -> Schedule:
    """Shortest Processing Time first, then list scheduling.

    Note: SPT is the optimal rule for total completion time (sum C_j), a
    different objective. Here it is the 'opposite sort direction' control.
    """
    t0 = time.perf_counter()
    order = spt_order(instance.p)
    s = _run_list(instance, order, "SPT")
    s.runtime_s = time.perf_counter() - t0  # include the sort in the runtime
    return s


def lpt(instance: Instance) -> Schedule:
    """Longest Processing Time first (sorted jobs), then list scheduling."""
    t0 = time.perf_counter()
    order = lpt_order(instance.p)
    s = _run_list(instance, order, "LPT")
    s.runtime_s = time.perf_counter() - t0
    return s


# ----------------------------------------------------------------------------
# MULTIFIT (Coffman, Garey & Johnson 1978)
# ----------------------------------------------------------------------------
_EPS = 1e-9


def first_fit_decreasing(p: Sequence, order: Sequence[int], capacity: float, max_bins: int):
    """First-Fit Decreasing with a bin capacity and at most `max_bins` bins.

    `order` must already be sorted by non-increasing p. Each item goes into the
    lowest-indexed open bin where it fits; a new bin is opened otherwise.
    Returns (assignment, sequence) or None if more than max_bins bins are needed.
    """
    loads: list = []
    sequence: list = []
    assignment = [-1] * len(p)
    for j in order:
        pj = p[j]
        for b, load in enumerate(loads):
            if load + pj <= capacity + _EPS:
                loads[b] += pj
                sequence[b].append(j)
                assignment[j] = b
                break
        else:
            if len(loads) == max_bins:
                return None
            loads.append(pj)
            sequence.append([j])
            assignment[j] = len(loads) - 1
    while len(sequence) < max_bins:  # unused machines stay empty
        sequence.append([])
    return assignment, sequence


def multifit(instance: Instance, k: int = 10) -> Schedule:
    """MULTIFIT: binary search on the capacity C, testing feasibility with FFD.

    Start: C_L = max(P/m, p_max)    (no packing into m bins can be below this)
           C_U = max(2P/m, p_max)   (FFD always succeeds here, CGJ 1978)
    Repeat k times: C = (C_L + C_U)/2; if FFD fits into m bins then C_U = C
    (keep that packing) else C_L = C.  The last successful packing is returned.
    Guarantee (Yue 1990): Cmax <= (13/11 + 2^-k) * OPT.
    """
    t0 = time.perf_counter()
    p, m = instance.p, instance.m
    if instance.n == 0:
        return Schedule(instance, [], "MULTIFIT", 0.0, {"k": k})
    order = sorted(range(len(p)), key=lambda j: (-p[j], j))
    total, pmax = instance.total, max(p)
    c_low = max(total / m, pmax)
    c_up = max(2 * total / m, pmax)

    best = first_fit_decreasing(p, order, c_up, m)
    if best is None:  # cannot happen by the CGJ lemma; guard against float issues
        a, s = list_schedule(p, m, order)
        best = (a, s)
    successful = 0
    for _ in range(k):
        c = (c_low + c_up) / 2
        packed = first_fit_decreasing(p, order, c, m)
        if packed is not None:
            c_up, best = c, packed
            successful += 1
        else:
            c_low = c
    assignment, sequence = best
    dt = time.perf_counter() - t0
    return Schedule(instance, assignment, "MULTIFIT", dt,
                    {"k": k, "final_capacity": c_up, "successful_iterations": successful}, sequence)
