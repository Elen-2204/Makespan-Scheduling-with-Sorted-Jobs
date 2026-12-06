"""Core model for P || Cmax (makespan scheduling on identical parallel machines).

Notation follows the Stage 1 document:
    n jobs with processing times p_j > 0, m identical machines,
    a schedule is an assignment sigma: job -> machine,
    L_i = load of machine i, Cmax = max_i L_i, P = sum_j p_j.

Everything here is pure Python (no third-party dependencies) so the engine
can be imported by the experiment runner, the tests and the Streamlit app.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

Number = float  # processing times may be int or float; ints are used by all generators


# ----------------------------------------------------------------------------
# Problem instance
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Instance:
    """An instance of P || Cmax.

    Attributes
    ----------
    p : tuple of processing times, p[j] > 0. Job j is identified by its index.
    m : number of identical machines (m >= 1).
    name : optional label (used in experiments and the app).
    """

    p: tuple
    m: int
    name: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.m, int) or self.m < 1:
            raise ValueError(f"m must be a positive integer, got {self.m!r}")
        p = tuple(self.p)
        for j, pj in enumerate(p):
            if isinstance(pj, bool) or not isinstance(pj, (int, float)):
                raise TypeError(f"p[{j}] must be a number, got {pj!r}")
            if not math.isfinite(pj) or pj <= 0:
                raise ValueError(f"p[{j}] must be positive and finite, got {pj!r}")
        object.__setattr__(self, "p", p)

    @property
    def n(self) -> int:
        return len(self.p)

    @property
    def total(self) -> Number:
        """P = sum of all processing times."""
        return sum(self.p)

    @property
    def is_integer(self) -> bool:
        return all(isinstance(pj, int) for pj in self.p)


# ----------------------------------------------------------------------------
# Schedules
# ----------------------------------------------------------------------------
def machine_loads(p: Sequence[Number], assignment: Sequence[int], m: int) -> list:
    """L_i = sum of p_j over jobs j with assignment[j] == i."""
    loads = [0] * m
    for j, i in enumerate(assignment):
        loads[i] += p[j]
    return loads


@dataclass
class Schedule:
    """Result of a scheduling algorithm.

    assignment[j] = index of the machine that processes job j.
    Because machines are identical and there are no precedences, the order of
    jobs *on* a machine does not change its load, so the assignment fully
    determines the makespan. `sequence` records the order in which an
    algorithm placed jobs on each machine (used for Gantt charts only).
    """

    instance: Instance
    assignment: list
    algorithm: str
    runtime_s: float = 0.0
    meta: dict = field(default_factory=dict)
    sequence: list | None = None  # sequence[i] = job ids on machine i, in start order

    def __post_init__(self) -> None:
        validate_assignment(self.instance, self.assignment)
        if self.sequence is None:
            seq: list = [[] for _ in range(self.instance.m)]
            for j, i in enumerate(self.assignment):
                seq[i].append(j)
            self.sequence = seq

    @property
    def loads(self) -> list:
        return machine_loads(self.instance.p, self.assignment, self.instance.m)

    @property
    def makespan(self) -> Number:
        return max(self.loads) if self.instance.n else 0

    def gantt(self) -> list:
        """Rows (machine, job, start, end, p) for plotting a Gantt chart."""
        rows = []
        for i, jobs in enumerate(self.sequence):
            t = 0
            for j in jobs:
                pj = self.instance.p[j]
                rows.append({"machine": i, "job": j, "start": t, "end": t + pj, "p": pj})
                t += pj
        return rows


def validate_assignment(instance: Instance, assignment: Sequence[int]) -> None:
    """Raise ValueError unless every job is assigned to exactly one valid machine."""
    if len(assignment) != instance.n:
        raise ValueError(f"assignment has length {len(assignment)}, expected n={instance.n}")
    for j, i in enumerate(assignment):
        if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < instance.m:
            raise ValueError(f"job {j} assigned to invalid machine {i!r} (m={instance.m})")


# ----------------------------------------------------------------------------
# Lower bounds on OPT  (Stage 1, section 4.2)
# ----------------------------------------------------------------------------
def lower_bound_components(instance: Instance) -> dict:
    """The three classical lower bounds on the optimal makespan.

    avg   = P / m              (some machine carries at least the average load)
    pmax  = max_j p_j          (the longest job runs somewhere, no preemption)
    pair  = p_(m) + p_(m+1)    (pigeonhole on the m+1 longest jobs; only if n > m)

    For integer instances, the optimal makespan is an integer, so ceil(P/m)
    is also a valid bound.
    """
    p, m = instance.p, instance.m
    if instance.n == 0:
        return {"avg": 0, "pmax": 0, "pair": 0}
    avg = instance.total / m
    if instance.is_integer:
        avg = -(-instance.total // m)  # exact integer ceil(P/m)
    srt = sorted(p, reverse=True)
    pair = srt[m - 1] + srt[m] if instance.n > m else 0
    # Generalisation of the pair bound (pigeonhole with k+1 jobs): among the
    # k*m + 1 longest jobs some machine gets at least k+1 of them, and the
    # cheapest such group is the k+1 smallest of those jobs. k = 1 gives `pair`.
    general = 0
    k = 2
    while k * m + 1 <= instance.n:
        top = k * m + 1
        general = max(general, sum(srt[top - k - 1: top]))
        k += 1
    return {"avg": avg, "pmax": srt[0], "pair": pair, "pigeonhole_k": general}


def lower_bound(instance: Instance) -> Number:
    """LB = max(P/m, p_max, p_m + p_{m+1}) <= OPT."""
    return max(lower_bound_components(instance).values())


# ----------------------------------------------------------------------------
# Theoretical worst-case guarantees (only proven results, see Stage 1 table)
# ----------------------------------------------------------------------------
def bound_ls(m: int) -> float:
    """Graham (1966): list scheduling in any order, 2 - 1/m (tight)."""
    return 2 - 1 / m


def bound_lpt(m: int) -> float:
    """Graham (1969): LPT, 4/3 - 1/(3m) (tight)."""
    return 4 / 3 - 1 / (3 * m)


def bound_lpt_k(m: int, k: int) -> float:
    """Coffman & Sethi (1976): (k+1)/k - 1/(km) when the critical machine holds k jobs."""
    return (k + 1) / k - 1 / (k * m)


def bound_multifit(k_iterations: int) -> float:
    """Coffman-Garey-Johnson (1978) with Yue (1990): 13/11 + 2^-k."""
    return 13 / 11 + 2.0 ** (-k_iterations)


# ----------------------------------------------------------------------------
# Evaluation metrics (Stage 1, section 4.1 and 4.3)
# ----------------------------------------------------------------------------
def evaluate(schedule: Schedule, opt: Number | None = None) -> dict[str, Any]:
    """Quality metrics of a schedule.

    ratio_lb  = Cmax / LB   (upper estimate of the true ratio, always available)
    ratio_opt = Cmax / OPT  (true ratio, only when OPT is known)
    imbalance = Cmax / (P/m) >= 1
    utilization = P / (m * Cmax) <= 1
    idle = m * Cmax - P
    """
    inst = schedule.instance
    cmax = schedule.makespan
    lb = lower_bound(inst)
    total, m = inst.total, inst.m
    loads = schedule.loads
    return {
        "algorithm": schedule.algorithm,
        "n": inst.n,
        "m": m,
        "makespan": cmax,
        "lb": lb,
        "opt": opt,
        "ratio_lb": cmax / lb if lb else 1.0,
        "ratio_opt": (cmax / opt) if opt else None,
        "imbalance": cmax / (total / m) if total else 1.0,
        "utilization": total / (m * cmax) if cmax else 1.0,
        "idle": m * cmax - total,
        "min_load": min(loads) if loads else 0,
        "max_load": max(loads) if loads else 0,
        "certified_optimal": cmax == lb,  # Cmax = LB proves optimality
        "runtime_s": schedule.runtime_s,
    }


def critical_machine_job_count(schedule: Schedule) -> int:
    """k = number of jobs on a machine that attains the makespan (for Coffman-Sethi)."""
    loads = schedule.loads
    cmax = max(loads)
    return min(len(schedule.sequence[i]) for i, L in enumerate(loads) if L == cmax)
