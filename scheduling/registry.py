"""One table describing every algorithm: used by the experiment runner and the app.

`guarantee(m)` returns the PROVEN worst-case ratio, or None when no
guarantee exists (plain GA, exact solver = 1 when it finishes).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .core import Instance, Schedule, bound_ls, bound_lpt, bound_multifit
from .exact import branch_and_bound
from .ga import ga, hybrid_ga
from .heuristics import lpt, ls, multifit, spt


@dataclass(frozen=True)
class AlgorithmInfo:
    name: str
    family: str            # "greedy (unsorted)", "greedy (sorted)", "exact", "metaheuristic"
    job_order: str         # how the job list is ordered
    guarantee: Callable[[int], float | None]
    guarantee_text: str
    source: str
    stochastic: bool       # needs a random seed
    run: Callable[..., Schedule]


ALGORITHMS: dict[str, AlgorithmInfo] = {
    "LS": AlgorithmInfo("LS", "greedy (unsorted)", "given order", bound_ls, "2 - 1/m (tight)",
                        "Graham 1966", False, lambda inst, **kw: ls(inst)),
    "SPT": AlgorithmInfo("SPT", "greedy (sorted ascending)", "non-decreasing p_j", bound_ls,
                         "2 - 1/m (tight); designed for sum C_j", "list-scheduling bound", False,
                         lambda inst, **kw: spt(inst)),
    "LPT": AlgorithmInfo("LPT", "greedy (sorted descending)", "non-increasing p_j", bound_lpt,
                         "4/3 - 1/(3m) (tight)", "Graham 1969", False, lambda inst, **kw: lpt(inst)),
    "MULTIFIT": AlgorithmInfo("MULTIFIT", "bin packing (sorted descending)", "non-increasing p_j (FFD)",
                              lambda m: bound_multifit(10), "13/11 + 2^-k, k = 10",
                              "Coffman-Garey-Johnson 1978; Yue 1990", False,
                              lambda inst, **kw: multifit(inst, k=10)),
    "GA": AlgorithmInfo("GA", "metaheuristic", "none (random population)", lambda m: None,
                        "no worst-case guarantee", "Min & Cheng 1999 (approach)", True,
                        lambda inst, seed=0, **kw: ga(inst, seed=seed, **kw)),
    "Hybrid GA": AlgorithmInfo("Hybrid GA", "metaheuristic + sorting", "LPT seed + local search", bound_lpt,
                               "<= LPT, so 4/3 - 1/(3m)", "seeding + elitism argument (Stage 1, 7.2)", True,
                               lambda inst, seed=0, **kw: hybrid_ga(inst, seed=seed, **kw)),
    "B&B (exact)": AlgorithmInfo("B&B (exact)", "exact", "non-increasing p_j (branching)", lambda m: 1.0,
                                 "optimal if it finishes in the time limit", "Dell'Amico & Martello 1995 (approach)",
                                 False, lambda inst, time_limit=10.0, **kw: branch_and_bound(inst, time_limit)),
}


def run_algorithm(name: str, instance: Instance, **kwargs) -> Schedule:
    return ALGORITHMS[name].run(instance, **kwargs)
