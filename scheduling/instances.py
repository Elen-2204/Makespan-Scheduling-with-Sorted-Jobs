"""Reproducible instance generators.

Every random instance is defined by (n, m, distribution, seed). The seed is
turned into a random.Random stream, so the same parameters always give the
same processing times on any machine and Python version >= 3.2
(string seeds are hashed with SHA-512 by `random.seed`, version 2).
"""
from __future__ import annotations

import math
import random

from .core import Instance

# name -> (description, sampler(rng) -> positive int)
DISTRIBUTIONS = {
    "U(1,100)": ("uniform integers 1..100 (standard benchmark)", lambda r: r.randint(1, 100)),
    "U(50,100)": ("uniform 50..100, narrow: jobs of similar size", lambda r: r.randint(50, 100)),
    "U(1,1000)": ("uniform 1..1000, wide range", lambda r: r.randint(1, 1000)),
    "Exp(50)": ("exponential with mean 50, rounded up (a few very long jobs)",
                lambda r: max(1, math.ceil(r.expovariate(1 / 50)))),
}


def instance_seed(master_seed: int, n: int, m: int, dist: str, rep: int) -> str:
    """Deterministic, human-readable seed for one experiment cell and replication."""
    return f"{master_seed}|n={n}|m={m}|{dist}|rep={rep}"


def random_instance(n: int, m: int, dist: str = "U(1,100)", seed=0) -> Instance:
    if dist not in DISTRIBUTIONS:
        raise ValueError(f"unknown distribution {dist!r}; choose from {list(DISTRIBUTIONS)}")
    rng = random.Random(seed)
    sampler = DISTRIBUTIONS[dist][1]
    p = tuple(sampler(rng) for _ in range(n))
    return Instance(p, m, f"{dist} n={n} m={m} seed={seed}")


# ----------------------------------------------------------------------------
# Worst-case (tight) instances from the theory (Stage 1, sections 4.4 and 4.5)
# ----------------------------------------------------------------------------
def graham_ls_tight(m: int) -> Instance:
    """m(m-1) unit jobs followed by one job of length m.

    LS in this order: Cmax = 2m - 1.  OPT = m.  Ratio = 2 - 1/m.
    """
    return Instance(tuple([1] * (m * (m - 1)) + [m]), m, f"Graham LS-tight m={m}")


def graham_lpt_tight(m: int) -> Instance:
    """Two jobs each of length 2m-1, 2m-2, ..., m+1, plus three jobs of length m.

    n = 2m + 1.  LPT: Cmax = 4m - 1.  OPT = 3m.  Ratio = 4/3 - 1/(3m).
    """
    p = [x for x in range(2 * m - 1, m, -1) for _ in (0, 1)] + [m, m, m]
    return Instance(tuple(p), m, f"Graham LPT-tight m={m}")


# ----------------------------------------------------------------------------
# Demonstration instances (draft for the defense; finalised in Stage 4)
# ----------------------------------------------------------------------------
def demo_instances() -> dict:
    return {
        "LPT worst case (m=3)": graham_lpt_tight(3),          # 5,5,4,4,3,3,3 -> LPT 11, OPT 9
        "Unsorted worst case (m=4)": graham_ls_tight(4),      # LS 7, LPT = OPT = 4
        "Random medium (n=30, m=5)": random_instance(30, 5, "U(1,100)", seed="demo-30-5"),
        "Hard ratio n/m=2.5 (n=25, m=10)": random_instance(25, 10, "U(1,100)", seed="demo-25-10"),
    }
