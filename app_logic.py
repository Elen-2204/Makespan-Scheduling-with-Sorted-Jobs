"""Non-UI logic for the Streamlit app (kept separate so it can be tested without Streamlit)."""
from __future__ import annotations

import random
import re
import time

import pandas as pd

from scheduling import (ALGORITHMS, DISTRIBUTIONS, Instance, branch_and_bound, demo_instances, evaluate,
                        graham_ls_tight, graham_lpt_tight, list_schedule, lower_bound, lower_bound_components,
                        lpt, random_instance, run_algorithm, spt)

# Fixed colour per algorithm (colour follows the algorithm everywhere in the app and the report).
ALGO_COLORS = {
    "LS": "#257de0",          # blue
    "SPT": "#f47230",         # orange
    "LPT": "#00b894",         # aqua
    "MULTIFIT": "#f2a600",    # yellow
    "GA": "#ee7fac",          # magenta
    "Hybrid GA": "#008a17",   # green
    "B&B (exact)": "#6a4ce2", # violet
}
ALGO_ORDER = list(ALGO_COLORS)
GA_NAMES = ("GA", "Hybrid GA")


def parse_jobs(text: str) -> tuple:
    """Parse '5, 5, 4 4;3' into (5, 5, 4, 4, 3). Raises ValueError with a readable message."""
    tokens = [t for t in re.split(r"[\s,;]+", text.strip()) if t]
    if not tokens:
        raise ValueError("Enter at least one processing time.")
    values = []
    for t in tokens:
        try:
            v = float(t)
        except ValueError:
            raise ValueError(f"'{t}' is not a number.") from None
        if v <= 0:
            raise ValueError(f"Processing times must be positive (got {t}).")
        values.append(int(v) if v.is_integer() else v)
    return tuple(values)


def preset_instances() -> dict:
    presets = dict(demo_instances())
    for m in (3, 4, 5):
        presets[f"Graham LPT worst case (m={m})"] = graham_lpt_tight(m)
        presets[f"Graham unsorted worst case (m={m})"] = graham_ls_tight(m)
    return presets


def run_selected(instance: Instance, algorithms: list, ga_params: dict | None = None, ga_seed: int = 0,
                 exact: bool = True, exact_time_limit: float = 3.0) -> dict:
    """Run the chosen algorithms. Returns {name: Schedule}; the exact solver runs last if requested."""
    ga_params = ga_params or {}
    out = {}
    for name in algorithms:
        if name == "B&B (exact)":
            continue
        if name in GA_NAMES:
            out[name] = run_algorithm(name, instance, seed=ga_seed, **ga_params)
        else:
            out[name] = run_algorithm(name, instance)
    if exact:
        out["B&B (exact)"] = branch_and_bound(instance, time_limit=exact_time_limit)
    return out


def optimum_info(results: dict) -> tuple:
    """(opt value or None, proven: bool, best known makespan)."""
    best = min(s.makespan for s in results.values()) if results else None
    exact = results.get("B&B (exact)")
    if exact is None:
        return None, False, best
    return (exact.makespan if exact.meta["optimal"] else None), bool(exact.meta["optimal"]), best


def metrics_table(results: dict) -> pd.DataFrame:
    opt, proven, best = optimum_info(results)
    rows = []
    for name in ALGO_ORDER:
        if name not in results:
            continue
        s = results[name]
        ev = evaluate(s, opt)
        info = ALGORITHMS[name]
        bound = info.guarantee(s.instance.m)
        rows.append({
            "Algorithm": name,
            "Job order": info.job_order,
            "Makespan": ev["makespan"],
            "Cmax / OPT": ev["ratio_opt"],
            "Cmax / LB": ev["ratio_lb"],
            "Proven bound": bound,
            "Imbalance": ev["imbalance"],
            "Utilization %": 100 * ev["utilization"],
            "Idle time": ev["idle"],
            "Runtime (ms)": 1000 * s.runtime_s,
        })
    return pd.DataFrame(rows)


def lb_table(instance: Instance) -> pd.DataFrame:
    c = lower_bound_components(instance)
    names = {"avg": "Average load ⌈P/m⌉", "pmax": "Longest job p_max",
             "pair": "Pigeonhole p_m + p_(m+1)", "pigeonhole_k": "Generalized pigeonhole"}
    return pd.DataFrame([{"Lower bound": names[k], "Value": v} for k, v in c.items()])


def random_order_study(instance: Instance, orders: int = 300, seed: int = 0) -> pd.DataFrame:
    """Makespan of list scheduling for many random job orders (same jobs, same machines)."""
    rng = random.Random(seed)
    idx = list(range(instance.n))
    rows = []
    for r in range(orders):
        rng.shuffle(idx)
        a, _ = list_schedule(instance.p, instance.m, idx)
        loads = [0] * instance.m
        for j, i in enumerate(a):
            loads[i] += instance.p[j]
        rows.append({"order": r, "makespan": max(loads)})
    return pd.DataFrame(rows)


def lpt_steps(instance: Instance) -> pd.DataFrame:
    """Step-by-step trace of LPT: which job goes where, and the loads after each step."""
    order = sorted(range(instance.n), key=lambda j: (-instance.p[j], j))
    loads = [0] * instance.m
    rows = []
    for step, j in enumerate(order, 1):
        i = min(range(instance.m), key=lambda k: (loads[k], k))
        loads[i] += instance.p[j]
        rows.append({"Step": step, "Job": f"J{j}", "p_j": instance.p[j], "Machine": f"M{i + 1}",
                     "Loads after step": ", ".join(str(round(L, 3)) for L in loads)})
    return pd.DataFrame(rows)


def bounds_by_m(max_m: int = 12) -> pd.DataFrame:
    """Proven worst-case ratios and the ratios actually reached on Graham's tight instances."""
    rows = []
    for m in range(2, max_m + 1):
        ls_inst, lpt_inst = graham_ls_tight(m), graham_lpt_tight(m)
        rows.append({
            "m": m,
            "LS bound 2 - 1/m": 2 - 1 / m,
            "LPT bound 4/3 - 1/(3m)": 4 / 3 - 1 / (3 * m),
            "MULTIFIT bound 13/11 (+2^-k)": 13 / 11,
            "LS on LS-tight": run_algorithm("LS", ls_inst).makespan / m,
            "LPT on LPT-tight": lpt(lpt_inst).makespan / (3 * m),
        })
    return pd.DataFrame(rows)


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t0
