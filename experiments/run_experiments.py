"""Run the experiments defined in config.py and write raw results to CSV.

Usage (from the project root):
    python -m experiments.run_experiments --smoke          # ~seconds, checks the pipeline
    python -m experiments.run_experiments --exp A B C D     # full runs (Stage 3)
    python -m experiments.run_experiments --exp A --workers 2

Every row is one (instance, algorithm[, seed]) execution. Nothing is averaged
here: aggregation happens in the analysis step, so the raw data stays auditable.
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import config as C  # noqa: E402
from scheduling import (ALGORITHMS, branch_and_bound, evaluate, graham_ls_tight,  # noqa: E402
                        graham_lpt_tight, instance_seed, list_schedule, lower_bound, lpt, random_instance,
                        run_algorithm, spt)
from scheduling.core import Schedule, critical_machine_job_count  # noqa: E402

RESULTS = ROOT / "results"

FIELDS = ["experiment", "instance_id", "dist", "n", "m", "jobs_per_machine", "rep", "algorithm", "run_seed",
          "makespan", "lb", "opt", "opt_proven", "ratio_opt", "ratio_lb", "imbalance", "utilization",
          "idle", "certified_optimal", "runtime_s", "bound", "k_critical", "extra"]


def _row(exp, inst_id, dist, inst, ratio, rep, sched, opt, opt_proven, run_seed="", extra=""):
    ev = evaluate(sched, opt if opt_proven else None)
    info = ALGORITHMS.get(sched.algorithm)
    bound = info.guarantee(inst.m) if info else None
    return {
        "experiment": exp, "instance_id": inst_id, "dist": dist, "n": inst.n, "m": inst.m,
        "jobs_per_machine": ratio, "rep": rep, "algorithm": sched.algorithm, "run_seed": run_seed,
        "makespan": ev["makespan"], "lb": ev["lb"], "opt": opt, "opt_proven": opt_proven,
        "ratio_opt": ev["ratio_opt"], "ratio_lb": ev["ratio_lb"], "imbalance": ev["imbalance"],
        "utilization": ev["utilization"], "idle": ev["idle"], "certified_optimal": ev["certified_optimal"],
        "runtime_s": sched.runtime_s, "bound": bound,
        "k_critical": critical_machine_job_count(sched) if inst.n else "", "extra": extra,
    }


# ----------------------------------------------------------------------------
# Experiment A: heuristics vs exact
# ----------------------------------------------------------------------------
def _task_A(args):
    m, ratio, dist, rep, algorithms, time_limit = args
    n = max(1, round(ratio * m))
    seed = instance_seed(C.MASTER_SEED, n, m, dist, rep)
    inst = random_instance(n, m, dist, seed)
    exact = branch_and_bound(inst, time_limit=time_limit)
    opt, proven = exact.makespan, exact.meta["optimal"]
    iid = f"A|{dist}|n={n}|m={m}|rep={rep}"
    rows = [_row("A", iid, dist, inst, ratio, rep, exact, opt, proven,
                 extra=f"nodes={exact.meta['nodes']}")]
    for a in algorithms:
        rows.append(_row("A", iid, dist, inst, ratio, rep, run_algorithm(a, inst), opt, proven))
    return rows


def tasks_A(smoke=False):
    if smoke:
        s = C.SMOKE
        return [(m, r, d, rep, C.A_ALGORITHMS, 1.0) for m in s["machines"] for r in s["jobs_per_machine"]
                for d in s["distributions"] for rep in range(s["replications"])]
    return [(m, r, d, rep, C.A_ALGORITHMS, C.A_EXACT_TIME_LIMIT_S) for m in C.A_MACHINES
            for r in C.A_JOBS_PER_MACHINE for d in C.A_DISTRIBUTIONS for rep in range(C.A_REPLICATIONS)]


# ----------------------------------------------------------------------------
# Experiment B: GA and hybrid GA (several seeds per instance)
# ----------------------------------------------------------------------------
def _task_B(args):
    m, ratio, dist, rep, seeds, settings = args
    n = max(1, round(ratio * m))
    inst = random_instance(n, m, dist, instance_seed(C.MASTER_SEED, n, m, dist, rep))
    exact = branch_and_bound(inst, time_limit=C.A_EXACT_TIME_LIMIT_S)
    opt, proven = exact.makespan, exact.meta["optimal"]
    iid = f"B|{dist}|n={n}|m={m}|rep={rep}"
    rows = [_row("B", iid, dist, inst, ratio, rep, lpt(inst), opt, proven)]
    for s in seeds:
        for a in ("GA", "Hybrid GA"):
            sched = run_algorithm(a, inst, seed=s, **settings)
            hist = sched.meta["history"]
            extra = f"generations_run={sched.meta['generations_run']};history={'/'.join(str(h) for h in hist)}"
            rows.append(_row("B", iid, dist, inst, ratio, rep, sched, opt, proven, run_seed=s, extra=extra))
    return rows


def tasks_B(smoke=False):
    if smoke:
        s = C.SMOKE
        settings = dict(C.GA_SETTINGS, generations=s["ga_generations"])
        return [(m, r, d, rep, list(range(s["ga_seeds"])), settings) for m in s["machines"]
                for r in s["jobs_per_machine"] for d in s["distributions"] for rep in range(2)]
    return [(m, r, d, rep, list(range(C.GA_SEEDS)), C.GA_SETTINGS) for m in C.B_MACHINES
            for r in C.B_JOBS_PER_MACHINE for d in C.B_DISTRIBUTIONS for rep in range(C.B_REPLICATIONS)]


# ----------------------------------------------------------------------------
# Experiment C: tight instances
# ----------------------------------------------------------------------------
def _task_C(m):
    rows = []
    for family, inst in (("LS-tight", graham_ls_tight(m)), ("LPT-tight", graham_lpt_tight(m))):
        exact = branch_and_bound(inst, time_limit=30.0)
        opt, proven = exact.makespan, exact.meta["optimal"]
        iid = f"C|{family}|m={m}"
        for a in C.A_ALGORITHMS:
            rows.append(_row("C", iid, family, inst, inst.n / m, 0, run_algorithm(a, inst), opt, proven))
        rows.append(_row("C", iid, family, inst, inst.n / m, 0, exact, opt, proven))
    return rows


def tasks_C(smoke=False):
    return [2, 3, 4] if smoke else C.C_MACHINES


# ----------------------------------------------------------------------------
# Experiment D: same jobs, many orders
# ----------------------------------------------------------------------------
def _task_D(args):
    n, m, dist, orders = args
    inst = random_instance(n, m, dist, instance_seed(C.MASTER_SEED, n, m, dist, "D"))
    exact = branch_and_bound(inst, time_limit=10.0)
    opt, proven = exact.makespan, exact.meta["optimal"]
    iid = f"D|{dist}|n={n}|m={m}"
    rows = [_row("D", iid, dist, inst, n / m, 0, s, opt, proven) for s in (lpt(inst), spt(inst), exact)]
    rng = random.Random(f"{C.MASTER_SEED}|D|{n}|{m}|{dist}")
    for r in range(orders):
        order = list(range(n))
        rng.shuffle(order)
        t0 = time.perf_counter()
        a, seq = list_schedule(inst.p, m, order)
        sched = Schedule(inst, a, "LS-random-order", time.perf_counter() - t0, {}, seq)
        rows.append(_row("D", iid, dist, inst, n / m, r, sched, opt, proven, run_seed=r))
    return rows


def tasks_D(smoke=False):
    if smoke:
        return [(30, 5, "U(1,100)", 20)]
    return [(n, m, d, C.D_RANDOM_ORDERS) for n, m, d in C.D_INSTANCES]


EXPERIMENTS = {"A": (tasks_A, _task_A), "B": (tasks_B, _task_B), "C": (tasks_C, _task_C), "D": (tasks_D, _task_D)}


def run(exp: str, smoke: bool, workers: int, out_dir: Path) -> Path:
    make_tasks, worker = EXPERIMENTS[exp]
    tasks = make_tasks(smoke)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"exp{exp}{'_smoke' if smoke else ''}.csv"
    t0 = time.perf_counter()
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        if workers > 1:
            with Pool(workers) as pool:
                for rows in pool.imap(worker, tasks, chunksize=1):
                    w.writerows(rows)
        else:
            for t in tasks:
                w.writerows(worker(t))
    print(f"experiment {exp}: {len(tasks)} tasks in {time.perf_counter() - t0:.1f} s -> {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["A", "B", "C", "D"], choices=list(EXPERIMENTS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1)))
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.txt").write_text(
        f"python={platform.python_version()}\nplatform={platform.platform()}\n"
        f"processor={platform.processor()}\ncpus={os.cpu_count()}\nmaster_seed={C.MASTER_SEED}\n")
    for e in args.exp:
        run(e, args.smoke, args.workers, out)


if __name__ == "__main__":
    main()
