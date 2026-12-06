"""Makespan scheduling with sorted jobs (P || Cmax) - scheduling engine.

Quick use:
    from scheduling import Instance, lpt, evaluate
    s = lpt(Instance((5, 5, 4, 4, 3, 3, 3), 3))
    print(s.makespan, s.loads)
"""
from .core import (Instance, Schedule, bound_ls, bound_lpt, bound_lpt_k, bound_multifit,
                   critical_machine_job_count, evaluate, lower_bound, lower_bound_components,
                   machine_loads)
from .exact import branch_and_bound, brute_force
from .ga import GAConfig, ga, genetic_algorithm, hybrid_ga, local_search
from .heuristics import list_schedule, lpt, lpt_order, ls, ls_random, multifit, spt, spt_order
from .instances import (DISTRIBUTIONS, demo_instances, graham_ls_tight, graham_lpt_tight,
                        instance_seed, random_instance)
from .registry import ALGORITHMS, AlgorithmInfo, run_algorithm

__all__ = [name for name in dir() if not name.startswith("_")]
