"""Experimental protocol (fixed before any results are looked at).

All randomness is derived from MASTER_SEED:
  instance seed  = "MASTER_SEED|n=..|m=..|dist|rep=r"   (see scheduling.instances.instance_seed)
  GA run seed    = integers 0..GA_SEEDS-1, the same list for every instance
so re-running a script reproduces every number in the report.
"""

MASTER_SEED = 2026

# --- Experiment A: greedy heuristics vs exact optimum (answers RQ1, RQ2, RQ3)
A_MACHINES = [2, 3, 5, 10]
A_JOBS_PER_MACHINE = [2, 2.5, 3, 5, 10, 20]   # n = round(ratio * m)
A_DISTRIBUTIONS = ["U(1,100)", "U(50,100)", "U(1,1000)", "Exp(50)"]
A_REPLICATIONS = 30
A_ALGORITHMS = ["LS", "SPT", "LPT", "MULTIFIT"]
A_EXACT_TIME_LIMIT_S = 2.0   # B&B per instance; unfinished runs are reported as "not proven"

# --- Experiment B: metaheuristics (answers RQ4); smaller grid because GA runs are costly
B_MACHINES = [3, 10]
B_JOBS_PER_MACHINE = [2.5, 5]
B_DISTRIBUTIONS = ["U(1,100)"]
B_REPLICATIONS = 10
GA_SEEDS = 10
GA_SETTINGS = dict(pop_size=50, generations=200, crossover_rate=0.9, tournament=3, elite=2)

# --- Experiment C: worst-case (tight) instance families
C_MACHINES = list(range(2, 11))

# --- Experiment D: effect of job order (same jobs, many random orders)
D_INSTANCES = [(30, 5, "U(1,100)"), (25, 10, "U(1,100)"), (100, 10, "Exp(50)")]
D_RANDOM_ORDERS = 200

# --- Smoke test (to check the pipeline end to end in seconds)
SMOKE = dict(machines=[3, 5], jobs_per_machine=[2.5, 5], distributions=["U(1,100)"], replications=3,
             ga_seeds=2, ga_generations=50)
