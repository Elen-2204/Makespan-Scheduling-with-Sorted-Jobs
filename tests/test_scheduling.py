"""Test suite for the scheduling engine.

Run from the project root:  python -m pytest -q
The randomized tests use fixed seeds, so they are deterministic.
"""
import random

import pytest

from scheduling import (ALGORITHMS, GAConfig, Instance, Schedule, bound_ls, bound_lpt, bound_lpt_k,
                        bound_multifit, branch_and_bound, brute_force, critical_machine_job_count,
                        evaluate, ga, genetic_algorithm, graham_ls_tight, graham_lpt_tight, hybrid_ga,
                        list_schedule, local_search, lower_bound, lower_bound_components, lpt, ls,
                        machine_loads, multifit, random_instance, run_algorithm, spt)

EPS = 1e-9


def small_random_instances(count, seed, n_range=(1, 8), m_range=(1, 4), pmax=30, floats=False):
    rng = random.Random(seed)
    for _ in range(count):
        n = rng.randint(*n_range)
        m = rng.randint(*m_range)
        if floats:
            p = tuple(round(rng.uniform(0.5, pmax), 3) for _ in range(n))
        else:
            p = tuple(rng.randint(1, pmax) for _ in range(n))
        yield Instance(p, m)


# A fixed pool of small instances with their brute-force optimum (computed once).
POOL = [(inst, brute_force(inst).makespan) for inst in small_random_instances(150, seed=1)]
POOL_FLOAT = [(inst, brute_force(inst).makespan) for inst in small_random_instances(40, seed=2, floats=True)]


# ----------------------------------------------------------------------------
# Core model
# ----------------------------------------------------------------------------
class TestCore:
    def test_instance_validation(self):
        with pytest.raises(ValueError):
            Instance((1, 2), 0)
        with pytest.raises(ValueError):
            Instance((1, -2), 2)
        with pytest.raises(ValueError):
            Instance((1, 0), 2)
        with pytest.raises(TypeError):
            Instance((1, "a"), 2)
        with pytest.raises(TypeError):
            Instance((1, True), 2)
        with pytest.raises(ValueError):
            Instance((1, float("inf")), 2)

    def test_schedule_validation(self):
        inst = Instance((3, 2, 1), 2)
        with pytest.raises(ValueError):
            Schedule(inst, [0, 1], "x")          # wrong length
        with pytest.raises(ValueError):
            Schedule(inst, [0, 1, 2], "x")       # machine 2 does not exist
        s = Schedule(inst, [0, 1, 1], "x")
        assert s.loads == [3, 3] and s.makespan == 3

    def test_loads_and_gantt(self):
        inst = Instance((4, 3, 2), 2)
        s = Schedule(inst, [0, 1, 1], "x")
        assert machine_loads(inst.p, s.assignment, 2) == [4, 5]
        rows = s.gantt()
        assert {(r["machine"], r["job"], r["start"], r["end"]) for r in rows} == {(0, 0, 0, 4), (1, 1, 0, 3), (1, 2, 3, 5)}

    def test_lower_bound_components(self):
        inst = Instance((5, 5, 4, 4, 3, 3, 3), 3)
        c = lower_bound_components(inst)
        # k=2: among the 7 longest jobs some machine gets 3; cheapest 3 of them = 3+3+3
        assert c == {"avg": 9, "pmax": 5, "pair": 4 + 4, "pigeonhole_k": 9}
        assert lower_bound(inst) == 9

    def test_lower_bound_integer_ceiling(self):
        assert lower_bound(Instance((1, 1, 1), 2)) == 2  # P/m = 1.5 -> 2

    @pytest.mark.parametrize("inst,opt", POOL + POOL_FLOAT)
    def test_lower_bound_never_exceeds_opt(self, inst, opt):
        assert lower_bound(inst) <= opt + EPS

    def test_evaluate_metrics(self):
        inst = Instance((5, 5, 4, 4, 3, 3, 3), 3)
        ev = evaluate(lpt(inst), opt=9)
        assert ev["makespan"] == 11 and ev["ratio_opt"] == pytest.approx(11 / 9)
        assert ev["imbalance"] == pytest.approx(11 / 9) and ev["utilization"] == pytest.approx(27 / 33)
        assert ev["idle"] == 33 - 27 and ev["certified_optimal"] is False

    def test_bounds_formulas(self):
        assert bound_ls(3) == pytest.approx(5 / 3)
        assert bound_lpt(3) == pytest.approx(11 / 9)
        assert bound_lpt_k(3, 3) == pytest.approx(bound_lpt(3))  # k = 3 gives Graham's bound
        assert bound_multifit(10) == pytest.approx(13 / 11 + 1 / 1024)


# ----------------------------------------------------------------------------
# Greedy heuristics
# ----------------------------------------------------------------------------
class TestGreedy:
    def test_list_schedule_picks_least_loaded(self):
        a, seq = list_schedule((3, 1, 1, 2), 2, [0, 1, 2, 3])
        # job0->M0 (3), job1->M1 (1), job2->M1 (2), job3->M1 (4)
        assert a == [0, 1, 1, 1] and seq == [[0], [1, 2, 3]]

    def test_orders(self):
        inst = Instance((2, 5, 1, 5), 2)
        assert lpt(inst).sequence == [[1, 0], [3, 2]]  # 5,5 first, then 2 and 1
        assert spt(inst).sequence == [[2, 1], [0, 3]]  # 1,2 first, then 5 and 5
        assert spt(inst).loads == [6, 7] and lpt(inst).loads == [7, 6]

    @pytest.mark.parametrize("m", range(2, 9))
    def test_graham_ls_tight_instance(self, m):
        inst = graham_ls_tight(m)
        assert ls(inst).makespan == 2 * m - 1
        assert brute_force_or_bnb(inst) == m
        assert ls(inst).makespan / m == pytest.approx(bound_ls(m))   # bound reached exactly
        assert lpt(inst).makespan == m                                 # sorting fixes it

    @pytest.mark.parametrize("m", range(2, 9))
    def test_graham_lpt_tight_instance(self, m):
        inst = graham_lpt_tight(m)
        assert inst.n == 2 * m + 1
        assert lpt(inst).makespan == 4 * m - 1
        opt = brute_force_or_bnb(inst)
        assert opt == 3 * m
        assert lpt(inst).makespan / opt == pytest.approx(bound_lpt(m))  # bound reached exactly

    @pytest.mark.parametrize("inst,opt", POOL + POOL_FLOAT)
    def test_proven_guarantees_hold(self, inst, opt):
        m = inst.m
        for algo, bound in ((ls, bound_ls(m)), (spt, bound_ls(m)), (lpt, bound_lpt(m)),
                            (multifit, bound_multifit(10))):
            c = algo(inst).makespan
            assert opt - EPS <= c <= bound * opt + EPS, (algo.__name__, inst, c, opt)

    @pytest.mark.parametrize("inst,opt", POOL)
    def test_lpt_coffman_sethi_bound(self, inst, opt):
        s = lpt(inst)
        k = critical_machine_job_count(s)
        assert s.makespan <= bound_lpt_k(inst.m, k) * opt + EPS

    @pytest.mark.parametrize("inst,opt", POOL)
    def test_lpt_optimal_when_smallest_job_large(self, inst, opt):
        # Lemma used in Graham's proof: if p_min > OPT/3, LPT is optimal.
        if min(inst.p) > opt / 3:
            assert lpt(inst).makespan == opt

    def test_lpt_optimal_when_n_le_m(self):
        inst = Instance((7, 3, 9), 5)
        assert lpt(inst).makespan == 9 and lpt(inst).sequence[3:] == [[], []]

    def test_edge_cases(self):
        for algo in (ls, spt, lpt, multifit):
            assert algo(Instance((), 3)).makespan == 0                    # no jobs
            assert algo(Instance((4,), 3)).makespan == 4                  # one job
            assert algo(Instance((2, 3, 4), 1)).makespan == 9             # one machine
            assert algo(Instance((5,) * 6, 3)).makespan == 10             # identical jobs
        floats = Instance((1.5, 2.5, 1.0), 2)                                 # float times, OPT = 2.5
        assert lpt(floats).makespan == ls(floats).makespan == multifit(floats).makespan == pytest.approx(2.5)
        assert spt(floats).makespan == pytest.approx(3.5)                     # 1.0, 1.5 then 2.5 on top

    def test_multifit_records_capacity(self):
        inst = random_instance(40, 6, "U(1,100)", seed=3)
        s = multifit(inst, k=10)
        assert s.makespan <= s.meta["final_capacity"] + 1e-9


def brute_force_or_bnb(inst):
    if inst.n <= 9:
        return brute_force(inst).makespan
    s = branch_and_bound(inst, time_limit=30)
    assert s.meta["optimal"]
    return s.makespan


# ----------------------------------------------------------------------------
# Exact branch-and-bound
# ----------------------------------------------------------------------------
class TestExact:
    @pytest.mark.parametrize("inst,opt", POOL + POOL_FLOAT)
    def test_bnb_matches_brute_force(self, inst, opt):
        s = branch_and_bound(inst, time_limit=10)
        assert s.meta["optimal"]
        assert s.makespan == pytest.approx(opt)

    def test_bnb_on_medium_instances_is_consistent(self):
        # optimal result must be >= LB and <= every heuristic
        for seed in range(20):
            inst = random_instance(18, 4, "U(1,100)", seed=f"bnb-{seed}")
            s = branch_and_bound(inst, time_limit=10)
            assert s.meta["optimal"]
            assert lower_bound(inst) <= s.makespan <= min(lpt(inst).makespan, multifit(inst).makespan)

    def test_bnb_time_limit_returns_valid_schedule(self):
        inst = random_instance(60, 20, "U(1,1000)", seed="hard")
        s = branch_and_bound(inst, time_limit=0.05)
        assert s.makespan <= lpt(inst).makespan             # never worse than its incumbent
        if not s.meta["optimal"]:
            assert s.meta["timed_out"]

    def test_bnb_edge_cases(self):
        assert branch_and_bound(Instance((), 2)).makespan == 0
        assert branch_and_bound(Instance((3,), 4)).makespan == 3


# ----------------------------------------------------------------------------
# Genetic algorithms
# ----------------------------------------------------------------------------
class TestGA:
    INST = random_instance(30, 5, "U(1,100)", seed="ga-test")

    def test_deterministic_given_seed(self):
        a = ga(self.INST, seed=7, generations=40)
        b = ga(self.INST, seed=7, generations=40)
        assert a.assignment == b.assignment and a.meta["history"] == b.meta["history"]

    def test_history_is_monotone_and_ends_at_result(self):
        for algo in (ga, hybrid_ga):
            s = algo(self.INST, seed=1, generations=60, stop_at_lower_bound=False)
            h = s.meta["history"]
            assert all(h[i + 1] <= h[i] for i in range(len(h) - 1))   # elitism
            assert h[-1] == s.makespan
            assert len(h) == s.meta["generations_run"] + 1

    @pytest.mark.parametrize("inst,opt", POOL[:60])
    def test_hybrid_never_worse_than_lpt(self, inst, opt):
        s = hybrid_ga(inst, seed=0, generations=20, pop_size=20)
        assert opt - EPS <= s.makespan <= lpt(inst).makespan + EPS

    @pytest.mark.parametrize("inst,opt", POOL[:60])
    def test_ga_valid_and_at_least_opt(self, inst, opt):
        s = ga(inst, seed=0, generations=20, pop_size=20)
        assert s.makespan >= opt - EPS

    def test_local_search_never_worsens(self):
        rng = random.Random(5)
        for _ in range(50):
            inst = random_instance(25, 4, "U(1,100)", seed=rng.random())
            chrom = [rng.randrange(4) for _ in range(inst.n)]
            before = max(machine_loads(inst.p, chrom, 4))
            new_chrom, loads = local_search(inst.p, list(chrom), machine_loads(inst.p, chrom, 4), 4)
            assert loads == machine_loads(inst.p, new_chrom, 4)        # bookkeeping is right
            assert max(loads) <= before

    def test_stops_at_lower_bound(self):
        inst = Instance((5, 5, 4, 4, 3, 3, 3), 3)
        s = hybrid_ga(inst, seed=0)
        assert s.makespan == 9 and s.meta["stopped_at_lower_bound"]

    def test_stall_and_time_limit(self):
        s = genetic_algorithm(self.INST, GAConfig(generations=1000, stall_generations=5,
                                                  stop_at_lower_bound=False, seed=3))
        assert s.meta["generations_run"] < 1000
        s = genetic_algorithm(self.INST, GAConfig(generations=10**6, time_limit=0.2, stop_at_lower_bound=False))
        assert s.runtime_s < 2.0


# ----------------------------------------------------------------------------
# Registry and instances
# ----------------------------------------------------------------------------
def test_registry_runs_every_algorithm():
    inst = random_instance(12, 3, "U(1,100)", seed="reg")
    opt = brute_force_or_bnb(inst)
    for name, info in ALGORITHMS.items():
        s = run_algorithm(name, inst)
        assert s.makespan >= opt - EPS
        g = info.guarantee(inst.m)
        if g is not None:
            assert s.makespan <= g * opt + EPS, name


def test_instances_reproducible_and_in_range():
    a = random_instance(50, 5, "U(50,100)", seed="x")
    b = random_instance(50, 5, "U(50,100)", seed="x")
    assert a.p == b.p and all(50 <= x <= 100 for x in a.p)
    assert random_instance(50, 5, "U(50,100)", seed="y").p != a.p
    assert all(x >= 1 for x in random_instance(500, 5, "Exp(50)", seed=1).p)
    with pytest.raises(ValueError):
        random_instance(5, 2, "Normal", seed=0)
