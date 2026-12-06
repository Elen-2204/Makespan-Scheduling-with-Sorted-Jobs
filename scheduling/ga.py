"""Genetic Algorithm (GA) and hybrid GA (memetic algorithm) for P || Cmax.

Design (agreed in Stage 1, section 7.2):

  encoding    chromosome = assignment vector, gene j = machine of job j
              (every schedule is representable)
  fitness     key = (Cmax, sum of squared loads); Cmax is the objective, the
              second term breaks ties between schedules with equal Cmax and
              rewards better-balanced ones, which gives the search a gradient
              on the large plateaus of equal makespan
  selection   tournament of size `tournament`
  crossover   uniform (each gene from either parent with prob. 1/2)
  mutation    each gene moved to a random machine with prob. mutation_rate
              (default 1/n: one job moved per child on average)
  elitism     the `elite` best individuals are copied unchanged, so the best
              makespan can never get worse from one generation to the next

Variants:
  GA          random initial population, no local search (pure evolutionary search)
  Hybrid GA   initial population contains the LPT schedule (seeding) and every
              child is improved by a local search (move / swap between the most
              loaded machine and the others). With elitism the result is never
              worse than LPT, so it inherits LPT's 4/3 - 1/(3m) guarantee.

Everything is driven by one `random.Random(seed)`: same seed -> same run.
"""
from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass

from .core import Instance, Schedule, lower_bound
from .heuristics import list_schedule, lpt_order


@dataclass
class GAConfig:
    pop_size: int = 50
    generations: int = 200
    crossover_rate: float = 0.9
    mutation_rate: float | None = None  # None -> 1/n
    tournament: int = 3
    elite: int = 2
    seed_lpt: bool = False      # put the LPT schedule in the initial population
    local_search: bool = False  # improve every child with local search
    ls_max_moves: int = 200     # cap on improving moves per local search call
    stall_generations: int | None = None  # stop early after this many generations w/o improvement
    time_limit: float | None = None
    stop_at_lower_bound: bool = True  # stop when Cmax == LB (schedule is then provably optimal)
    seed: int = 0


def _loads(p, chrom, m):
    loads = [0] * m
    for j, i in enumerate(chrom):
        loads[i] += p[j]
    return loads


def _key(loads):
    return (max(loads), sum(L * L for L in loads))


def local_search(p, chrom, loads, m, max_moves=200):
    """Improve a schedule in place by moves and swaps out of the most-loaded machine.

    A move (job a from critical machine c to machine i) or swap (job a on c with
    job b on i, p_a > p_b) is accepted only if both resulting loads are strictly
    below L_c. Every accepted step lowers the sorted load vector
    lexicographically, so the procedure always terminates.
    """
    jobs_on = [[] for _ in range(m)]
    for j, i in enumerate(chrom):
        jobs_on[i].append(j)
    for _ in range(max_moves):
        c = max(range(m), key=loads.__getitem__)
        lc = loads[c]
        best = None  # (new max of the two machines, kind, a, b, i)
        for a in jobs_on[c]:
            pa = p[a]
            for i in range(m):
                if i == c:
                    continue
                li = loads[i]
                # move a -> i
                new = max(lc - pa, li + pa)
                if new < lc and (best is None or new < best[0]):
                    best = (new, "move", a, None, i)
                # swap a <-> b (only useful if p_a > p_b)
                for b in jobs_on[i]:
                    pb = p[b]
                    if pb >= pa:
                        continue
                    new = max(lc - pa + pb, li - pb + pa)
                    if new < lc and (best is None or new < best[0]):
                        best = (new, "swap", a, b, i)
        if best is None:
            break
        _, kind, a, b, i = best
        jobs_on[c].remove(a)
        jobs_on[i].append(a)
        chrom[a] = i
        loads[c] -= p[a]
        loads[i] += p[a]
        if kind == "swap":
            jobs_on[i].remove(b)
            jobs_on[c].append(b)
            chrom[b] = c
            loads[i] -= p[b]
            loads[c] += p[b]
    return chrom, loads


def genetic_algorithm(instance: Instance, config: GAConfig | None = None, name: str | None = None) -> Schedule:
    cfg = config or GAConfig()
    t0 = time.perf_counter()
    rng = random.Random(cfg.seed)
    p, m, n = instance.p, instance.m, instance.n
    label = name or ("Hybrid GA" if (cfg.seed_lpt or cfg.local_search) else "GA")
    if n == 0:
        return Schedule(instance, [], label, 0.0, {"config": asdict(cfg), "history": []})
    mut = cfg.mutation_rate if cfg.mutation_rate is not None else 1.0 / n
    evaluations = 0

    def make(chrom):
        nonlocal evaluations
        loads = _loads(p, chrom, m)
        if cfg.local_search:
            chrom, loads = local_search(p, chrom, loads, m, cfg.ls_max_moves)
        evaluations += 1
        return (_key(loads), chrom)

    # ---- initial population
    population = []
    if cfg.seed_lpt:
        a, _ = list_schedule(p, m, lpt_order(p))
        population.append(make(a))
    while len(population) < cfg.pop_size:
        population.append(make([rng.randrange(m) for _ in range(n)]))
    population.sort(key=lambda ind: ind[0])

    history_best = [population[0][0][0]]
    history_mean = [sum(ind[0][0] for ind in population) / len(population)]
    best = population[0]
    stall = 0
    generations_run = 0
    lb = lower_bound(instance)
    stopped_at_lb = cfg.stop_at_lower_bound and best[0][0] <= lb

    def tournament():
        return min(rng.sample(population, min(cfg.tournament, len(population))), key=lambda ind: ind[0])

    for _gen in range(cfg.generations):
        if stopped_at_lb:
            break
        if cfg.time_limit is not None and time.perf_counter() - t0 > cfg.time_limit:
            break
        new_pop = population[: cfg.elite]  # elitism
        while len(new_pop) < cfg.pop_size:
            p1, p2 = tournament()[1], tournament()[1]
            if rng.random() < cfg.crossover_rate:
                child = [p1[j] if rng.random() < 0.5 else p2[j] for j in range(n)]
            else:
                child = list(p1)
            for j in range(n):
                if rng.random() < mut:
                    child[j] = rng.randrange(m)
            new_pop.append(make(child))
        new_pop.sort(key=lambda ind: ind[0])
        population = new_pop
        generations_run += 1
        if population[0][0] < best[0]:
            best, stall = population[0], 0
        else:
            stall += 1
        history_best.append(best[0][0])
        history_mean.append(sum(ind[0][0] for ind in population) / len(population))
        if cfg.stop_at_lower_bound and best[0][0] <= lb:
            stopped_at_lb = True
            break
        if cfg.stall_generations is not None and stall >= cfg.stall_generations:
            break

    dt = time.perf_counter() - t0
    meta = {
        "config": asdict(cfg),
        "history": history_best,        # best makespan after each generation (index 0 = initial pop)
        "history_mean": history_mean,   # mean makespan of the population
        "generations_run": generations_run,
        "evaluations": evaluations,
        "stopped_at_lower_bound": stopped_at_lb,
    }
    return Schedule(instance, list(best[1]), label, dt, meta)


def ga(instance: Instance, seed: int = 0, **kwargs) -> Schedule:
    """Plain GA: random initial population, no local search."""
    return genetic_algorithm(instance, GAConfig(seed=seed, **kwargs), "GA")


def hybrid_ga(instance: Instance, seed: int = 0, **kwargs) -> Schedule:
    """Hybrid GA: LPT seeding + local search on every child."""
    kwargs.setdefault("seed_lpt", True)
    kwargs.setdefault("local_search", True)
    return genetic_algorithm(instance, GAConfig(seed=seed, **kwargs), "Hybrid GA")
