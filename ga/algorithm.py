# GeneticAlgorithm: the main GA loop.
# Python port of include/ga/GeneticAlgorithm.h.
#
# It only talks to the operator interfaces, so any problem can use it by giving:
#   - a Representation      (how genes look)
#   - a fitness function    fitness(chromosome) -> number
#   - (optional) a feasibility check   feasible(chromosome) -> True/False
#   - (optional) a repair function     repair(chromosome) fixes it in place
#
# Loop:
#   1. random population, evaluate everyone
#   2. repeat for each generation:
#        select 2 parents -> crossover (crossover_rate) -> mutate (mutation_rate)
#        -> evaluate children -> replacement builds the next population
#   3. return the best chromosome ever seen

import math
import random

from .config import GAConfig
from .population import Population
from .chromosome import is_better


class GAResult:
    def __init__(self):
        self.best = None
        self.best_history = []      # best fitness so far, per generation (0 = start)
        self.avg_history = []       # average fitness of the population, per generation
        self.generations_run = 0
        self.evaluations = 0


class GeneticAlgorithm:
    def __init__(self, representation, fitness, feasible=None, config=None):
        if fitness is None:
            raise ValueError("a fitness function is required")
        self.rep = representation
        self.fitness_fn = fitness
        self.feasible_fn = feasible
        self.config = config or GAConfig()
        self.selection = self.crossover = self.mutation = self.replacement = None
        self.repair_fn = None
        self.callback = None
        self.evaluations = 0

    # setters return self so they can be chained: ga.set_selection(...).set_crossover(...)
    def set_selection(self, s):
        self.selection = s
        return self

    def set_crossover(self, c):
        self.crossover = c
        return self

    def set_mutation(self, m):
        self.mutation = m
        return self

    def set_replacement(self, r):
        self.replacement = r
        return self

    def set_repair(self, repair):
        """Called on an infeasible chromosome before the penalty is applied."""
        self.repair_fn = repair
        return self

    def set_generation_callback(self, callback):
        """callback(generation, population, best) after every generation."""
        self.callback = callback
        return self

    def run(self):
        cfg = self.config
        cfg.validate()
        if None in (self.selection, self.crossover, self.mutation, self.replacement):
            raise RuntimeError("set selection, crossover, mutation and replacement first")

        rng = random.Random(cfg.seed)
        self.evaluations = 0
        result = GAResult()

        pop = Population()
        for _ in range(cfg.population_size):
            c = self.rep.random(rng)
            self.evaluate(c)
            pop.add(c)

        best = pop.best(cfg.maximize).copy()
        self.record(result, pop, best)
        if self.callback:
            self.callback(0, pop, best)

        stagnant = 0
        n_offspring = cfg.effective_offspring()
        for g in range(1, cfg.generations + 1):
            offspring = Population()
            while len(offspring) < n_offspring:
                p1 = pop[self.selection.select(pop, cfg.maximize, rng)]
                p2 = pop[self.selection.select(pop, cfg.maximize, rng)]
                if rng.random() < cfg.crossover_rate:
                    a, b = self.crossover.cross(p1, p2, self.rep, rng)
                else:
                    a, b = p1.copy(), p2.copy()
                for child in (a, b):
                    if len(offspring) >= n_offspring:
                        break
                    if rng.random() < cfg.mutation_rate:
                        self.mutation.mutate(child, self.rep, rng)
                        child.invalidate()
                    self.evaluate(child)     # skipped if the genes did not change
                    offspring.add(child)

            pop = self.replacement.replace(pop, offspring, cfg.population_size, cfg.maximize, rng)

            gen_best = pop.best(cfg.maximize)
            if is_better(gen_best, best, cfg.maximize):
                best, stagnant = gen_best.copy(), 0
            else:
                stagnant += 1

            self.record(result, pop, best)
            result.generations_run = g
            if self.callback:
                self.callback(g, pop, best)
            if cfg.verbose and g % cfg.log_every == 0:
                print(f"gen {g:3d}  best={best.fitness:.4f}  avg={pop.average_fitness():.4f}")
            if cfg.stagnation_limit and stagnant >= cfg.stagnation_limit:
                break

        result.best = best
        result.evaluations = self.evaluations
        return result

    def evaluate(self, c):
        """Infeasible solutions get a penalty, so they sink to the bottom."""
        if c.evaluated:
            return
        ok = self.feasible_fn is None or self.feasible_fn(c)
        if not ok and self.repair_fn:
            self.repair_fn(c)
            ok = self.feasible_fn(c)
        raw = self.fitness_fn(c)
        if not math.isfinite(raw):
            raise ValueError("fitness function returned a non-finite value")
        if not ok:
            raw = raw - self.config.infeasible_penalty if self.config.maximize \
                else raw + self.config.infeasible_penalty
        c.set_evaluation(raw, ok)
        self.evaluations += 1

    @staticmethod
    def record(result, pop, best):
        result.best_history.append(best.fitness)
        result.avg_history.append(pop.average_fitness())
