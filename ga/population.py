# Population: a list of chromosomes with a few helpers.
# Python port of include/ga/Population.h.

import math
from .chromosome import is_better


class Population:
    def __init__(self, members=None):
        self.members = list(members or [])

    def add(self, c):
        self.members.append(c)

    def __len__(self):
        return len(self.members)

    def __getitem__(self, i):
        return self.members[i]

    def __iter__(self):
        return iter(self.members)

    def best_index(self, maximize):
        best = 0
        for i in range(1, len(self.members)):
            if is_better(self.members[i], self.members[best], maximize):
                best = i
        return best

    def worst_index(self, maximize):
        worst = 0
        for i in range(1, len(self.members)):
            if is_better(self.members[worst], self.members[i], maximize):
                worst = i
        return worst

    def best(self, maximize):
        return self.members[self.best_index(maximize)]

    def average_fitness(self):
        """Mean fitness of the feasible members (NaN if none are feasible)."""
        values = [c.fitness for c in self.members if c.feasible]
        return sum(values) / len(values) if values else math.nan

    def feasible_count(self):
        return sum(1 for c in self.members if c.feasible)

    def sorted_by_fitness(self, maximize):
        """New population, best first. Feasible always comes before infeasible."""
        sign = 1 if maximize else -1
        ordered = sorted(self.members, key=lambda c: (c.feasible, sign * c.fitness), reverse=True)
        return Population(ordered)
