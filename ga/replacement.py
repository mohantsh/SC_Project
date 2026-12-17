# Replacement: build the next generation from parents + offspring.
# Python port of src/replacement/*.cpp.

from .population import Population
from .chromosome import is_better


class Replacement:
    def replace(self, parents, offspring, target_size, maximize, rng):
        raise NotImplementedError


class GenerationalReplacement(Replacement):
    """Offspring replace the parents, except the best `elite_count` parents,
    which are always kept (elitism), so the best solution is never lost."""

    def __init__(self, elite_count=1):
        self.elite_count = elite_count

    def replace(self, parents, offspring, target_size, maximize, rng):
        parents = parents.sorted_by_fitness(maximize)
        offspring = offspring.sorted_by_fitness(maximize)
        elites = min(self.elite_count, target_size, len(parents))

        nxt = Population(parents.members[:elites])
        for child in offspring:
            if len(nxt) >= target_size:
                break
            nxt.add(child)
        for parent in parents.members[elites:]:      # only if there were too few offspring
            if len(nxt) >= target_size:
                break
            nxt.add(parent)
        return nxt


class SteadyStateReplacement(Replacement):
    """Keep the parents; each child replaces the current worst member,
    but only if the child is better."""

    def replace(self, parents, offspring, target_size, maximize, rng):
        nxt = Population(parents.sorted_by_fitness(maximize).members[:target_size])
        i = 0
        while len(nxt) < target_size:
            nxt.add(offspring[i % len(offspring)])
            i += 1
        for child in offspring:
            worst = nxt.worst_index(maximize)
            if is_better(child, nxt[worst], maximize):
                nxt.members[worst] = child
        return nxt
