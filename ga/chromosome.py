# Chromosome: one candidate solution = a list of genes + its fitness.
# Python port of include/ga/Chromosome.h from our Assignment 1 toolbox.
#
# Example: Chromosome([1, 0, 1, 1])  -> genes of a binary chromosome
#
# `evaluated` tells the GA whether `fitness` is still valid. After a mutation
# changes the genes, the GA calls invalidate() so the fitness is computed again.

import math


class Chromosome:
    def __init__(self, genes):
        self.genes = list(genes)
        self.fitness = math.nan
        self.feasible = True
        self.evaluated = False

    def __len__(self):
        return len(self.genes)

    def set_evaluation(self, fitness, feasible):
        self.fitness = fitness
        self.feasible = feasible
        self.evaluated = True

    def invalidate(self):
        self.evaluated = False

    def copy(self):
        c = Chromosome(self.genes)
        c.fitness, c.feasible, c.evaluated = self.fitness, self.feasible, self.evaluated
        return c

    def __repr__(self):
        return f"Chromosome({self.genes}, fitness={self.fitness:.4f})"


def is_better(a, b, maximize):
    """A feasible solution always beats an infeasible one; otherwise compare fitness."""
    if a.feasible != b.feasible:
        return a.feasible
    return a.fitness > b.fitness if maximize else a.fitness < b.fitness
