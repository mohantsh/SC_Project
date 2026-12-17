# Crossover: two parents -> two children.
# Python port of include/crossover/*.h and src/crossover/OrderCrossover.cpp.

from .chromosome import Chromosome


class Crossover:
    def cross(self, p1, p2, rep, rng):
        raise NotImplementedError


class MultiPointCrossover(Crossover):
    """Cut both parents at n random points and swap every other piece.
    Example with cuts at 2 and 4:
        p1 = [a a | a a | a a]      c1 = [a a b b a a]
        p2 = [b b | b b | b b]  ->  c2 = [b b a a b b]
    For binary, integer and float genes (not permutations)."""

    def __init__(self, points=2):
        if points < 1:
            raise ValueError("number of points must be >= 1")
        self.points = points

    def cross(self, p1, p2, rep, rng):
        if rep.is_permutation():
            raise ValueError("MultiPointCrossover breaks permutations, use OrderCrossover")
        n = len(p1)
        if n < 2:
            return Chromosome(p1.genes), Chromosome(p2.genes)
        cuts = rng.sample(range(1, n), min(self.points, n - 1))
        return self.cross_at(p1, p2, cuts)

    @staticmethod
    def cross_at(p1, p2, cuts):
        if len(p1) != len(p2):
            raise ValueError("parents differ in length")
        c1, c2 = list(p1.genes), list(p2.genes)
        swapped = False
        cuts = set(cuts)
        for i in range(len(p1)):
            if i in cuts:
                swapped = not swapped
            if swapped:
                c1[i], c2[i] = p2.genes[i], p1.genes[i]
        return Chromosome(c1), Chromosome(c2)


class OrderCrossover(Crossover):
    """For permutations. Copy a slice from one parent, fill the rest with the
    missing values in the order they appear in the other parent."""

    def cross(self, p1, p2, rep, rng):
        if not rep.is_permutation():
            raise ValueError("OrderCrossover needs a permutation representation")
        n = len(p1)
        l, r = sorted((rng.randrange(n), rng.randrange(n)))
        return self.cross_at(p1, p2, l, r)

    @staticmethod
    def cross_at(p1, p2, l, r):
        return OrderCrossover.make_child(p1, p2, l, r), OrderCrossover.make_child(p2, p1, l, r)

    @staticmethod
    def make_child(keep, fill, l, r):
        n = len(keep)
        child = [None] * n
        child[l:r + 1] = keep.genes[l:r + 1]
        used = set(child[l:r + 1])
        write = (r + 1) % n
        for k in range(n):
            v = fill.genes[(r + 1 + k) % n]
            if v in used:
                continue
            used.add(v)
            child[write] = v
            write = (write + 1) % n
        return Chromosome(child)
