# Representation: how a solution is encoded (length, gene bounds, random genes).
# Python port of include/ga/Representation.h. Three types:
#
#   BinaryRepresentation(5)                     -> [1, 0, 0, 1, 1]
#   IntegerRepresentation([0, 0], [3, 9])       -> gene 0 in 0..3, gene 1 in 0..9
#   IntegerRepresentation(1, 5, length=5, permutation=True) -> [3, 1, 5, 2, 4]
#   FloatRepresentation(-1.0, 1.0, length=3)    -> [0.25, -0.8, 0.1]
#
# Operators receive the representation so they stay problem-independent
# (for example, a mutation can pick a new gene inside the bounds).

from .chromosome import Chromosome


class Representation:
    name = "base"

    def __init__(self, lo, hi, length=None):
        # lo/hi can be one value for all genes, or one value per gene
        if length is None:
            length = len(lo)
        if length <= 0:
            raise ValueError("length must be > 0")
        self.lo = list(lo) if isinstance(lo, (list, tuple)) else [lo] * length
        self.hi = list(hi) if isinstance(hi, (list, tuple)) else [hi] * length
        if len(self.lo) != length or len(self.hi) != length:
            raise ValueError("bounds must have one value per gene")
        if any(l > h for l, h in zip(self.lo, self.hi)):
            raise ValueError("lower bound > upper bound")

    def length(self):
        return len(self.lo)

    def lower(self, i):
        return self.lo[i]

    def upper(self, i):
        return self.hi[i]

    def is_permutation(self):
        return False

    def random_gene(self, i, rng):
        raise NotImplementedError

    def random(self, rng):
        return Chromosome([self.random_gene(i, rng) for i in range(self.length())])

    def is_valid(self, c):
        """Structure check (length and bounds), not problem feasibility."""
        if len(c) != self.length():
            return False
        return all(self.lo[i] <= g <= self.hi[i] for i, g in enumerate(c.genes))


class BinaryRepresentation(Representation):
    name = "binary"

    def __init__(self, length):
        super().__init__(0, 1, length)

    def random_gene(self, i, rng):
        return rng.randint(0, 1)


class IntegerRepresentation(Representation):
    name = "integer"

    def __init__(self, lo, hi, length=None, permutation=False):
        super().__init__(lo, hi, length)
        self.permutation = permutation
        if permutation and self.hi[0] - self.lo[0] + 1 != self.length():
            raise ValueError("a permutation needs hi - lo + 1 == length")

    def is_permutation(self):
        return self.permutation

    def random_gene(self, i, rng):
        return rng.randint(self.lo[i], self.hi[i])

    def random(self, rng):
        if self.permutation:
            genes = list(range(self.lo[0], self.hi[0] + 1))
            rng.shuffle(genes)
            return Chromosome(genes)
        return super().random(rng)

    def is_valid(self, c):
        if not super().is_valid(c):
            return False
        if self.permutation:
            return sorted(c.genes) == list(range(self.lo[0], self.hi[0] + 1))
        return True


class FloatRepresentation(Representation):
    name = "float"

    def random_gene(self, i, rng):
        return rng.uniform(self.lo[i], self.hi[i])

    def clamp(self, i, value):
        return min(self.hi[i], max(self.lo[i], value))
