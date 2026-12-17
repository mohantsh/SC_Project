# Mutation: change a chromosome in place.
# The GA decides WHETHER to mutate (config.mutation_rate); the operator decides HOW.
#
# Swap, Insertion and Inversion are ports of src/mutation/*.cpp (made for the
# CVRP permutations in Assignment 1). RandomResetMutation is new for the project:
# our chromosome holds hyperparameter choices, where moving genes around makes
# no sense, so instead we give a gene a new random value inside its bounds.


class Mutation:
    def mutate(self, c, rep, rng):
        raise NotImplementedError


def _two_positions(n, rng):
    i, j = rng.sample(range(n), 2)
    return i, j


class SwapMutation(Mutation):
    """[1 2 3 4 5] -> swap positions 1 and 3 -> [1 4 3 2 5]"""

    def mutate(self, c, rep, rng):
        if len(c) < 2:
            return
        i, j = _two_positions(len(c), rng)
        c.genes[i], c.genes[j] = c.genes[j], c.genes[i]


class InsertionMutation(Mutation):
    """[1 2 3 4 5] -> take the gene at 1, put it at 3 -> [1 3 4 2 5]"""

    def mutate(self, c, rep, rng):
        if len(c) < 2:
            return
        i, j = _two_positions(len(c), rng)
        gene = c.genes.pop(i)
        c.genes.insert(j, gene)


class InversionMutation(Mutation):
    """[1 2 3 4 5] -> reverse positions 1..3 -> [1 4 3 2 5]"""

    def mutate(self, c, rep, rng):
        if len(c) < 2:
            return
        i, j = sorted(_two_positions(len(c), rng))
        c.genes[i:j + 1] = reversed(c.genes[i:j + 1])


class RandomResetMutation(Mutation):
    """Each gene, with probability gene_rate, gets a new random value in its bounds.
    At least one gene always changes. For binary genes this is a bit flip.
    Example: activation gene 0 (relu) -> 2 (tanh)."""

    def __init__(self, gene_rate=None):
        self.gene_rate = gene_rate          # None = 1 / length

    def mutate(self, c, rep, rng):
        rate = self.gene_rate if self.gene_rate is not None else 1.0 / len(c)
        positions = [i for i in range(len(c)) if rng.random() < rate]
        if not positions:
            positions = [rng.randrange(len(c))]
        for i in positions:
            if rep.lower(i) == rep.upper(i):
                continue                     # only one possible value
            old = c.genes[i]
            while c.genes[i] == old:         # make sure it really changes
                c.genes[i] = rep.random_gene(i, rng)
