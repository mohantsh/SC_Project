# Simple checks for M3 (GA toolbox port + NN integration).
# Run:  python tests/test_m3_ga.py

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
import numpy as np
from ga import *
from neuro_ga import NeuroGAProblem, encode, decode_settings, N_SETTINGS, SEARCH_SPACE


def scored(genes, fitness, feasible=True):
    c = Chromosome(genes)
    c.set_evaluation(fitness, feasible)
    return c


def test_is_better():
    assert is_better(scored([0], 1), scored([0], 0), maximize=True)
    assert is_better(scored([0], 0), scored([0], 1), maximize=False)
    assert is_better(scored([0], 0), scored([0], 9, feasible=False), maximize=True)


def test_representations():
    rng = random.Random(0)
    assert set(BinaryRepresentation(50).random(rng).genes) <= {0, 1}
    rep = IntegerRepresentation([0, 5], [3, 9])
    assert all(rep.is_valid(rep.random(rng)) for _ in range(20))
    perm = IntegerRepresentation(1, 6, length=6, permutation=True)
    assert sorted(perm.random(rng).genes) == [1, 2, 3, 4, 5, 6]


def test_multipoint_crossover():
    c1, c2 = MultiPointCrossover.cross_at(Chromosome("aaaaaa"), Chromosome("bbbbbb"), [2, 4])
    assert "".join(c1.genes) == "aabbaa" and "".join(c2.genes) == "bbaabb"


def test_order_crossover_keeps_permutation():
    p1, p2 = Chromosome([1, 2, 3, 4, 5, 6]), Chromosome([6, 4, 2, 1, 5, 3])
    c1, c2 = OrderCrossover.cross_at(p1, p2, 1, 3)
    assert c1.genes[1:4] == [2, 3, 4]
    assert sorted(c1.genes) == sorted(c2.genes) == [1, 2, 3, 4, 5, 6]


def test_mutations():
    rng = random.Random(1)
    perm = IntegerRepresentation(1, 6, length=6, permutation=True)
    for m in (SwapMutation(), InsertionMutation(), InversionMutation()):
        c = Chromosome([1, 2, 3, 4, 5, 6])
        m.mutate(c, perm, rng)
        assert sorted(c.genes) == [1, 2, 3, 4, 5, 6] and c.genes != [1, 2, 3, 4, 5, 6]

    rep = IntegerRepresentation([0, 0, 0], [2, 3, 1])
    c = Chromosome([0, 0, 0])
    RandomResetMutation().mutate(c, rep, rng)
    assert c.genes != [0, 0, 0] and rep.is_valid(c)


def test_selection_picks_the_best():
    pop = Population([scored([i], i) for i in range(5)])
    assert TournamentSelection(5).select(pop, True, random.Random(0)) == 4
    assert RouletteWheelSelection.spin([0, 0, 1], 0.5) == 2


def test_generational_replacement_keeps_elite():
    parents = Population([scored([1], 10), scored([2], 1)])
    children = Population([scored([3], 2), scored([4], 3)])
    nxt = GenerationalReplacement(1).replace(parents, children, 2, True, None)
    assert [c.fitness for c in nxt] == [10, 3]


def test_ga_solves_onemax():
    ga = GeneticAlgorithm(BinaryRepresentation(20), lambda c: sum(c.genes),
                          config=GAConfig(population_size=30, generations=50, seed=3))
    ga.set_selection(TournamentSelection()).set_crossover(MultiPointCrossover()) \
      .set_mutation(RandomResetMutation()).set_replacement(GenerationalReplacement())
    result = ga.run()
    assert result.best.fitness == 20
    assert result.best_history == sorted(result.best_history)   # best never gets worse


def test_encode_decode_round_trip():
    settings = {"hidden_layers": 2, "neurons_1": 16, "neurons_2": 8, "activation": "tanh",
                "learning_rate": 0.05, "batch_size": 16, "epochs": 50}
    genes = encode(settings, [1, 0, 1])
    assert decode_settings(genes) == settings
    assert genes[N_SETTINGS:] == [1, 0, 1]


def small_problem():
    rng = np.random.RandomState(0)
    X = rng.randn(80, 4)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return NeuroGAProblem(X[:60], y[:60], X[60:], y[60:])


def test_decode_builds_matching_network():
    p = small_problem()
    genes = encode({"hidden_layers": 1, "neurons_1": 8, "neurons_2": 4, "activation": "relu",
                    "learning_rate": 0.1, "batch_size": 16, "epochs": 20}, [1, 0, 1, 1])
    config, mask, columns = p.decode(Chromosome(genes))
    assert config.layer_sizes == [3, 8, 2] and columns == [0, 2, 3]


def test_repair_and_fitness():
    p = small_problem()
    c = Chromosome([0] * N_SETTINGS + [0, 0, 0, 0])
    assert not p.feasible(c)
    p.repair(c)
    assert p.feasible(c)
    f = p.fitness(c)
    assert 0 <= f <= 1 and p.fitness(c) == f and p.trained == 1   # second call uses the cache


def test_groups_drop_whole_feature():
    p = small_problem()
    p.groups, p.n_features = [[0], [1, 2], [3]], 3                  # feature 2 = columns 1 and 2
    genes = [0] * N_SETTINGS + [1, 0, 1]
    _, _, columns = p.decode(Chromosome(genes))
    assert columns == [0, 3]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("All M3 tests passed")
