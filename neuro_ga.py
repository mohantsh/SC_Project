# M3: connect the GA toolbox (ga/) to the neural network (nn/).
# Auxiliary hybrid: the GA searches for good NN settings and input features,
# the NN tells the GA how good each choice is (validation accuracy).
#
# ----- Chromosome (integer genes) -----
# The first 7 genes are indexes into the option lists in SEARCH_SPACE,
# the rest are one 0/1 bit per input feature (1 = use this feature).
#
#   gene:     layers  n1  n2  act  lr  batch  epochs | f1 f2 f3 ... fN
#   example:    1      2   0   2    3    1      1    |  1  0  1 ...  1
#   decoded:    2 hidden layers [16, 4], tanh, lr 0.05, batch 16, 50 epochs,
#               features 1, 3, ..., N
#
# Index genes instead of real values keep every chromosome valid: any
# crossover or mutation inside the bounds gives a setting we can build.
#
# ----- Feasibility -----
# A chromosome that switches off every feature cannot be trained (infeasible).
# repair() switches one random feature back on (the toolbox calls it for us).

import random

import numpy as np

from ga import IntegerRepresentation
from nn import Config, Network

SEARCH_SPACE = [
    ("hidden_layers", [1, 2]),
    ("neurons_1", [4, 8, 16, 32]),
    ("neurons_2", [4, 8, 16, 32]),           # only used when hidden_layers = 2
    ("activation", ["relu", "sigmoid", "tanh"]),
    ("learning_rate", [0.001, 0.01, 0.05, 0.1, 0.3]),
    ("batch_size", [8, 16, 32, 64]),
    ("epochs", [20, 50, 100]),
]
N_SETTINGS = len(SEARCH_SPACE)


def decode_settings(genes):
    """First 7 genes -> {'hidden_layers': 2, 'neurons_1': 16, ...}"""
    return {name: options[g] for (name, options), g in zip(SEARCH_SPACE, genes[:N_SETTINGS])}


def encode(settings, mask):
    """Opposite of decode: settings dict + feature mask -> list of genes."""
    genes = [options.index(settings[name]) for name, options in SEARCH_SPACE]
    return genes + [int(bit) for bit in mask]


def decode(genes, n_classes, groups):
    """Genes -> (nn Config, feature mask, list of input columns to keep)."""
    s = decode_settings(genes)
    mask = list(genes[N_SETTINGS:])
    columns = [col for bit, group in zip(mask, groups) if bit for col in group]

    hidden = [s["neurons_1"]] if s["hidden_layers"] == 1 else [s["neurons_1"], s["neurons_2"]]
    config = Config(layer_sizes=[len(columns)] + hidden + [n_classes],
                    hidden_activation=s["activation"],
                    output_activation="softmax",
                    learning_rate=s["learning_rate"],
                    epochs=s["epochs"],
                    batch_size=s["batch_size"],
                    seed=42)
    return config, mask, columns


class NeuroGAProblem:
    """Everything the GA needs to tune a network on one dataset.

    X_train, y_train : data the networks learn from
    X_val, y_val     : data used to score them (the fitness). Never pass the test set.
    groups           : which columns of X belong to each feature, e.g. a one-hot
                       feature with 3 columns -> [[0], [1, 2, 3], [4]].
                       Default: every column is its own feature.
    feature_penalty  : fitness = val_accuracy - feature_penalty * (share of features used),
                       so with equal accuracy, fewer features wins.
    """

    def __init__(self, X_train, y_train, X_val, y_val, n_classes=None,
                 groups=None, feature_penalty=0.02, seed=0):
        self.X_train, self.y_train = np.asarray(X_train, float), np.asarray(y_train)
        self.X_val, self.y_val = np.asarray(X_val, float), np.asarray(y_val)
        self.n_classes = n_classes or int(max(self.y_train.max(), self.y_val.max())) + 1
        self.groups = groups or [[i] for i in range(self.X_train.shape[1])]
        self.n_features = len(self.groups)
        self.feature_penalty = feature_penalty
        self.rng = random.Random(seed)
        self.cache = {}             # genes -> fitness, so the same network is not trained twice
        self.trained = 0

    def representation(self):
        lo = [0] * (N_SETTINGS + self.n_features)
        hi = [len(options) - 1 for _, options in SEARCH_SPACE] + [1] * self.n_features
        return IntegerRepresentation(lo, hi)

    def decode(self, chromosome):
        return decode(chromosome.genes, self.n_classes, self.groups)

    def feasible(self, chromosome):
        return any(chromosome.genes[N_SETTINGS:])     # at least one feature on

    def repair(self, chromosome):
        chromosome.genes[N_SETTINGS + self.rng.randrange(self.n_features)] = 1

    def train(self, chromosome, verbose=False):
        """Build and train the network a chromosome describes. Returns (net, val_accuracy)."""
        config, _, columns = self.decode(chromosome)
        net = Network(config)
        val_acc = net.train(self.X_train[:, columns], self.y_train,
                            self.X_val[:, columns], self.y_val, verbose=verbose)
        return net, val_acc

    def fitness(self, chromosome):
        key = tuple(chromosome.genes)
        if key not in self.cache:
            if not self.feasible(chromosome):
                self.cache[key] = 0.0            # nothing to train; the GA adds the penalty
            else:
                _, val_acc = self.train(chromosome)
                used = sum(chromosome.genes[N_SETTINGS:]) / self.n_features
                self.cache[key] = val_acc - self.feature_penalty * used
                self.trained += 1
        return self.cache[key]

    def describe(self, chromosome, feature_names=None):
        config, mask, _ = self.decode(chromosome)
        names = feature_names or [f"f{i}" for i in range(self.n_features)]
        used = [n for n, bit in zip(names, mask) if bit]
        return (f"layers {config.layer_sizes}, {config.hidden_activation}, "
                f"lr {config.learning_rate}, batch {config.batch_size}, epochs {config.epochs}\n"
                f"features ({len(used)}/{self.n_features}): {', '.join(used)}")
