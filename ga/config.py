# GAConfig: all GA hyperparameters with default values.
# Python port of include/ga/Config.h. Change only what you need:
#   GAConfig(population_size=20, generations=15)


class GAConfig:
    def __init__(self,
                 population_size=100,
                 generations=200,
                 offspring_size=0,          # 0 = same as population_size
                 crossover_rate=0.8,        # chance a selected pair is crossed
                 mutation_rate=0.1,         # chance a child is mutated
                 maximize=True,             # False = minimize the fitness
                 infeasible_penalty=1e9,    # pushes infeasible solutions to the bottom
                 stagnation_limit=0,        # stop after N generations without improvement (0 = off)
                 seed=None,                 # same seed = same run
                 verbose=False,             # print progress
                 log_every=10):
        self.population_size = population_size
        self.generations = generations
        self.offspring_size = offspring_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.maximize = maximize
        self.infeasible_penalty = infeasible_penalty
        self.stagnation_limit = stagnation_limit
        self.seed = seed
        self.verbose = verbose
        self.log_every = log_every

    def effective_offspring(self):
        return self.offspring_size or self.population_size

    def validate(self):
        if self.population_size < 2:
            raise ValueError("population_size must be >= 2")
        if self.generations <= 0:
            raise ValueError("generations must be > 0")
        if not 0 <= self.crossover_rate <= 1:
            raise ValueError("crossover_rate must be in [0, 1]")
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must be in [0, 1]")
        if self.infeasible_penalty < 0:
            raise ValueError("infeasible_penalty must be >= 0")
        if self.log_every <= 0:
            raise ValueError("log_every must be > 0")
