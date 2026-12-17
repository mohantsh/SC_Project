# Selection: pick ONE parent and return its index in the population.
# Python port of include/selection/*.h.


class Selection:
    def select(self, pop, maximize, rng):
        raise NotImplementedError


class TournamentSelection(Selection):
    """Pick k different members at random; the best of them wins.
    Bigger k = stronger pressure towards the best."""

    def __init__(self, tournament_size=3):
        if tournament_size < 1:
            raise ValueError("tournament size must be >= 1")
        self.k = tournament_size

    def select(self, pop, maximize, rng):
        from .chromosome import is_better
        k = min(self.k, len(pop))
        contestants = rng.sample(range(len(pop)), k)
        winner = contestants[0]
        for i in contestants[1:]:
            if is_better(pop[i], pop[winner], maximize):
                winner = i
        return winner


class RouletteWheelSelection(Selection):
    """Chance of being picked is proportional to fitness.
    When fitness can be negative, or we minimize, the weights are shifted so
    every one is positive and better members still get bigger slices."""

    def select(self, pop, maximize, rng):
        w = self.weights(pop, maximize)
        total = sum(w)
        if total <= 0:
            return rng.randrange(len(pop))
        return self.spin(w, rng.random() * total)

    @staticmethod
    def spin(w, r):
        running = 0.0
        for i, x in enumerate(w):
            running += x
            if running > r:
                return i
        for i in range(len(w) - 1, -1, -1):  # rounding at the very end
            if w[i] > 0:
                return i
        return len(w) - 1

    @staticmethod
    def weights(pop, maximize):
        any_feasible = pop.feasible_count() > 0
        counts = [(not any_feasible) or c.feasible for c in pop]   # infeasible get 0
        values = [c.fitness for c, ok in zip(pop, counts) if ok]
        lo, hi = min(values), max(values)
        eps = (hi - lo) / len(pop) if hi > lo else 1.0
        classic = maximize and lo >= 0

        w = []
        for c, ok in zip(pop, counts):
            if not ok:
                w.append(0.0)
            elif classic:
                w.append(c.fitness)
            elif maximize:
                w.append(c.fitness - lo + eps)
            else:
                w.append(hi - c.fitness + eps)
        return w
