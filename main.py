# M3: the full hybrid system - the GA tunes the neural network end to end.
#
#   data -> GA (ga/) searches settings + features
#             each chromosome -> build NN (nn/) -> train -> validation accuracy = fitness
#        -> best chromosome -> final NN -> test accuracy -> saved model
#
# Run:  python main.py                  (about 10-20 seconds)
#       python main.py --population 10 --generations 5     (quick try)
# Out:  results/best_model.json  trained network (load with Network.load)
#       results/ga_best.json     best settings + feature mask (for M4's experiments)
#       results/ga_history.png   best / average fitness per generation

import argparse
import json
import os
import time

from ga import (GAConfig, GeneticAlgorithm, TournamentSelection, MultiPointCrossover,
                RandomResetMutation, GenerationalReplacement)
from neuro_ga import NeuroGAProblem
from temp_data import load_data          # TODO(M4): from preprocess import load_heart_data

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def plot_history(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    plt.plot(result.best_history, marker="o", label="best so far")
    plt.plot(result.avg_history, marker=".", label="population average")
    plt.xlabel("Generation")
    plt.ylabel("Fitness (validation accuracy - feature penalty)")
    plt.title("GA tuning the neural network")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    # 1. Data
    data = load_data()
    names = data["feature_names"]
    print(f"Data: {len(data['y_train'])} train, {len(data['y_val'])} validation, "
          f"{len(data['y_test'])} test, {len(names)} features\n")

    # 2. The problem: fitness = validation accuracy of the network a chromosome describes
    problem = NeuroGAProblem(data["X_train"], data["y_train"], data["X_val"], data["y_val"],
                             groups=data.get("groups"), seed=args.seed)

    # 3. The GA from our toolbox
    config = GAConfig(population_size=args.population, generations=args.generations,
                      crossover_rate=0.9, mutation_rate=0.3, maximize=True,
                      stagnation_limit=10, seed=args.seed, verbose=True, log_every=1)
    ga = GeneticAlgorithm(problem.representation(), problem.fitness, problem.feasible, config)
    ga.set_selection(TournamentSelection(3)) \
      .set_crossover(MultiPointCrossover(2)) \
      .set_mutation(RandomResetMutation()) \
      .set_replacement(GenerationalReplacement(elite_count=2)) \
      .set_repair(problem.repair)

    start = time.time()
    result = ga.run()
    print(f"\nGA done in {time.time() - start:.0f}s: {result.generations_run} generations, "
          f"{problem.trained} networks trained")

    # 4. Best chromosome -> final network -> test set
    best = result.best
    print(f"\nBest chromosome: {best.genes}  (fitness {best.fitness:.4f})")
    print(problem.describe(best, names))

    net, val_acc = problem.train(best)
    _, mask, columns = problem.decode(best)
    _, test_acc = net.evaluate(data["X_test"][:, columns], data["y_test"])
    print(f"\nValidation accuracy: {val_acc:.4f}")
    print(f"Test accuracy:       {test_acc:.4f}")

    # 5. Save
    net.save(os.path.join(RESULTS, "best_model.json"))
    with open(os.path.join(RESULTS, "ga_best.json"), "w", encoding="utf-8") as f:
        json.dump({"config": net.config.to_dict(), "feature_mask": mask,
                   "feature_names": names, "genes": best.genes,
                   "fitness": best.fitness, "val_accuracy": val_acc,
                   "test_accuracy": test_acc}, f, indent=2)
    plot_history(result, os.path.join(RESULTS, "ga_history.png"))
    print(f"\nSaved best_model.json, ga_best.json, ga_history.png to results/")


if __name__ == "__main__":
    main()
