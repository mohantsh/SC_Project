"""Run paired baseline vs GA-tuned neural-network experiments."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from nn import Config, Network
from preprocess import load_heart_data
from plotting import grouped_bar_chart, horizontal_bar_chart, line_chart, architecture_diagram


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
SCREENSHOTS = ROOT / "report" / "screenshots"


def classification_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": float(np.mean(y_true == y_pred)), "precision": precision,
            "recall": recall, "f1": f1, "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def run_baseline(data, seed):
    n_features = data["X_train"].shape[1]
    config = Config(layer_sizes=[n_features, 16, 2], hidden_activation="relu",
                    output_activation="softmax", learning_rate=0.01,
                    epochs=100, batch_size=16, seed=seed)
    net = Network(config)
    net.train(data["X_train"], data["y_train"], data["X_val"], data["y_val"], verbose=False)
    return net, classification_metrics(data["y_test"], net.predict(data["X_test"]))


def run_ga(data, seed, population, generations):
    command = [sys.executable, str(ROOT / "main.py"), "--seed", str(seed),
               "--population", str(population), "--generations", str(generations)]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    (RUNS / f"ga_seed_{seed}.log").write_text(completed.stdout + completed.stderr,
                                               encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"GA run for seed {seed} failed; see results/runs/ga_seed_{seed}.log")
    best_path = RESULTS / "ga_best.json"
    model_path = RESULTS / "best_model.json"
    best = json.loads(best_path.read_text(encoding="utf-8"))
    shutil.copy2(best_path, RUNS / f"ga_best_seed_{seed}.json")
    shutil.copy2(model_path, RUNS / f"best_model_seed_{seed}.json")
    history_path = RESULTS / "ga_history.svg"
    if history_path.exists():
        shutil.copy2(history_path, SCREENSHOTS / f"ga_fitness_seed_{seed}.svg")

    groups = data["groups"]
    columns = [col for bit, group in zip(best["feature_mask"], groups) if bit for col in group]
    net = Network.load(str(model_path))
    metrics = classification_metrics(data["y_test"], net.predict(data["X_test"][:, columns]))
    return best, metrics


def write_charts(rows, summary):
    architecture_diagram(SCREENSHOTS / "hybrid_architecture.svg")
    labels = [f"Seed {r['seed']}" for r in rows]
    grouped_bar_chart(SCREENSHOTS / "test_accuracy_comparison.svg", labels,
                      [r["baseline_accuracy"] for r in rows],
                      [r["ga_accuracy"] for r in rows],
                      "Paired test accuracy by data split")
    selections = [r["selected_features"] for r in rows]
    names = rows[0]["feature_names"]
    counts = [sum(name in selected for selected in selections) for name in names]
    order = np.argsort(counts)
    horizontal_bar_chart(SCREENSHOTS / "ga_feature_selection.svg",
                         [names[i] for i in order], [counts[i] for i in order],
                         len(rows), "Features selected by the GA",
                         f"Runs selecting feature (out of {len(rows)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in args.seeds:
        data = load_heart_data(seed=seed)
        baseline_net, baseline = run_baseline(data, seed)
        baseline_net.save(str(RUNS / f"baseline_model_seed_{seed}.json"))
        if seed == args.seeds[0]:
            loss_max = max(baseline_net.history["loss"] + baseline_net.history["val_loss"]) * 1.08
            line_chart(SCREENSHOTS / f"nn_training_loss_seed_{seed}.svg", [
                ("Training loss", baseline_net.history["loss"], "#1769aa"),
                ("Validation loss", baseline_net.history["val_loss"], "#ef6c00"),
            ], "Fixed NN training and validation loss", "Cross-entropy loss",
               y_min=0, y_max=loss_max, x_label="Epoch")
        best, ga_metrics = run_ga(data, seed, args.population, args.generations)
        selected = [name for name, bit in zip(data["feature_names"], best["feature_mask"]) if bit]
        rows.append({"seed": seed, "train_n": len(data["y_train"]),
                     "validation_n": len(data["y_val"]), "test_n": len(data["y_test"]),
                     "baseline_accuracy": baseline["accuracy"], "baseline_precision": baseline["precision"],
                     "baseline_recall": baseline["recall"], "baseline_f1": baseline["f1"],
                     "ga_accuracy": ga_metrics["accuracy"], "ga_precision": ga_metrics["precision"],
                     "ga_recall": ga_metrics["recall"], "ga_f1": ga_metrics["f1"],
                     "baseline_confusion": {k: baseline[k] for k in ("tn", "fp", "fn", "tp")},
                     "ga_confusion": {k: ga_metrics[k] for k in ("tn", "fp", "fn", "tp")},
                     "selected_feature_count": len(selected), "selected_features": selected,
                     "feature_names": data["feature_names"], "best_config": best["config"],
                     "ga_validation_accuracy": best["val_accuracy"], "ga_fitness": best["fitness"]})

    metrics = ("baseline_accuracy", "baseline_precision", "baseline_recall", "baseline_f1",
               "ga_accuracy", "ga_precision", "ga_recall", "ga_f1")
    summary = {metric: {"mean": float(np.mean([r[metric] for r in rows])),
                       "std": float(np.std([r[metric] for r in rows], ddof=1)) if len(rows) > 1 else 0.0}
               for metric in metrics}
    payload = {"dataset": "Cleveland Heart Disease", "positive_class": "disease (num > 0)",
               "population": args.population, "generations": args.generations,
               "seeds": args.seeds, "rows": rows, "summary": summary}
    (RESULTS / "experiment_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    columns = ["seed", "train_n", "validation_n", "test_n", "baseline_accuracy",
               "baseline_precision", "baseline_recall", "baseline_f1", "ga_accuracy",
               "ga_precision", "ga_recall", "ga_f1", "selected_feature_count", "selected_features"]
    with (RESULTS / "experiment_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            output = row.copy()
            output["selected_features"] = ", ".join(row["selected_features"])
            writer.writerow({key: output[key] for key in columns})
    write_charts(rows, summary)

    print("Seed | Plain NN test accuracy | GA-tuned test accuracy | Features")
    for row in rows:
        print(f"{row['seed']:>4} | {row['baseline_accuracy']:.3f}                 | "
              f"{row['ga_accuracy']:.3f}                | {row['selected_feature_count']}/13")
    print(f"Results: {RESULTS / 'experiment_results.csv'}")
    print(f"Figures: {SCREENSHOTS}")


if __name__ == "__main__":
    main()
