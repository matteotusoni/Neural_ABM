"""Export a predator–prey campaign's per-seed metrics and summary statistics."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev


MODELS = ("Micro", "Macro-only", "Micro+Finetune")
METRICS = {
    "direction_brier": ("weighted_direction_metrics", "pred_move", "brier"),
    "hunting_kl": ("weighted_hunting_distribution", "kl_model_from_abm"),
    "prey_count_mae": ("weighted_population_counts_mae", "prey_count"),
    "prey_eaten_mae": ("weighted_event_counts_mae", "prey_eaten"),
}


def read_seed(results_dir, seed):
    path = results_dir / f"predator_prey_{seed}" / "metrics.json"
    data = json.loads(path.read_text())
    for name, (group, *keys) in METRICS.items():
        row = {"seed": seed, "metric": name}
        for model in MODELS:
            value = data[group][model]
            for key in keys:
                value = value[key]
            if not isfinite(value):
                raise ValueError(f"{path}: non-finite {name} for {model}")
            row[model] = value
        yield row


def summarize(rows):
    for metric in METRICS:
        samples = [row for row in rows if row["metric"] == metric]
        means = {model: mean(row[model] for row in samples) for model in MODELS}
        yield {
            "metric": metric,
            "seeds": len(samples),
            "mean": means,
            "std": {
                model: stdev(row[model] for row in samples) if len(samples) > 1 else None
                for model in MODELS
            },
            "m2m_minus_baseline": {model: means[MODELS[2]] - means[model] for model in MODELS[:2]},
            "m2m_wins": sum(
                row[MODELS[2]] < min(row[model] for model in MODELS[:2]) for row in samples
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("seeds", nargs="+", type=int)
    args = parser.parse_args()
    rows = [row for seed in args.seeds for row in read_seed(args.results_dir, seed)]
    summary = list(summarize(rows))
    with (args.results_dir / "test_per_seed.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.results_dir / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"{'Metric':24} {'Pre-trained':>12} {'Macro-only':>12} {'M2M':>12} {'M2M wins':>10}")
    for row in summary:
        values = " ".join(f"{row['mean'][model]:12.4f}" for model in MODELS)
        wins = f"{row['m2m_wins']}/{row['seeds']}"
        print(f"{row['metric']:24} {values} {wins:>10}")


if __name__ == "__main__":
    main()
