import json
from pathlib import Path
import subprocess

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[2]


def _run_simulation(script, params):
    return subprocess.run(
        ["julia", f"--project={PROJECT_DIR}", str(SCRIPT_DIR / script), json.dumps(params)],
        capture_output=True,
        text=True,
        check=True,
    )


def BashCall(params):
    return _run_simulation("PredatorPreyModel.jl", params)


def BashCall_weighted(params):
    return _run_simulation("PredatorPreyModel_weighted.jl", params)


def simulate_batch(model, params, runs, seed_offset):
    simulator_dir = Path(__file__).resolve().parent
    request = dict(params, model=model, runs=list(runs), seed_offset=seed_offset)
    subprocess.run(
        [
            "julia",
            f"--project={simulator_dir.parents[2]}",
            str(simulator_dir / "simulate_batch.jl"),
            json.dumps(request),
        ],
        check=True,
    )


def csv_reader(path="output/data/results.csv"):
    df = pd.read_csv(path)
    return df


if __name__ == "__main__":
    params = {
        "T": 20,
        "griddims": [20, 20],
        "n_prey": 80,
        "n_predators": 20,
        "prey_reproduce": 0.2,
        "pred_reproduce": 0.06,
        "hunting_radius": 2.0,
        "hunger_death_threshold": 6,
        "seed": 42,
        "run": 0,
    }

    result = BashCall(params)
    print("Julia raw output:\n", result.stdout)
