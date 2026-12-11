import json
from pathlib import Path
import subprocess

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[2]


def run_abm(params, weighted=False):
    """Run one Julia Schelling simulation; params are passed as a JSON argument."""
    script = SCRIPT_DIR / ("SchellingModel_weighted.jl" if weighted else "SchellingModel.jl")
    return subprocess.run(
        ["julia", f"--project={PROJECT_DIR}", str(script), json.dumps(params)],
        capture_output=True,
        text=True,
        check=True,
    )


if __name__ == "__main__":
    params = {
        "T": 20,
        "griddims": [8, 8],
        "ngroups": 3,
        "threshold_count": 3,
        "vacancy_ratio": 0.2,
        "numagents": 20,
        "seed": 42,
        "run": 0,
    }

    result = run_abm(params)
    print("Julia raw output:\n", result.stdout)
