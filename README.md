# Neural Agent-Based Models: Micro-Level Inductive Bias Enables Macro-Level Learning

**Matteo Tusoni, Aldo Glielmo, Andrea Coletta, Nicholas Bishop, Novella Bartolini, Anisoara Calinescu, Michael Wooldridge**

**Micro-Level Inductive Bias Enables Macro-Level Learning of Neural Agent-Based Models**

📄 Paper: https://arxiv.org/

---

Code for experiments studying how micro-level inductive bias enables neural
agent-based models to learn macro-level behavior.

The repository includes simulation and learning pipelines for:

- **Schelling segregation** — graph neural networks learn agent states and moves.
- **Predator-prey** — graph neural networks learn population state transitions.
- **Chiarella markets** — neural trading rules are trained and fine-tuned with a
  differentiable market simulator. Its pipeline also supports experiments on
  real S&P 500 stock data.

Schelling and predator-prey simulations run in Julia. The Chiarella simulator
is implemented in Python.

---

## Installation

Python dependencies are listed in [`requirements.txt`](requirements.txt).
Schelling and predator-prey also require `torch-scatter`, installed for your
PyTorch and CPU/CUDA configuration. See the
[torch-scatter installation instructions](https://github.com/rusty1s/pytorch_scatter).

Julia is required to generate Schelling and predator-prey simulation data. The
Julia environment is defined by `Project.toml` and `Manifest.toml`.

---

## Development Setup

```bash
conda create --name NeuralABM python=3.11.13
conda activate NeuralABM
python -m pip install -r requirements.txt

julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

---

## Running the Experiments

### Schelling

```bash
PYTHONPATH=src python src/run_schelling.py \
    --n_run 10 --Time 8 --N_epoch 2 --macro_epoch 2 \
    --base_dir results/schelling_demo
```

### Predator-prey

```bash
PYTHONPATH=src python src/run_predator_prey.py \
    --ABM_sim --n_run 10 --Time 8 --N_epoch 2 --macro_epoch 2 \
    --base_dir results/predator_prey_demo
```

### Chiarella market

```bash
PYTHONPATH=src python src/run_chiarella.py \
    --n_run 4 --time_steps 20 \
    --n_traders 30 --n_fundamentalists 10 --n_chartists 10 --n_noise 10 \
    --epochs 2 --diff_epochs 2 --batch_size 32 \
    --base_dir results/chiarella_demo
```

---

## Inputs and Outputs

Each pipeline can generate its ABM data or reuse existing CSVs; simulation flags differ by entry point. Results—including data, checkpoints, metrics, and plots—are saved under `--base_dir`. Use a distinct `--base_dir` for each experiment or seed to avoid overwriting results; individual trajectories stay together inside that directory.

Real S&P 500 stock data are optional inputs for the Chiarella experiments only.
Download them with:

```bash
PYTHONPATH=src python src/Chiarella/sp500/download_yahoo.py \
    --start 2021-01-01 --out_dir data/yahoo_sp500
```

This utility requires `requests` and `yfinance`.

---

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{tusoni2026neuralabm,
  title        = {Micro-Level Inductive Bias Enables Macro-Level Learning of Neural Agent-Based Models},
  author       = {Tusoni, Matteo and Glielmo, Aldo and Coletta, Andrea and Bishop, Nicholas and Bartolini, Novella and Calinescu, Anisoara and Wooldridge, Michael},
  year         = {2026},
  eprint       = ,
  archivePrefix = {arXiv}
}
```
