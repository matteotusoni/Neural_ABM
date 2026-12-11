import copy

import torch
import torch.nn.functional as F

from Predator_Prey.utilities.data_reader import data_reader, population_counts

FEATURE_NAMES = ("prey_count", "predator_count")

# Per-step event counts. Population counts alone can look right even when
# births and deaths are both wrong.
EVENT_FEATURE_NAMES = ("prey_births", "prey_eaten", "pred_deaths", "pred_births")


def load_macro_data(args, device, micro_dir, n_run):
    """Population time series (prey_count, predator_count) computed from the ABM2
    (weighted) micro CSVs.
    """
    macro_rows = []
    for run in range(n_run):
        data = data_reader(args, device, run, data_dir=micro_dir)  # (T, N_SUBSTEPS, N, 3)
        x_t = data[:, 0]  # x_t snapshot of each step
        prey_count, predator_count = population_counts(x_t)
        macro_rows.append(torch.stack([prey_count, predator_count], dim=-1))  # (T, 2)
    macro_data = torch.stack(macro_rows, dim=0)  # (n_run, T, 2)
    return macro_data, list(FEATURE_NAMES)


def event_counts_from_stage_states(stage_states):
    """stage_states: the 6 substep snapshots of one ABM step [x_t,
    x_after_prey_move, x_after_prey_birth, x_after_pred_move, x_after_pred_death,
    x_after_pred_birth], as returned by PredatorPreyGNN.rollout_step and stored in
    the ABM CSVs (see SUBSTEP_NAMES in data_reader.py). Each substep has one event
    type, so the change in population across it is the number of those events.

    Returns (prey_births, prey_eaten, pred_deaths, pred_births) for the step.
    """
    _, x_after_prey_move, x_after_prey_birth, x_after_pred_move, x_after_pred_death, x_after_pred_birth = stage_states

    prey_after_move = population_counts(x_after_prey_move)[0]
    prey_after_birth = population_counts(x_after_prey_birth)[0]
    prey_after_predmove = population_counts(x_after_pred_move)[0]
    pred_after_predmove = population_counts(x_after_pred_move)[1]
    pred_after_death = population_counts(x_after_pred_death)[1]
    pred_after_birth = population_counts(x_after_pred_birth)[1]

    prey_births = prey_after_birth - prey_after_move
    prey_eaten = prey_after_birth - prey_after_predmove
    pred_deaths = pred_after_predmove - pred_after_death
    pred_births = pred_after_birth - pred_after_death

    return torch.stack([prey_births, prey_eaten, pred_deaths, pred_births], dim=-1)


def event_counts_from_micro_data(micro_data):
    """micro_data: (..., T, N_SUBSTEPS, N, 3) as returned by data_reader(). Returns
    the true per-step event counts, (..., T, 4).
    """
    stage_states = [micro_data[..., i, :, :] for i in range(6)]
    return event_counts_from_stage_states(stage_states)


def predict_event_counts_dataset(model, micro_data, edge_index, edge_attr, neighbors, deterministic=True):
    """Teacher-forced one-step event count predictions: for every true x_t, run one
    model step and count the events. Unlike predict_macro_dataset no t+1 target
    is needed, so the output is (n_runs, T, 4).
    """
    n_runs, T = micro_data.shape[0], micro_data.shape[1]
    preds = torch.zeros(n_runs, T, len(EVENT_FEATURE_NAMES), device=micro_data.device)
    model.eval()
    with torch.no_grad():
        for r in range(n_runs):
            for t in range(T):
                x_t = micro_data[r, t, 0]
                stage_states, _ = model.rollout_step(
                    x_t, edge_index, edge_attr, neighbors, hard=False, deterministic=deterministic,
                )
                preds[r, t] = event_counts_from_stage_states(stage_states)
    return preds


def rollout_population_counts(model, x0, edge_index, edge_attr, neighbors, steps, deterministic=False):
    xs, auxs = model.rollout(x0, edge_index, edge_attr, neighbors, steps=steps, deterministic=deterministic)
    counts = torch.stack([torch.stack(population_counts(x), dim=-1) for x in xs], dim=0)  # (steps+1, 2)
    return counts, xs, auxs


def predict_macro_dataset(model, micro_data, edge_index, edge_attr, neighbors, deterministic=True):
    """Teacher-forced one-step population predictions: for every true x_t, run one
    model step and compare the counts with the true counts at t+1.
    """
    n_runs, T = micro_data.shape[0], micro_data.shape[1]
    preds = torch.zeros(n_runs, T - 1, 2, device=micro_data.device)
    model.eval()
    with torch.no_grad():
        for r in range(n_runs):
            for t in range(T - 1):
                x_t = micro_data[r, t, 0]
                stage_states, _ = model.rollout_step(
                    x_t, edge_index, edge_attr, neighbors, hard=False, deterministic=deterministic,
                )
                preds[r, t] = torch.stack(population_counts(stage_states[-1]), dim=-1)
    return preds


# Final lr of the macro cosine schedule, as a fraction of the initial lr.
MACRO_LR_MIN_FACTOR = 0.01


def _macro_finetune_loop(
    model,
    train_micro,
    train_macro,
    val_micro,
    val_macro,
    edge_index,
    edge_attr,
    neighbors,
    n_epochs,
    lr,
    rollout_steps,
    deterministic_rollout,
    log_prefix,
    event_feature_names=("prey_eaten", "pred_births"),
    lambda_events=1.0,
    weight_decay=1e-5,
):
    """Macro loss: MSE on (prey_count, predator_count) over a rollout, plus MSE on
    the event counts in `event_feature_names` (see EVENT_FEATURE_NAMES) when it is
    not empty. Event counts need all 6 substeps of a step, so the rollout calls
    rollout_step directly instead of model.rollout. prey_eaten depends directly on
    pred_move.dest_head, so it gives a stronger signal than population counts.

    The lr follows a cosine decay from lr to lr * MACRO_LR_MIN_FACTOR over n_epochs;
    the best val epoch is restored.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=lr * MACRO_LR_MIN_FACTOR
    )
    history = {"train_loss": [], "val_loss": [], "train_event_loss": [], "val_event_loss": []}
    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")

    event_indices = [EVENT_FEATURE_NAMES.index(name) for name in event_feature_names]
    train_events = event_counts_from_micro_data(train_micro) if event_indices else None
    val_events = event_counts_from_micro_data(val_micro) if event_indices else None

    def run_epoch(micro_data, macro_data, true_events, train):
        n_runs, T = micro_data.shape[0], micro_data.shape[1]
        model.train() if train else model.eval()
        total = 0.0
        total_event = 0.0
        n_terms = 0
        ctx = torch.enable_grad() if train else torch.no_grad()

        with ctx:
            for r in range(n_runs):
                t = 0
                while t < T - 1:
                    steps = min(rollout_steps, T - 1 - t)
                    x = micro_data[r, t, 0]
                    true_macro = macro_data[r, t:t + steps + 1]

                    pred_pops = [torch.stack(population_counts(x), dim=-1)]
                    pred_events = []
                    for _ in range(steps):
                        stage_states, _ = model.rollout_step(
                            x, edge_index, edge_attr, neighbors,
                            hard=False, deterministic=deterministic_rollout,
                        )
                        x = stage_states[-1]
                        pred_pops.append(torch.stack(population_counts(x), dim=-1))
                        if event_indices:
                            pred_events.append(event_counts_from_stage_states(stage_states))

                    pred_macro = torch.stack(pred_pops, dim=0)
                    loss = F.mse_loss(pred_macro, true_macro)

                    event_loss = x.new_zeros(())
                    if event_indices:
                        pred_ev = torch.stack(pred_events, dim=0)[:, event_indices]
                        true_ev = true_events[r, t:t + steps][:, event_indices]
                        event_loss = F.mse_loss(pred_ev, true_ev)
                        loss = loss + lambda_events * event_loss

                    if train:
                        if torch.isfinite(loss):
                            optimizer.zero_grad()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            optimizer.step()

                    total += loss.item()
                    total_event += event_loss.item()
                    n_terms += 1
                    t += steps

        return total / max(n_terms, 1), total_event / max(n_terms, 1)

    print(f"[{log_prefix}] LR schedule: cosine {lr:g} -> {lr * MACRO_LR_MIN_FACTOR:g}")
    try:
        for epoch in range(n_epochs):
            current_lr = optimizer.param_groups[0]["lr"]
            train_loss, train_event_loss = run_epoch(train_micro, train_macro, train_events, train=True)
            val_loss, val_event_loss = run_epoch(val_micro, val_macro, val_events, train=False)
            scheduler.step()
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_event_loss"].append(train_event_loss)
            history["val_event_loss"].append(val_event_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())

            print(
                f"[{log_prefix}] epoch {epoch:3d} | lr={current_lr:.2e} | train {train_loss:.4f} "
                f"(event={train_event_loss:.4f}) | val {val_loss:.4f} (event={val_event_loss:.4f})"
            )
    except KeyboardInterrupt:
        print(f"[{log_prefix}] interrupted; restoring best (val_loss={best_val_loss:.6f})")

    model.load_state_dict(best_state)
    return model, history, best_val_loss


def macro_finetune(
    model,
    train_micro,
    train_macro,
    val_micro,
    val_macro,
    edge_index,
    edge_attr,
    neighbors,
    n_epochs=50,
    lr=1e-6,
    rollout_steps=5,
    deterministic_rollout=False,
    event_feature_names=("prey_eaten", "pred_births"),
    lambda_events=1.0,
):
    tuned = copy.deepcopy(model)
    return _macro_finetune_loop(
        tuned, train_micro, train_macro, val_micro, val_macro,
        edge_index, edge_attr, neighbors, n_epochs, lr, rollout_steps,
        deterministic_rollout, log_prefix="macro_finetune",
        event_feature_names=event_feature_names, lambda_events=lambda_events,
    )


def _reinitialized_copy(model_template):
    fresh = copy.deepcopy(model_template)
    for p in fresh.parameters():
        if p.dim() >= 2:
            torch.nn.init.xavier_uniform_(p)
        else:
            torch.nn.init.zeros_(p)
    return fresh


def macro_train_from_scratch(
    model_template,
    train_micro,
    train_macro,
    val_micro,
    val_macro,
    edge_index,
    edge_attr,
    neighbors,
    n_epochs=50,
    lr=1e-3,
    rollout_steps=5,
    deterministic_rollout=False,
    event_feature_names=("prey_eaten", "pred_births"),
    lambda_events=1.0,
):
    """Train a freshly re-initialized copy of model_template on macro observations."""
    return _macro_finetune_loop(
        _reinitialized_copy(model_template), train_micro, train_macro, val_micro, val_macro,
        edge_index, edge_attr, neighbors, n_epochs, lr, rollout_steps,
        deterministic_rollout, log_prefix="macro_only",
        event_feature_names=event_feature_names, lambda_events=lambda_events,
    )
