import copy
import os
from typing import List, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from Schelling.models.graph import build_weighted_edges
from Schelling.models.state import group_id_from_state, infer_actions, neighbor_counts, schelling_neighbors
from Schelling.utilities.data_reader import micro_data_path, read_micro_run


def _mean_or_zero(values, mask):
    if mask.any():
        return float(values[mask].float().mean().item())
    return 0.0


def macro_data_path(macro_dir, run):
    return os.path.join(macro_dir, f"train_macro_states_{run}.csv")


def build_macro_file(micro_path, macro_path, n_groups, radius, alpha):
    """Summarize one weighted micro CSV into per-step macro quantities."""
    x = read_micro_run(micro_path, n_groups, device="cpu")
    time_steps, node_count = x.shape[:2]
    df = pd.read_csv(micro_path, usecols=["happy"])
    happy = torch.tensor(df["happy"].to_numpy().reshape(time_steps, node_count), dtype=torch.float32)

    edge_index = schelling_neighbors(node_count)
    griddim = int(round(node_count ** 0.5))
    weighted_edge_index, weighted_edge_weights = build_weighted_edges(griddim, radius, alpha)

    rows = []
    for t in range(time_steps - 1):
        x_t = x[t]
        occupied = x_t[:, 0] > 0.5
        group_id = group_id_from_state(x_t)
        moved = infer_actions(x_t, x[t + 1]).float()
        same_neighbors, diff_neighbors, occ_neighbors = neighbor_counts(x_t, edge_index)
        weighted_same, weighted_diff, _ = neighbor_counts(x_t, weighted_edge_index, weighted_edge_weights)

        valid_neighbors = occupied & (occ_neighbors > 0)
        frac_same = torch.zeros_like(same_neighbors)
        frac_diff = torch.zeros_like(diff_neighbors)
        frac_same[valid_neighbors] = same_neighbors[valid_neighbors] / occ_neighbors[valid_neighbors]
        frac_diff[valid_neighbors] = diff_neighbors[valid_neighbors] / occ_neighbors[valid_neighbors]

        occupied_count = float(occupied.sum().item())
        move_count = float(moved[occupied].sum().item()) if occupied.any() else 0.0

        row = {
            "step": t,
            "occupied_count": occupied_count,
            "move_count": move_count,
            "move_rate": move_count / max(occupied_count, 1.0),
            "mean_same_neighbors": _mean_or_zero(same_neighbors, occupied),
            "mean_diff_neighbors": _mean_or_zero(diff_neighbors, occupied),
            "mean_fraction_same_neighbors": _mean_or_zero(frac_same, valid_neighbors),
            "mean_fraction_diff_neighbors": _mean_or_zero(frac_diff, valid_neighbors),
            "happy_rate": _mean_or_zero(happy[t], occupied),
        }
        for group in range(1, n_groups + 1):
            group_mask = occupied & (group_id == group)
            row[f"group_share_{group}"] = float(group_mask.sum().item()) / max(occupied_count, 1.0)
            row[f"move_rate_group_{group}"] = _mean_or_zero(moved, group_mask)
        row["mean_weighted_same_score"] = _mean_or_zero(weighted_same, occupied)
        row["mean_weighted_diff_score"] = _mean_or_zero(weighted_diff, occupied)

        rows.append(row)

    os.makedirs(os.path.dirname(macro_path), exist_ok=True)
    pd.DataFrame(rows).to_csv(macro_path, index=False)


def read_macro_runs(macro_dir, run_ids, device) -> Tuple[torch.Tensor, List[str]]:
    """Load the selected runs in order, returning the tensor and feature names."""
    frames = [pd.read_csv(macro_data_path(macro_dir, run)) for run in run_ids]
    feature_names = [col for col in frames[0].columns if col != "step"]
    data = torch.stack(
        [torch.tensor(df[feature_names].to_numpy(), dtype=torch.float32, device=device) for df in frames],
        dim=0,
    )
    return data, feature_names


def load_macro_data(args, device) -> Tuple[torch.Tensor, List[str]]:
    """Build macro CSVs from the weighted micro CSVs, then load them."""
    for run in range(args.n_run):
        build_macro_file(
            micro_path=micro_data_path(args.weighted_micro_dir, run),
            macro_path=macro_data_path(args.weighted_macro_dir, run),
            n_groups=args.ngroups,
            radius=args.radius,
            alpha=args.alpha,
        )
    return read_macro_runs(args.weighted_macro_dir, range(args.n_run), device)


def macro_loss_feature_indices(feature_names):
    return [
        idx for idx, name in enumerate(feature_names)
        if name == "move_rate" or name.startswith("move_rate_group_")
    ]


def macro_loss_feature_names(feature_names):
    return [feature_names[idx] for idx in macro_loss_feature_indices(feature_names)]


def macro_features_from_move_prob(x_t, move_prob, loss_feature_names):
    """Differentiable move-rate macro features (in loss_feature_names order) for one state."""
    occupied = x_t[:, 0] > 0.5
    group_id = group_id_from_state(x_t)
    zero = torch.tensor(0.0, device=x_t.device)

    values = []
    for name in loss_feature_names:
        if name == "move_rate":
            mask = occupied
        else:
            mask = occupied & (group_id == int(name.rsplit("_", 1)[-1]))
        values.append(move_prob[mask].mean() if mask.any() else zero)
    return torch.stack(values)


def predict_macro_rollout(model, x0, edge_index, edge_attr, coords, loss_feature_names, steps):
    """Autonomous rollout from x0 -> (steps, n_loss_features) predicted macro trajectory."""
    xs, auxs = model.rollout(
        x0, edge_index, edge_attr, coords, steps=steps, hard=False,
    )
    preds = [
        macro_features_from_move_prob(xs[t], auxs[t]["move_probs"].squeeze(-1), loss_feature_names)
        for t in range(steps)
    ]
    return torch.stack(preds, dim=0)


def predict_macro_dataset(model, micro_data, edge_index, edge_attr, loss_feature_names):
    """Teacher-forced predictions on the true micro states -> (n_run, T-1, n_loss_features)."""
    model.eval()
    predictions = []

    with torch.no_grad():
        for run in range(micro_data.shape[0]):
            run_preds = []
            for t in range(micro_data.shape[1] - 1):
                x_t = micro_data[run, t]
                move_prob = torch.sigmoid(model(x_t, edge_index, edge_attr).squeeze(-1))
                run_preds.append(macro_features_from_move_prob(x_t, move_prob, loss_feature_names))
            predictions.append(torch.stack(run_preds, dim=0))

    return torch.stack(predictions, dim=0)


def _macro_rollout_epoch(
    micro_data,
    macro_targets,
    model,
    edge_index,
    edge_attr,
    coords,
    loss_feature_names,
    segment_length,
    supervision_mode="trajectory",
    optimizer=None,
):
    """One pass over the data. Each trajectory is cut into segments of
    segment_length steps; each segment starts from the true micro state and
    is rolled out autonomously, with BPTT and one optimizer step per segment
    when training."""
    is_training = optimizer is not None
    model.train(is_training)

    horizon = macro_targets.shape[1]
    total_loss = 0.0
    count = 0

    with torch.enable_grad() if is_training else torch.no_grad():
        for run in range(micro_data.shape[0]):
            for t0 in range(0, horizon, segment_length):
                steps = min(segment_length, horizon - t0)
                target = macro_targets[run, t0:t0 + steps]
                pred = predict_macro_rollout(
                    model, micro_data[run, t0], edge_index, edge_attr, coords, loss_feature_names,
                    steps=steps,
                )

                if supervision_mode == "trajectory":
                    loss = F.mse_loss(pred, target)
                elif supervision_mode == "final":
                    loss = F.mse_loss(pred[-1], target[-1])
                else:
                    raise ValueError(f"Unknown macro_supervision_mode: {supervision_mode!r}")

                if is_training:
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                total_loss += float(loss.item())
                count += 1

    return total_loss / max(count, 1)


# Final lr of the macro cosine schedule, as a fraction of the initial lr.
MACRO_LR_MIN_FACTOR = 0.01


def _macro_train(
    model,
    title,
    train_micro,
    train_macro,
    val_micro,
    val_macro,
    edge_index,
    edge_attr,
    coords,
    feature_names,
    n_epochs,
    lr,
    rollout_steps=None,
    macro_supervision_mode="trajectory",
    weight_decay=1e-5,
):
    """Train `model` in place on macro observations only; restores the best val epoch.

    The lr follows a cosine decay from lr to lr * MACRO_LR_MIN_FACTOR over n_epochs."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=lr * MACRO_LR_MIN_FACTOR
    )
    loss_indices = macro_loss_feature_indices(feature_names)
    loss_feature_names = macro_loss_feature_names(feature_names)
    train_targets = train_macro[:, :, loss_indices]
    val_targets = val_macro[:, :, loss_indices]
    segment_length = rollout_steps or train_macro.shape[1]
    n_segments = -(-train_macro.shape[1] // segment_length)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None

    print(f"\n===== START {title.upper()} (autonomous rollout) =====")
    print(f"Rollout segment length: {segment_length} ({n_segments} segments/run)")
    print(f"Supervision mode: {macro_supervision_mode}")
    print(f"LR schedule: cosine {lr:g} -> {lr * MACRO_LR_MIN_FACTOR:g}")
    print(f"Optimized macro features: {loss_feature_names}\n")

    epoch_kwargs = dict(
        model=model,
        edge_index=edge_index,
        edge_attr=edge_attr,
        coords=coords,
        loss_feature_names=loss_feature_names,
        segment_length=segment_length,
        supervision_mode=macro_supervision_mode,
    )

    try:
        for epoch in range(n_epochs):
            current_lr = optimizer.param_groups[0]["lr"]
            train_loss = _macro_rollout_epoch(
                train_micro, train_targets, optimizer=optimizer, **epoch_kwargs
            )
            val_loss = _macro_rollout_epoch(val_micro, val_targets, optimizer=None, **epoch_kwargs)
            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            print(f"{title} epoch {epoch:03d} | lr={current_lr:.2e} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())

    except KeyboardInterrupt:
        print(f"\n\n{title} interrupted at epoch {epoch}. Restoring best (val_loss={best_val_loss:.6f})...")

    print(f"===== {title.upper()} FINISHED =====")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_val_loss


def macro_finetune(model, **kwargs):
    """Fine-tune a copy of the micro-pretrained model on macro observations."""
    return _macro_train(copy.deepcopy(model), "Macro finetune", **kwargs)


def _reinitialized_copy(model_template):
    fresh_model = copy.deepcopy(model_template)
    for p in fresh_model.parameters():
        if p.dim() >= 2:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.zeros_(p)
    return fresh_model


def macro_train_from_scratch(model_template, **kwargs):
    """Train a freshly re-initialized copy of model_template on macro observations."""
    return _macro_train(_reinitialized_copy(model_template), "Macro-only training", **kwargs)

