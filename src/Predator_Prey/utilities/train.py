import copy
import random

import torch

from Predator_Prey.models.gnn import (
    capacity_loss,
    infer_death_actions,
    infer_move_actions,
    move_supervision_loss,
    state_reconstruction_loss,
)
from Predator_Prey.utilities.data_reader import STAGE_NAMES, stage_transition

STAGE_ACTOR_CHANNEL = {
    "prey_move": 0,
    "prey_birth": 0,
    "pred_move": 1,
    "pred_death": 1,
    "pred_birth": 1,
}


def _empty_logs():
    return {"loss_total": 0.0, "loss_state": 0.0, "loss_move": 0.0, "loss_capacity": 0.0}


def stage_forward(model, x_t, edge_index, edge_attr, neighbors, stage_name, hard=False, deterministic=False):
    if stage_name == "prey_move":
        return model.prey_move.step(
            x_t, edge_index, edge_attr, neighbors,
            actor_channel=0, block_channel=0, hard=hard, deterministic=deterministic,
        )
    if stage_name == "prey_birth":
        return model.prey_birth.step(
            x_t, edge_index, edge_attr, neighbors,
            actor_channel=0, block_channel=0, hard=hard, deterministic=deterministic,
        )
    if stage_name == "pred_move":
        return model.pred_move_and_eat(x_t, edge_index, edge_attr, neighbors, hard=hard, deterministic=deterministic)
    if stage_name == "pred_death":
        return model.pred_death.step(x_t, edge_index, edge_attr, actor_channel=1)
    if stage_name == "pred_birth":
        return model.pred_birth.step(
            x_t, edge_index, edge_attr, neighbors,
            actor_channel=1, block_channel=1, hard=hard, deterministic=deterministic,
        )
    raise ValueError(f"unknown predator-prey stage '{stage_name}'")


def stage_losses(
    model,
    x_t,
    x_tp1,
    edge_index,
    edge_attr,
    neighbors,
    stage_name,
    hard=False,
    deterministic=False,
    lambda_state=1.0,
    lambda_move=1.0,
    lambda_capacity=5.0,
):
    actor_channel = STAGE_ACTOR_CHANNEL[stage_name]
    x_next, aux = stage_forward(model, x_t, edge_index, edge_attr, neighbors, stage_name, hard, deterministic)

    if stage_name == "pred_move":
        # predation happens in this stage: supervise all three channels
        loss_state = (
            state_reconstruction_loss(x_next[:, 0], x_tp1[:, 0])
            + state_reconstruction_loss(x_next[:, 1], x_tp1[:, 1])
            + state_reconstruction_loss(x_next[:, 2], x_tp1[:, 2])
        )
    else:
        loss_state = state_reconstruction_loss(x_next[:, actor_channel], x_tp1[:, actor_channel])

    loss_cap = capacity_loss(x_next[:, actor_channel])

    if stage_name in ("prey_move", "pred_move"):
        actions = infer_move_actions(x_t[:, actor_channel], x_tp1[:, actor_channel])
        occupied = x_t[:, actor_channel]
        loss_move = move_supervision_loss(aux["stay_prob"], actions, occupied)
    elif stage_name == "pred_death":
        actions = infer_death_actions(x_t[:, actor_channel], x_tp1[:, actor_channel])
        occupied = x_t[:, actor_channel]
        loss_move = move_supervision_loss(1.0 - aux["death_prob"], actions, occupied)
    else:
        # no per-parent label for births, only the state loss (see BirthStageModel)
        loss_move = x_t.new_zeros(())

    total = lambda_state * loss_state + lambda_move * loss_move + lambda_capacity * loss_cap
    logs = {
        "loss_state": float(loss_state.item()),
        "loss_move": float(loss_move.item()),
        "loss_capacity": float(loss_cap.item()),
        "loss_total": float(total.item()),
    }
    return total, logs


def _run_epoch(
    data,
    model,
    edge_index,
    edge_attr,
    neighbors,
    optimizer,
    batch_size,
    lambda_state,
    lambda_move,
    lambda_capacity,
    train,
):
    n_runs, T = data.shape[0], data.shape[1]
    pairs = [(r, t) for r in range(n_runs) for t in range(T)]
    if train:
        random.shuffle(pairs)
        model.train()
    else:
        model.eval()

    stage_pairs = {name: stage_transition(data, idx) for idx, name in enumerate(STAGE_NAMES)}

    totals = _empty_logs()
    n_batches = 0
    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            if not batch:
                continue

            batch_loss = 0.0
            batch_logs = _empty_logs()

            if train:
                optimizer.zero_grad()

            for (r, t) in batch:
                for stage_name in STAGE_NAMES:
                    x_before, x_after = stage_pairs[stage_name]
                    x_t = x_before[r, t]
                    x_tp1 = x_after[r, t]
                    loss, logs = stage_losses(
                        model, x_t, x_tp1, edge_index, edge_attr, neighbors, stage_name,
                        hard=False, deterministic=False,
                        lambda_state=lambda_state, lambda_move=lambda_move, lambda_capacity=lambda_capacity,
                    )
                    batch_loss = batch_loss + loss
                    for k in batch_logs:
                        batch_logs[k] += logs[k]

            n_terms = len(batch) * len(STAGE_NAMES)
            mean_loss = batch_loss / max(n_terms, 1)

            if train:
                if torch.isfinite(mean_loss):
                    mean_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

            for k in totals:
                totals[k] += batch_logs[k] / max(n_terms, 1)
            n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


def train(
    train_data,
    val_data,
    model,
    edge_index,
    edge_attr,
    neighbors,
    n_epochs=50,
    lr=1e-3,
    batch_size=32,
    lambda_state=1.0,
    lambda_move=1.0,
    lambda_capacity=5.0,
    lr_schedule="cosine",
    lr_min_factor=0.01,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = None
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=n_epochs, eta_min=lr * lr_min_factor
        )
    history = {"train_loss": [], "val_loss": [], "train_state_loss": [], "val_state_loss": [],
               "train_move_loss": [], "val_move_loss": [], "train_capacity_loss": [], "val_capacity_loss": []}

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")

    try:
        for epoch in range(n_epochs):
            current_lr = optimizer.param_groups[0]["lr"]
            train_logs = _run_epoch(
                train_data, model, edge_index, edge_attr, neighbors, optimizer, batch_size,
                lambda_state, lambda_move, lambda_capacity, train=True,
            )
            val_logs = _run_epoch(
                val_data, model, edge_index, edge_attr, neighbors, optimizer, batch_size,
                lambda_state, lambda_move, lambda_capacity, train=False,
            )
            if scheduler is not None:
                scheduler.step()

            history["train_loss"].append(train_logs["loss_total"])
            history["val_loss"].append(val_logs["loss_total"])
            history["train_state_loss"].append(train_logs["loss_state"])
            history["val_state_loss"].append(val_logs["loss_state"])
            history["train_move_loss"].append(train_logs["loss_move"])
            history["val_move_loss"].append(val_logs["loss_move"])
            history["train_capacity_loss"].append(train_logs["loss_capacity"])
            history["val_capacity_loss"].append(val_logs["loss_capacity"])

            if val_logs["loss_total"] < best_val_loss:
                best_val_loss = val_logs["loss_total"]
                best_state = copy.deepcopy(model.state_dict())

            print(
                f"epoch {epoch:3d} | lr={current_lr:.2e} | train {train_logs['loss_total']:.4f} "
                f"(state={train_logs['loss_state']:.4f} move={train_logs['loss_move']:.4f} "
                f"cap={train_logs['loss_capacity']:.4f}) | val {val_logs['loss_total']:.4f}"
            )
    except KeyboardInterrupt:
        print("Training interrupted; restoring best checkpoint.")

    model.load_state_dict(best_state)
    return model, history, best_val_loss
