import copy
import random

import torch
import torch.nn as nn

from Schelling.models.gnn import total_one_step_loss
from Schelling.models.state import infer_actions

LOSS_WEIGHT_KEYS = [
    "lambda_state",
    "lambda_move",
    "lambda_capacity",
    "lambda_mass",
    "lambda_group_mass",
    "lambda_consistency",
]

# Log key -> history key suffix ("train_<suffix>" / "val_<suffix>").
HISTORY_KEYS = {
    "loss_total": "loss",
    "loss_state": "state_loss",
    "loss_move": "move_loss",
    "loss_capacity": "capacity_loss",
    "loss_mass": "mass_loss",
    "loss_group_mass": "group_mass_loss",
    "loss_consistency": "consistency_loss",
}


def _empty_logs():
    return {key: 0.0 for key in HISTORY_KEYS}


def _average_logs(total_logs, count):
    return {key: value / max(count, 1) for key, value in total_logs.items()}


def _all_finite_tensors(tensors):
    return all(tensor is None or torch.isfinite(tensor).all() for tensor in tensors)


def _step_loss(model, x_t, x_tp1, edge_index, edge_attr, coords, loss_weights):
    _, aux = model.step(x_t, edge_index, edge_attr, coords, hard=False)
    return total_one_step_loss(
        x_t=x_t,
        x_tp1=x_tp1,
        aux=aux,
        actions=infer_actions(x_t, x_tp1),
        **loss_weights,
    )


def evaluate(data, model, edge_index, edge_attr, coords, loss_weights):
    model.eval()
    total_logs = _empty_logs()
    count = 0

    with torch.no_grad():
        for r in range(data.shape[0]):
            for t in range(data.shape[1] - 1):
                _, logs = _step_loss(model, data[r, t], data[r, t + 1], edge_index, edge_attr, coords, loss_weights)
                for key in total_logs:
                    total_logs[key] += logs[key]
                count += 1

    return _average_logs(total_logs, count)


def train_epoch(data, model, edge_index, edge_attr, coords, optimizer, loss_weights, batch_size=32):
    model.train()

    pairs = [(r, t) for r in range(data.shape[0]) for t in range(data.shape[1] - 1)]
    random.shuffle(pairs)

    total_logs = _empty_logs()
    total_batches = 0

    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        optimizer.zero_grad()
        batch_loss = 0.0
        batch_logs = _empty_logs()

        try:
            for r, t in batch:
                loss, logs = _step_loss(
                    model, data[r, t], data[r, t + 1], edge_index, edge_attr, coords, loss_weights
                )
                batch_loss = batch_loss + loss
                for key in batch_logs:
                    batch_logs[key] += logs[key]
        except RuntimeError as exc:
            if "Non-finite values detected" not in str(exc):
                raise
            print(f"Skipping batch {i // batch_size}: {exc}")
            optimizer.zero_grad(set_to_none=True)
            optimizer.state.clear()
            continue

        batch_loss = batch_loss / len(batch)
        if not torch.isfinite(batch_loss):
            print(f"Skipping batch {i // batch_size}: non-finite batch loss")
            optimizer.zero_grad(set_to_none=True)
            continue

        batch_loss.backward()

        if not _all_finite_tensors(param.grad for param in model.parameters()):
            print(f"Skipping batch {i // batch_size}: non-finite gradients")
            optimizer.zero_grad(set_to_none=True)
            optimizer.state.clear()
            continue

        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        previous_state = copy.deepcopy(model.state_dict())
        optimizer.step()

        if not _all_finite_tensors(param.data for param in model.parameters()):
            print(f"Reverting batch {i // batch_size}: optimizer produced non-finite parameters")
            model.load_state_dict(previous_state)
            optimizer.zero_grad(set_to_none=True)
            optimizer.state.clear()
            continue

        for key in total_logs:
            total_logs[key] += batch_logs[key] / len(batch)
        total_batches += 1

    return _average_logs(total_logs, total_batches)


def train(
    train_data,
    val_data,
    model,
    edge_index,
    edge_attr,
    coords,
    loss_weights,
    n_epochs=50,
    lr=1e-3,
    batch_size=32,
    lr_schedule="cosine",
    lr_min_factor=0.01,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = None
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=n_epochs, eta_min=lr * lr_min_factor
        )

    best_val_loss = float("inf")
    best_state = None

    history = {
        f"{split}_{suffix}": []
        for suffix in HISTORY_KEYS.values()
        for split in ("train", "val")
    }

    print("\n===== START ONE-STEP TRANSITION TRAINING =====\n")

    try:
        for epoch in range(n_epochs):
            train_logs = train_epoch(
                train_data, model, edge_index, edge_attr, coords, optimizer, loss_weights,
                batch_size=batch_size,
            )
            val_logs = evaluate(val_data, model, edge_index, edge_attr, coords, loss_weights)
            current_lr = optimizer.param_groups[0]["lr"]
            if scheduler is not None:
                scheduler.step()

            for key, suffix in HISTORY_KEYS.items():
                history[f"train_{suffix}"].append(train_logs[key])
                history[f"val_{suffix}"].append(val_logs[key])

            print(
                f"Epoch {epoch:03d} | lr={current_lr:.2e} | "
                f"Train total={train_logs['loss_total']:.6f} "
                f"(state={train_logs['loss_state']:.4f}, move={train_logs['loss_move']:.4f}, "
                f"cap={train_logs['loss_capacity']:.4f}, cons={train_logs['loss_consistency']:.4f}) | "
                f"Val total={val_logs['loss_total']:.6f} "
                f"(state={val_logs['loss_state']:.4f}, move={val_logs['loss_move']:.4f}, "
                f"cap={val_logs['loss_capacity']:.4f}, cons={val_logs['loss_consistency']:.4f})"
            )

            if val_logs["loss_total"] < best_val_loss:
                best_val_loss = val_logs["loss_total"]
                best_state = copy.deepcopy(model.state_dict())

    except KeyboardInterrupt:
        print(f"\n\nTraining interrupted at epoch {epoch}. "
              f"Restoring best model (val_loss={best_val_loss:.6f})...")

    print("\n===== TRAINING FINISHED =====")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_val_loss
