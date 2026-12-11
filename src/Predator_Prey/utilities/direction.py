import torch

from Predator_Prey.utilities.data_reader import STAGE_NAMES

STAGE_ACTOR_CHANNEL = {"prey_move": 0, "pred_move": 1}

def _dst_was_snapshot_occupied(occ_channel, dst, eps=0.5):
    """True if `dst` is occupied (same species) in the pre-substep snapshot even
    though the ABM logged a move into it.

    The ABM moves agents one at a time and updates occupancy after each move, so
    this only happens when the agent on `dst` moved away earlier in the same
    substep. The model scores all moves in parallel on the snapshot, where `dst`
    is masked out, so its probability there is ~0 regardless of what it learned.
    Both metrics skip these events.
    """
    return bool(occ_channel[dst].item() > eps)


def _dest_probs_for_stage(model, x_before, edge_index, edge_attr, neighbors, stage_name):
    """Teacher-forced destination distribution (dest_head softmax over the Moore
    candidates) for one move stage. Uses plain softmax, no Gumbel sampling.
    """
    if stage_name == "prey_move":
        _, aux = model.prey_move.step(
            x_before, edge_index, edge_attr, neighbors,
            actor_channel=0, block_channel=0, hard=False, deterministic=True,
        )
    elif stage_name == "pred_move":
        _, aux = model.pred_move.step(
            x_before, edge_index, edge_attr, neighbors,
            actor_channel=1, block_channel=1, hard=False, deterministic=True,
        )
    else:
        raise ValueError(f"unknown move stage '{stage_name}'")
    return aux["dest_probs"]


def direction_metrics(model, micro_data, moves_dfs, edge_index, edge_attr, neighbors, stage_name):
    """Teacher-forced scores of the destinations logged by the ABM for `stage_name`
    (prey_move or pred_move) under the model's destination distribution, on the
    true pre-move state.

    Returns a dict with the mean over move events of:
      brier         multiclass Brier, sum_k (p_k - 1[k = dst])^2 over the K Moore
                    candidates (0 = perfect, 2 = all mass on a wrong cell)
      brier_uniform the same Brier for a uniform distribution over the free
                    candidates (not occupied by the same species in the snapshot),
                    i.e. a random walk reference
    and n_events.

    micro_data: (n_runs, T, N_SUBSTEPS, N, 3). moves_dfs: list of per-run
    DataFrames (step, stage, src, dst), same run order as micro_data.
    """
    stage_idx = STAGE_NAMES.index(stage_name)
    channel = STAGE_ACTOR_CHANNEL[stage_name]
    neighbor_idx, _, neighbor_mask = neighbors
    n_runs, T = micro_data.shape[0], micro_data.shape[1]

    model.eval()
    briers, briers_uniform = [], []

    with torch.no_grad():
        for r in range(n_runs):
            df = moves_dfs[r]
            stage_moves = df[df["stage"] == stage_name]
            if stage_moves.empty:
                continue

            for t in sorted(stage_moves["step"].unique()):
                t = int(t)
                if t >= T:
                    continue
                events = stage_moves[stage_moves["step"] == t]
                x_before = micro_data[r, t, stage_idx]
                actor_occ = x_before[:, channel]
                dest_probs = _dest_probs_for_stage(
                    model, x_before, edge_index, edge_attr, neighbors, stage_name
                )

                for src, dst in zip(events["src"].to_numpy(), events["dst"].to_numpy()):
                    src, dst = int(src), int(dst)
                    matches = (neighbor_idx[src] == dst).nonzero(as_tuple=True)[0]
                    if matches.numel() == 0:
                        continue  # dst is not a Moore neighbor of src (shouldn't happen)
                    if _dst_was_snapshot_occupied(actor_occ, dst):
                        continue
                    k_true = matches[0]

                    probs = dest_probs[src]
                    onehot = torch.zeros_like(probs)
                    onehot[k_true] = 1.0

                    briers.append(((probs - onehot) ** 2).sum().item())

                    legal = neighbor_mask[src] & (actor_occ[neighbor_idx[src]] < 0.5)
                    uniform = legal.float() / legal.float().sum().clamp_min(1.0)
                    briers_uniform.append(((uniform - onehot) ** 2).sum().item())

    def _mean(values):
        return sum(values) / len(values) if values else float("nan")

    return {
        "brier": _mean(briers),
        "brier_uniform": _mean(briers_uniform),
        "n_events": len(briers),
    }


def _chebyshev_distance_matrix(n_side, device):
    """Chebyshev distance between all pairs of grid cells, with the node indexing of
    build_bounded_grid_graph (node = x + y * n_side).
    """
    idx = torch.arange(n_side * n_side, device=device)
    x = (idx % n_side).float()
    y = (idx // n_side).float()
    dx = (x.unsqueeze(0) - x.unsqueeze(1)).abs()
    dy = (y.unsqueeze(0) - y.unsqueeze(1)).abs()
    return torch.maximum(dx, dy)


def hunting_kl_metric(
    model, micro_data, moves_dfs, edge_index, edge_attr, neighbors, n_side,
    radius, alpha=None, eps=1e-8,
):
    """Compare the model's destination distribution for pred_move with the
    distribution of the ABM hunting rule.

    Only events where the predator senses a prey are used:
      - alpha=None (nearest-prey reference): a prey not under another
        predator within `radius`. p_abm is uniform over the free neighbors
        closest to the nearest such prey.
      - alpha=float (ABM2, PredatorPreyModel_weighted.jl): a prey within
        `radius`. If a free neighbor holds a prey, p_abm is the normalized
        weighted_score over the reachable prey only (0 elsewhere); otherwise
        it is proportional to weighted_score over all free neighbors, or
        uniform if all scores are 0.

    Events whose destination was occupied in the snapshot are skipped (see
    _dst_was_snapshot_occupied).

    Returns KL(p_abm || model) = mean cross-entropy of the model dest_probs (not
    renormalized over the free neighbors) against p_abm minus the mean entropy
    of p_abm.
    """
    dist = _chebyshev_distance_matrix(n_side, micro_data.device)
    weight_matrix = None
    if alpha is not None:
        # self distance 0 -> 1, as in weighted_score
        eff_dist = dist.clamp_min(1.0)
        weight_matrix = torch.where(
            eff_dist <= radius,
            1.0 / eff_dist.pow(alpha),
            torch.zeros_like(dist),
        )

    stage_idx = STAGE_NAMES.index("pred_move")
    neighbor_idx, _, neighbor_mask = neighbors
    n_runs, T = micro_data.shape[0], micro_data.shape[1]

    model.eval()
    entropies, cross_entropies = [], []

    with torch.no_grad():
        for r in range(n_runs):
            df = moves_dfs[r]
            stage_moves = df[df["stage"] == "pred_move"]
            if stage_moves.empty:
                continue

            for t in sorted(stage_moves["step"].unique()):
                t = int(t)
                if t >= T:
                    continue
                events = stage_moves[stage_moves["step"] == t]
                x_before = micro_data[r, t, stage_idx]
                prey_occ = x_before[:, 0]
                predator_occ = x_before[:, 1]
                prey_mask = prey_occ > 0.5
                dest_probs = _dest_probs_for_stage(
                    model, x_before, edge_index, edge_attr, neighbors, "pred_move"
                )

                score_all = weight_matrix @ prey_occ if weight_matrix is not None else None

                for src, dst in zip(events["src"].to_numpy(), events["dst"].to_numpy()):
                    src, dst = int(src), int(dst)

                    if _dst_was_snapshot_occupied(predator_occ, dst):
                        continue

                    legal_mask = neighbor_mask[src] & (predator_occ[neighbor_idx[src]] < 0.5)
                    cand_k = legal_mask.nonzero(as_tuple=True)[0]
                    if cand_k.numel() == 0:
                        continue
                    cand_ids = neighbor_idx[src][cand_k]
                    eat_mask = prey_mask[cand_ids]

                    if score_all is None:
                        d_to_prey = torch.where(
                            prey_mask & (predator_occ < 0.5) & (dist[src] > 0), dist[src],
                            torch.full_like(dist[src], float("inf")),
                        )
                        target_dist = d_to_prey.min()
                        if not torch.isfinite(target_dist) or target_dist > radius:
                            continue  # nothing sensed -> random walk in the ABM
                        nearest_prey = (d_to_prey == target_dist).nonzero(as_tuple=True)[0]
                        cand_scores = -dist[cand_ids][:, nearest_prey].min(dim=1).values
                        cand_scores = cand_scores - cand_scores.max()  # <= 0, 0 at the best cells
                        cand_scores = (cand_scores >= -eps).float()  # indicator of the cells the ABM samples from
                    else:
                        sensed = ((dist[src] <= radius) & (dist[src] > 0) & prey_mask).any()
                        if not sensed:
                            continue
                        if eat_mask.any():
                            cand_scores = torch.where(
                                eat_mask, score_all[cand_ids], torch.zeros_like(score_all[cand_ids])
                            )
                        else:
                            cand_scores = score_all[cand_ids]

                    score_sum = cand_scores.sum()
                    if score_sum <= eps:
                        p_abm = torch.full_like(cand_scores, 1.0 / cand_scores.numel())
                    else:
                        p_abm = cand_scores / score_sum

                    p_model = dest_probs[src][cand_k].clamp_min(eps)
                    cross_entropy_val = -(p_abm * torch.log(p_model)).sum().item()
                    nonzero = p_abm > eps
                    entropy_val = -(p_abm[nonzero] * torch.log(p_abm[nonzero])).sum().item()

                    cross_entropies.append(cross_entropy_val)
                    entropies.append(entropy_val)

    if not cross_entropies:
        return float("nan")
    return (sum(cross_entropies) - sum(entropies)) / len(cross_entropies)
