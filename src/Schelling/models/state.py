import torch

from Schelling.models.graph import build_bounded_grid_graph


def group_id_from_state(x):
    """Per-node group id: 0 if empty, else 1..ngroups."""
    occ = x[:, 0] > 0.5
    if x.shape[-1] <= 1:
        return torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    group_id = x[:, 1:].argmax(dim=-1).long() + 1
    return torch.where(occ, group_id, torch.zeros_like(group_id))


def infer_actions(x_t, x_tp1):
    """1 for agents that left their cell between t and t+1."""
    gid_t = group_id_from_state(x_t)
    gid_tp1 = group_id_from_state(x_tp1)
    occ_t = x_t[:, 0] > 0.5
    occ_tp1 = x_tp1[:, 0] > 0.5
    left = occ_t & ((~occ_tp1) | (gid_tp1 != gid_t))
    return left.long()


def schelling_neighbors(n_nodes, device="cpu"):
    """Radius-1 neighborhood used by the standard Schelling rule."""
    griddim = int(round(n_nodes ** 0.5))
    edge_index, _ = build_bounded_grid_graph(griddim, griddim, device, radius=1)
    return edge_index


def neighbor_counts(x_t, edge_index, edge_weights=None):
    """(same, different, occupied) neighbor counts per node, optionally weighted per edge."""
    i, j = edge_index
    group_id = group_id_from_state(x_t)
    occupied = x_t[:, 0] > 0.5

    both_occupied = occupied[i] & occupied[j]
    same_edge = (group_id[i] == group_id[j]) & both_occupied
    diff_edge = (group_id[i] != group_id[j]) & both_occupied

    def count(edge_mask):
        values = edge_mask.float()
        if edge_weights is not None:
            values = values * edge_weights
        out = torch.zeros(x_t.size(0), dtype=torch.float32, device=x_t.device)
        return out.scatter_add_(0, i, values)

    return count(same_edge), count(diff_edge), count(both_occupied)
