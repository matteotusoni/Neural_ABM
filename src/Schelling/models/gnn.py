import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add


class GNN_ABM_Rollout(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int,
    ):
        super().__init__()

        self.phi = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.node_proj = nn.Sequential(
            nn.Linear(hidden_dim + node_dim, hidden_dim),
            nn.ReLU(),
        )

        self.move_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, x, edge_index, edge_attr):
        i, j = edge_index
        m_ij = self.phi(torch.cat([x[i], x[j], edge_attr], dim=-1))
        m_i = scatter_add(m_ij, i, dim=0, dim_size=x.size(0))
        h = torch.cat([m_i, x], dim=-1)
        return self.node_proj(h)

    def compute_move_probs(self, x, h):
        occ = x[:, 0:1]
        move_logits = self.move_head(h)
        move_logits = torch.nan_to_num(move_logits, nan=0.0, posinf=20.0, neginf=-20.0)
        move_logits = move_logits.clamp(-20.0, 20.0)
        move_prob = torch.sigmoid(move_logits)
        move_mass = move_prob * occ
        return move_logits, move_prob, move_mass

    @staticmethod
    def _check_finite(tensor, name):
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite values detected in {name}")

    def step(self, x, edge_index, edge_attr, coords, hard=False):
        """One mean-field ABM step: local learned move decision, uniform global destination.

        Each agent's move probability comes from its radius-`radius` neighborhood
        (move_head). Movers land uniformly on the free capacity of the whole grid,
        as in the ABM's move_agent_single!, so every cell j receives the expected
        share M * cap_j / E of the moving mass (M = total moving mass,
        cap_j = 1 - occ_j, E = sum_j cap_j). This is the expectation of the
        sequential ABM, has no contested cells while M <= E, and costs O(N).
        If M > E, all moves are scaled down by E / M so no cell exceeds one agent.
        The step is deterministic and does not use coords or hard.
        """
        h = self.encode(x, edge_index, edge_attr)
        self._check_finite(h, "h")

        move_logits, move_prob, move_mass = self.compute_move_probs(x, h)
        self._check_finite(move_logits, "move_logits")
        self._check_finite(move_prob, "move_probs")

        occ = x[:, 0].clamp(0.0, 1.0)
        groups = x[:, 1:]
        capacity = 1.0 - occ

        total_capacity = capacity.sum()
        total_moving = move_mass.sum()
        move_scale = torch.clamp(total_capacity / total_moving.clamp_min(1e-8), max=1.0)
        landing_share = capacity / total_capacity.clamp_min(1e-8)

        out_fraction = move_prob * move_scale
        occ_out = occ * out_fraction.squeeze(-1)
        groups_out = groups * out_fraction

        occ_next = occ - occ_out + landing_share * occ_out.sum()
        groups_next = groups - groups_out + landing_share.unsqueeze(-1) * groups_out.sum(dim=0, keepdim=True)
        self._check_finite(occ_next, "occ_next")
        self._check_finite(groups_next, "groups_next")

        x_next = torch.cat([occ_next.unsqueeze(-1), groups_next], dim=-1)

        aux = {
            "h": h,
            "move_logits": move_logits,
            "move_probs": move_prob,
            "move_mass": move_mass,
            "move_scale": move_scale,
            "landing_share": landing_share,
            "occ_next": occ_next,
            "groups_next": groups_next,
        }
        return x_next, aux

    def rollout(
        self,
        x0,
        edge_index,
        edge_attr,
        coords,
        steps,
        hard=False,
        project_exact_count=False,
        target_occupied_count=None,
    ):
        xs = [x0]
        auxs = []
        x = x0

        if project_exact_count and target_occupied_count is None:
            target_occupied_count = int(round(float(x0[:, 0].sum().item())))

        for _ in range(steps):
            x, aux = self.step(x, edge_index, edge_attr, coords, hard=hard)
            if project_exact_count:
                x = project_state_exact_count(
                    x,
                    target_occupied_count=target_occupied_count,
                )
            xs.append(x)
            auxs.append(aux)

        return xs, auxs

    def forward(self, x, edge_index, edge_attr):
        h = self.encode(x, edge_index, edge_attr)
        move_logits, _, _ = self.compute_move_probs(x, h)
        return move_logits


def project_state_exact_count(x, target_occupied_count=None):
    """Project a soft state onto exactly K occupied cells.

    This is useful for evaluation rollouts: training can remain soft and
    differentiable, while qualitative rollouts can preserve the exact agent
    count from the initial condition.
    """
    occ = x[:, 0]
    n_nodes = x.size(0)

    if target_occupied_count is None:
        target_occupied_count = int(round(float(occ.sum().item())))
    target_occupied_count = max(0, min(int(target_occupied_count), n_nodes))

    projected_occ = torch.zeros_like(occ)
    projected_groups = torch.zeros_like(x[:, 1:])

    if target_occupied_count == 0:
        return torch.cat([projected_occ.unsqueeze(-1), projected_groups], dim=-1)

    keep_idx = torch.topk(occ, k=target_occupied_count).indices
    projected_occ[keep_idx] = 1.0

    if x.size(1) > 1:
        group_idx = x[:, 1:].argmax(dim=-1)
        projected_groups[keep_idx, group_idx[keep_idx]] = 1.0

    return torch.cat([projected_occ.unsqueeze(-1), projected_groups], dim=-1)


def capacity_loss(x_next):
    return torch.relu(x_next[:, 0] - 1.0).pow(2).mean()


def mass_conservation_loss(x, x_next):
    return (x[:, 0].sum() - x_next[:, 0].sum()).pow(2)


def group_mass_conservation_loss(x, x_next):
    return (x[:, 1:].sum(dim=0) - x_next[:, 1:].sum(dim=0)).pow(2).mean()


def state_reconstruction_loss(x_pred, x_true):
    occ_loss = F.mse_loss(x_pred[:, 0], x_true[:, 0])
    grp_loss = F.mse_loss(x_pred[:, 1:], x_true[:, 1:])
    return occ_loss + grp_loss


def state_consistency_loss(x_pred):
    occ = x_pred[:, 0]
    groups_sum = x_pred[:, 1:].sum(dim=1)
    return (occ - groups_sum).pow(2).mean()


def move_supervision_loss(move_logits, actions, occupied):
    loss = F.binary_cross_entropy_with_logits(
        move_logits.squeeze(-1),
        actions.float(),
        reduction="none",
    )
    loss = loss * occupied.float()
    return loss.mean()


def total_one_step_loss(
    x_t,
    x_tp1,
    aux,
    actions,
    lambda_state=1.0,
    lambda_move=1.0,
    lambda_capacity=10.0,
    lambda_mass=5.0,
    lambda_group_mass=5.0,
    lambda_consistency=1.0,
):
    x_pred = torch.cat([aux["occ_next"].unsqueeze(-1), aux["groups_next"]], dim=-1)
    occupied = x_t[:, 0]

    loss_state = state_reconstruction_loss(x_pred, x_tp1)
    loss_move = move_supervision_loss(aux["move_logits"], actions, occupied)
    loss_cap = capacity_loss(x_pred)
    loss_mass = mass_conservation_loss(x_t, x_pred)
    loss_group = group_mass_conservation_loss(x_t, x_pred)
    loss_consistency = state_consistency_loss(x_pred)

    total = (
        lambda_state * loss_state
        + lambda_move * loss_move
        + lambda_capacity * loss_cap
        + lambda_mass * loss_mass
        + lambda_group_mass * loss_group
        + lambda_consistency * loss_consistency
    )

    logs = {
        "loss_state": float(loss_state.item()),
        "loss_move": float(loss_move.item()),
        "loss_capacity": float(loss_cap.item()),
        "loss_mass": float(loss_mass.item()),
        "loss_group_mass": float(loss_group.item()),
        "loss_consistency": float(loss_consistency.item()),
        "loss_total": float(total.item()),
    }
    return total, logs
