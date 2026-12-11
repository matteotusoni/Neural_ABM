import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add


def build_local_candidates(edge_index, edge_attr, n_nodes, device):
    """Group directed edges by source node into a padded (N, K) neighbor table,
    K = max out-degree. `neighbor_idx` is -1 for padding. Moves are scored only
    over a node's neighbors, not over all N nodes.
    """
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    attrs = edge_attr.tolist()

    per_node_dst = [[] for _ in range(n_nodes)]
    per_node_attr = [[] for _ in range(n_nodes)]
    for s, d, a in zip(src, dst, attrs):
        per_node_dst[s].append(d)
        per_node_attr[s].append(a)

    K = max((len(v) for v in per_node_dst), default=0)
    edge_dim = edge_attr.size(-1)

    neighbor_idx = torch.full((n_nodes, K), -1, dtype=torch.long, device=device)
    neighbor_attr = torch.zeros((n_nodes, K, edge_dim), dtype=torch.float32, device=device)
    neighbor_mask = torch.zeros((n_nodes, K), dtype=torch.bool, device=device)

    for node in range(n_nodes):
        dsts = per_node_dst[node]
        if not dsts:
            continue
        a = per_node_attr[node]
        neighbor_idx[node, : len(dsts)] = torch.tensor(dsts, dtype=torch.long, device=device)
        neighbor_attr[node, : len(dsts)] = torch.tensor(a, dtype=torch.float32, device=device)
        neighbor_mask[node, : len(dsts)] = True

    return neighbor_idx, neighbor_attr, neighbor_mask


class Encoder(nn.Module):
    """One-hop message passing, shared by all stage submodels. The edges already
    cover the sensing radius (see build_bounded_grid_graph), so one hop is enough.
    """

    def __init__(self, node_dim, edge_dim, hidden_dim):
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

    def forward(self, x, edge_index, edge_attr):
        i, j = edge_index
        m_ij = self.phi(torch.cat([x[i], x[j], edge_attr], dim=-1))
        m_i = scatter_add(m_ij, i, dim=0, dim_size=x.size(0))
        h = torch.cat([m_i, x], dim=-1)
        return self.node_proj(h)


class MoveStageModel(nn.Module):
    """Local move model for one movement substep (prey_move or pred_move).

    Two heads: `move_head` (sigmoid, does the agent move) and `dest_head`
    (softmax over the neighbor candidates, where it goes). A single softmax over
    stay + K candidates trained with Gumbel-softmax gave a noisy move/stay signal
    and trained worse. If two nodes send mass to the same neighbor, the incoming
    mass is rescaled so it never exceeds 1.

    learn_destination=False (prey_move): destination is uniform over legal
    neighbors, as in the ABM where prey pick rand(rng, free_nbrs).

    learn_move_gate=False: move probability is `has_legal`. In both ABMs an agent
    only stays when it has no free neighbor.
    """

    def __init__(self, node_dim, edge_dim, hidden_dim, tau=1.0, learn_destination=True, learn_move_gate=True):
        super().__init__()
        self.tau = tau
        self.learn_destination = learn_destination
        self.learn_move_gate = learn_move_gate
        if learn_destination or learn_move_gate:
            self.encoder = Encoder(node_dim, edge_dim, hidden_dim)
        if learn_move_gate:
            self.move_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1),
            )
        if learn_destination:
            self.dest_head = nn.Sequential(
                nn.Linear(2 * hidden_dim + edge_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1),
            )

    def encode(self, x, edge_index, edge_attr):
        return self.encoder(x, edge_index, edge_attr)

    def step(
        self,
        x,
        edge_index,
        edge_attr,
        neighbors,
        actor_channel,
        block_channel=None,
        hard=False,
        deterministic=False,
    ):
        """One move substep for the species in `actor_channel`. A destination is legal
        if `block_channel` (default: `actor_channel`) is 0 there, i.e. no stacking
        within a species; a predator can still move onto a prey.
        """
        if block_channel is None:
            block_channel = actor_channel

        h = self.encode(x, edge_index, edge_attr) if (self.learn_destination or self.learn_move_gate) else None
        neighbor_idx, neighbor_attr, neighbor_mask = neighbors
        n_nodes, k = neighbor_idx.shape
        safe_idx = neighbor_idx.clamp(min=0)

        occ_at_dst = x[:, block_channel][safe_idx]
        legal_mask = neighbor_mask & (occ_at_dst < 0.5)
        has_legal = legal_mask.any(dim=-1)

        if self.learn_move_gate:
            move_logit = self.move_head(h).squeeze(-1)
            move_logit = torch.nan_to_num(move_logit, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
            move_prob = torch.sigmoid(move_logit)
        else:
            # the ABM always moves when there is a free neighbor
            move_prob = has_legal.float()
        # no legal neighbor -> no move
        effective_move_prob = torch.where(has_legal, move_prob, torch.zeros_like(move_prob))

        if self.learn_destination:
            h_i = h.unsqueeze(1).expand(n_nodes, k, h.size(-1))
            h_j = h[safe_idx]
            dest_scores = self.dest_head(torch.cat([h_i, h_j, neighbor_attr], dim=-1)).squeeze(-1)
            dest_scores = torch.nan_to_num(dest_scores, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
            dest_scores = dest_scores.masked_fill(~legal_mask, -1e9)
            # rows with no legal destination would give NaN in the softmax; use a
            # uniform row instead (their move mass is already 0)
            safe_scores = torch.where(has_legal.unsqueeze(-1), dest_scores, torch.zeros_like(dest_scores))

            if deterministic:
                dest_probs = F.softmax(safe_scores / max(self.tau, 1e-6), dim=-1)
            else:
                dest_probs = F.gumbel_softmax(safe_scores, tau=max(self.tau, 1e-6), hard=hard, dim=-1)
            dest_probs = dest_probs * legal_mask.float()
        else:
            # uniform over free neighbors, as rand(rng, free_nbrs) in the ABM
            legal_count = legal_mask.sum(dim=-1, keepdim=True).clamp_min(1)
            dest_probs = legal_mask.float() / legal_count

        actor_mass = x[:, actor_channel]
        move_mass = actor_mass * effective_move_prob
        transport_raw = move_mass.unsqueeze(-1) * dest_probs  # (N, K) mass proposed per candidate

        flat_dest = neighbor_idx.reshape(-1)
        flat_transport = transport_raw.reshape(-1)
        valid = flat_dest >= 0

        incoming_raw = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
        incoming_raw.scatter_add_(0, flat_dest.clamp(min=0)[valid], flat_transport[valid])
        scale = torch.clamp(1.0 / incoming_raw.clamp_min(1e-8), max=1.0)
        scale_per_edge = torch.where(
            neighbor_idx >= 0, scale[safe_idx], torch.ones_like(transport_raw)
        )
        transport = transport_raw * scale_per_edge

        accepted_out = transport.sum(dim=-1)

        incoming_mass = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
        flat_transport_final = transport.reshape(-1)
        incoming_mass.scatter_add_(0, flat_dest.clamp(min=0)[valid], flat_transport_final[valid])

        # mass that didn't leave (including mass rejected by the capacity rescale)
        # stays on the cell
        next_actor_mass = actor_mass - accepted_out + incoming_mass

        x_next = x.clone()
        x_next[:, actor_channel] = next_actor_mass

        aux = {
            "h": h,
            "move_prob": move_prob,
            "stay_prob": 1.0 - move_prob,
            "dest_probs": dest_probs,
            "transport": transport,
            "incoming_mass": incoming_mass,
            "next_actor_mass": next_actor_mass,
        }
        return x_next, aux


class BirthStageModel(nn.Module):
    """Local birth model for one reproduction substep (prey_birth or pred_birth).
    The parent stays and may place a child in an empty neighbor, so mass is added
    at the destination and not removed from the source.

    There is no per-parent label: when several neighbors could be the parent of
    a new cell, the snapshots don't say which one reproduced. This stage is
    trained only through the state reconstruction loss.

    The destination is uniform over empty neighbors, as in the ABM
    (prey_birth_step! / pred_birth_step!).

    fixed_birth_rate: use a constant birth probability instead of `birth_head`
    (e.g. 0 for pred_birth when pred_reproduce = 0).
    """

    def __init__(self, node_dim, edge_dim, hidden_dim, fixed_birth_rate=None):
        super().__init__()
        self.fixed_birth_rate = fixed_birth_rate
        if fixed_birth_rate is None:
            self.encoder = Encoder(node_dim, edge_dim, hidden_dim)
            self.birth_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1),
            )

    def encode(self, x, edge_index, edge_attr):
        return self.encoder(x, edge_index, edge_attr)

    def step(
        self,
        x,
        edge_index,
        edge_attr,
        neighbors,
        actor_channel,
        block_channel=None,
        hard=False,
        deterministic=False,
    ):
        if block_channel is None:
            block_channel = actor_channel

        neighbor_idx, neighbor_attr, neighbor_mask = neighbors
        n_nodes, k = neighbor_idx.shape
        safe_idx = neighbor_idx.clamp(min=0)

        occ_at_dst = x[:, block_channel][safe_idx]
        legal_mask = neighbor_mask & (occ_at_dst < 0.5)
        has_legal = legal_mask.any(dim=-1)

        if self.fixed_birth_rate is None:
            h = self.encode(x, edge_index, edge_attr)
            birth_logit = self.birth_head(h).squeeze(-1)
            birth_logit = torch.nan_to_num(birth_logit, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
            birth_prob = torch.sigmoid(birth_logit)
        else:
            h = None
            birth_prob = x.new_full((n_nodes,), self.fixed_birth_rate)
        effective_birth_prob = torch.where(has_legal, birth_prob, torch.zeros_like(birth_prob))

        # uniform over empty neighbors, as rand(rng, empty_nbrs) in the ABM
        legal_count = legal_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        dest_probs = legal_mask.float() / legal_count

        parent_mass = x[:, actor_channel]
        birth_mass = parent_mass * effective_birth_prob
        proposed = birth_mass.unsqueeze(-1) * dest_probs

        flat_dest = neighbor_idx.reshape(-1)
        flat_proposed = proposed.reshape(-1)
        valid = flat_dest >= 0

        incoming_raw = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
        incoming_raw.scatter_add_(0, flat_dest.clamp(min=0)[valid], flat_proposed[valid])
        scale = torch.clamp(1.0 / incoming_raw.clamp_min(1e-8), max=1.0)
        scale_per_edge = torch.where(neighbor_idx >= 0, scale[safe_idx], torch.ones_like(proposed))
        accepted = proposed * scale_per_edge

        new_mass = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
        new_mass.scatter_add_(0, flat_dest.clamp(min=0)[valid], accepted.reshape(-1)[valid])

        next_actor_mass = parent_mass + new_mass

        x_next = x.clone()
        x_next[:, actor_channel] = next_actor_mass

        aux = {"h": h, "birth_prob": birth_prob, "dest_probs": dest_probs, "new_mass": new_mass}
        return x_next, aux


class DeathStageModel(nn.Module):
    """Starvation death for the pred_death substep, trained with BCE on
    (predator before > 0, predator after == 0) at the same node.

    fixed_threshold: replace `death_head` with a sigmoid on the hunger channel
    around 1.0. The ABM kills a predator when hunger > hunger_death_threshold and
    the hunger channel is normalized by that threshold. A sigmoid is used instead
    of a step so gradients can flow during macro fine-tuning; `sharpness` sets
    how close it is to the step.

    disabled=True: death_prob is always 0 and the stage has no parameters.
    """

    def __init__(
        self, node_dim, edge_dim, hidden_dim,
        fixed_threshold=None, sharpness=30.0, hunger_channel=2, disabled=False,
    ):
        super().__init__()
        self.fixed_threshold = fixed_threshold
        self.sharpness = sharpness
        self.hunger_channel = hunger_channel
        self.disabled = disabled
        if not disabled and fixed_threshold is None:
            self.encoder = Encoder(node_dim, edge_dim, hidden_dim)
            self.death_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1),
            )

    def encode(self, x, edge_index, edge_attr):
        return self.encoder(x, edge_index, edge_attr)

    def step(self, x, edge_index, edge_attr, actor_channel=1):
        if self.disabled:
            h = None
            death_prob = x.new_zeros(x.size(0))
        else:
            if self.fixed_threshold is None:
                h = self.encode(x, edge_index, edge_attr)
                death_logit = self.death_head(h).squeeze(-1)
            else:
                h = None
                death_logit = self.sharpness * (x[:, self.hunger_channel] - self.fixed_threshold)
            death_logit = torch.nan_to_num(death_logit, nan=0.0, posinf=20.0, neginf=-20.0).clamp(-20.0, 20.0)
            death_prob = torch.sigmoid(death_logit)

        x_next = x.clone()
        x_next[:, actor_channel] = x[:, actor_channel] * (1.0 - death_prob)

        aux = {"h": h, "death_prob": death_prob}
        return x_next, aux


class PredatorPreyGNN(nn.Module):
    """The 5 stage submodels composed into one ABM step, in the same order as the
    Julia ABM: prey_move -> prey_birth -> pred_move (with predation) ->
    pred_death -> pred_birth.
    """

    def __init__(self, node_dim=3, edge_dim=2, hidden_dim=64, tau=1.0, hunger_norm=6.0, prey_reproduce=0.2):
        super().__init__()
        self.hunger_norm = hunger_norm
        self.prey_move = MoveStageModel(
            node_dim, edge_dim, hidden_dim, tau=tau, learn_destination=False, learn_move_gate=False,
        )
        self.prey_birth = BirthStageModel(node_dim, edge_dim, hidden_dim, fixed_birth_rate=prey_reproduce)
        self.pred_move = MoveStageModel(node_dim, edge_dim, hidden_dim, tau=tau, learn_move_gate=False)
        # starvation death is disabled: predators never die
        self.pred_death = DeathStageModel(node_dim, edge_dim, hidden_dim, disabled=True)
        self.pred_birth = BirthStageModel(node_dim, edge_dim, hidden_dim, fixed_birth_rate=0.0)

    def pred_move_and_eat(self, x, edge_index, edge_attr, neighbors, hard=False, deterministic=False):
        """Predator move stage followed by predation. Prey mass on a cell is eaten in
        proportion to the predator mass that ends up there. Hunger moves with the
        predator mass (mass-weighted average), resets to 0 where it ate and grows by
        one step otherwise; cells without a predator have hunger 0. Same as
        pred_move_step! in the Julia ABMs.
        """
        x_after_move, move_aux = self.pred_move.step(
            x, edge_index, edge_attr, neighbors,
            actor_channel=1, block_channel=1, hard=hard, deterministic=deterministic,
        )

        neighbor_idx, _, _ = neighbors
        transport = move_aux["transport"]  # (N, K)
        hunger_before = x[:, 2]
        predator_before = x[:, 1]
        stay_mass = predator_before - transport.sum(dim=-1)

        flat_dest = neighbor_idx.reshape(-1)
        valid = flat_dest >= 0
        carried = (transport * hunger_before.unsqueeze(-1)).reshape(-1)
        incoming_hunger_mass = torch.zeros_like(hunger_before)
        incoming_hunger_mass.scatter_add_(0, flat_dest.clamp(min=0)[valid], carried[valid])

        predator_after_move = x_after_move[:, 1]
        total_hunger_mass = stay_mass * hunger_before + incoming_hunger_mass
        hunger_after_transport = total_hunger_mass / predator_after_move.clamp_min(1e-6)

        predator_presence = predator_after_move.clamp(0.0, 1.0)
        eaten_fraction = predator_presence
        prey_before = x[:, 0]
        prey_next = prey_before * (1.0 - eaten_fraction)

        # a predator eats if there was a prey on its cell; no predator -> hunger 0
        ate = prey_before.clamp(0.0, 1.0)
        increment = 1.0 / self.hunger_norm
        hunger_next = predator_presence * (1.0 - ate) * (hunger_after_transport + increment)

        x_next = x_after_move.clone()
        x_next[:, 0] = prey_next
        x_next[:, 2] = hunger_next

        aux = dict(move_aux)
        aux["eaten_fraction"] = eaten_fraction
        return x_next, aux

    def rollout_step(self, x, edge_index, edge_attr, move_neighbors, hard=False, deterministic=False):
        x1, aux_prey_move = self.prey_move.step(
            x, edge_index, edge_attr, move_neighbors,
            actor_channel=0, block_channel=0, hard=hard, deterministic=deterministic,
        )
        x2, aux_prey_birth = self.prey_birth.step(
            x1, edge_index, edge_attr, move_neighbors,
            actor_channel=0, block_channel=0, hard=hard, deterministic=deterministic,
        )
        x3, aux_pred_move = self.pred_move_and_eat(
            x2, edge_index, edge_attr, move_neighbors, hard=hard, deterministic=deterministic,
        )
        x4, aux_pred_death = self.pred_death.step(x3, edge_index, edge_attr, actor_channel=1)
        x5, aux_pred_birth = self.pred_birth.step(
            x4, edge_index, edge_attr, move_neighbors,
            actor_channel=1, block_channel=1, hard=hard, deterministic=deterministic,
        )

        stage_states = [x, x1, x2, x3, x4, x5]
        stage_auxs = {
            "prey_move": aux_prey_move,
            "prey_birth": aux_prey_birth,
            "pred_move": aux_pred_move,
            "pred_death": aux_pred_death,
            "pred_birth": aux_pred_birth,
        }
        return stage_states, stage_auxs

    def rollout(self, x0, edge_index, edge_attr, move_neighbors, steps, hard=False, deterministic=False):
        xs = [x0]
        auxs = []
        x = x0
        for _ in range(steps):
            stage_states, stage_auxs = self.rollout_step(
                x, edge_index, edge_attr, move_neighbors, hard=hard, deterministic=deterministic,
            )
            x = stage_states[-1]
            xs.append(x)
            auxs.append(stage_auxs)
        return xs, auxs


def infer_move_actions(actor_before, actor_after_same_cell_mass):
    """Per-node label: 1 if the agent on an occupied cell moved or died between the
    before/after snapshots of a stage. Not valid for birth, where the event
    happens on a neighbor cell.
    """
    occupied = actor_before > 0.5
    left = occupied & (actor_after_same_cell_mass < 0.5)
    return left.float()


infer_death_actions = infer_move_actions


def move_supervision_loss(stay_prob, actions_left, occupied):
    """BCE of (1 - stay_prob) against actions_left (1 = the agent at i left), only
    on occupied cells. Also used for the death gate with stay_prob = 1 - death_prob.
    """
    move_prob = (1.0 - stay_prob).clamp(1e-6, 1 - 1e-6)
    target = actions_left
    loss = F.binary_cross_entropy(move_prob, target, reduction="none")
    return (loss * occupied.float()).sum() / occupied.float().sum().clamp_min(1.0)


def capacity_loss(channel_next):
    return torch.relu(channel_next - 1.0).pow(2).mean()


def state_reconstruction_loss(pred_channel, true_channel):
    return F.mse_loss(pred_channel, true_channel)
