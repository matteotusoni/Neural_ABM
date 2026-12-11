from Predator_Prey.models.gnn import PredatorPreyGNN, build_local_candidates
from Predator_Prey.models.graph import build_bounded_grid_graph, build_grid_coords


def model_initialization(args, device):
    """Build two graphs on the same grid:
    - a sensing graph (radius = sensing_radius) for the encoder message passing;
    - a movement candidate table (radius 1, Moore neighbors) for where an agent
      can step in one substep.
    """
    n_side = args.griddim
    n_nodes = n_side * n_side

    sensing_radius = max(1, int(getattr(args, "sensing_radius", 2)))
    sensing_edge_index, sensing_edge_attr = build_bounded_grid_graph(
        n_side, n_side, device, radius=sensing_radius,
    )

    move_edge_index, move_edge_attr = build_bounded_grid_graph(
        n_side, n_side, device, radius=1,
    )
    neighbors = build_local_candidates(move_edge_index, move_edge_attr, n_nodes, device)

    coords = build_grid_coords(n_side, n_side, device=device, normalize=True)

    model = PredatorPreyGNN(
        node_dim=3,
        edge_dim=2,
        hidden_dim=args.hidden_dim,
        tau=args.rollout_tau,
        hunger_norm=float(getattr(args, "hunger_death_threshold", 6)),
        prey_reproduce=float(getattr(args, "prey_reproduce", 0.2)),
    ).to(device)

    print("\nsensing edge_index shape:", sensing_edge_index.shape)
    print("movement neighbor table shape:", neighbors[0].shape)

    return model, sensing_edge_index, sensing_edge_attr, neighbors, coords
