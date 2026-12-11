from Schelling.models.graph import build_bounded_grid_graph, build_grid_coords
from Schelling.models.gnn import GNN_ABM_Rollout


def build_model(ngroups, hidden_dim, device):
    return GNN_ABM_Rollout(
        node_dim=1 + ngroups,
        edge_dim=2,
        hidden_dim=hidden_dim,
    ).to(device)


def build_graph(griddim, radius, device):
    """GNN message-passing graph; its radius follows the weighted ABM's --radius."""
    return build_bounded_grid_graph(griddim, griddim, device, radius=max(1, radius))


def model_initialization(args, device):
    model = build_model(args.ngroups, args.hidden_dim, device)
    edge_index, edge_attr = build_graph(args.griddim, args.radius, device)
    coords = build_grid_coords(args.griddim, args.griddim, device=device, normalize=True)

    print("\nedge_index shape:", edge_index.shape)
    print("edge_attr shape:", edge_attr.shape)

    return model, edge_index, edge_attr, coords
