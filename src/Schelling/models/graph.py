import torch


def build_bounded_grid_graph(Lx, Ly, device="cpu", radius=1):
    edge_index = []
    edge_attr = []

    def node_id(x, y):
        return x + y * Lx

    for x in range(Lx):
        for y in range(Ly):
            i = node_id(x, y)
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < Lx and 0 <= ny < Ly:
                        j = node_id(nx, ny)
                        edge_index.append([i, j])
                        edge_attr.append([dx, dy])

    edge_index = torch.tensor(edge_index, dtype=torch.long, device=device).T
    edge_attr = torch.tensor(edge_attr, dtype=torch.float32, device=device)
    return edge_index, edge_attr


def build_weighted_edges(griddim, radius, alpha, device="cpu"):
    """Radius-`radius` grid edges weighted by 1 / distance^alpha, as in the weighted ABM."""
    edge_index, edge_attr = build_bounded_grid_graph(griddim, griddim, device, radius=radius)
    distance = edge_attr.double().norm(dim=1)
    return edge_index, (1.0 / distance ** alpha).float()


def build_grid_coords(Lx, Ly, device="cpu", normalize=True):
    coords = []
    for y in range(Ly):
        for x in range(Lx):
            coords.append([x, y])

    coords = torch.tensor(coords, dtype=torch.float32, device=device)
    if normalize:
        if Lx > 1:
            coords[:, 0] = coords[:, 0] / float(Lx - 1)
        if Ly > 1:
            coords[:, 1] = coords[:, 1] / float(Ly - 1)
    return coords
