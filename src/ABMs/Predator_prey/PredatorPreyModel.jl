"""
Predator-Prey ABM (ABM1 - standard, hard-radius targeting).

State encoding: plain per-cell arrays, not Agents.jl agents, since prey and
predator occupancy are independent (co-occupancy allowed - a cell can hold
both at once, which is exactly what triggers predation).

  prey_occ::Vector{Bool}       -- true if a prey occupies the cell
  predator_occ::Vector{Bool}   -- true if a predator occupies the cell
  predator_hunger::Vector{Int} -- steps since this cell's predator last ate
                                  (meaningless where predator_occ is false)

Each timestep is decomposed into 5 ordered substeps, each doing exactly one
kind of thing, so the before/after snapshot pair for a substep is an
unambiguous training target for that event type (no separate "event flag"
columns needed):

  1. prey_move       -- random walk (prey does not react to predators)
  2. prey_birth       -- reproduce into an empty (prey_occ==0) neighbor
  3. pred_move        -- hunt nearest prey within hunting_radius, else random
                          walk; predation is implicit: eating whatever prey
                          occupies the predator's resulting cell
  4. pred_death        -- starve if hunger > hunger_death_threshold
  5. pred_birth        -- reproduce (only if just fed) into an empty
                          (predator_occ==0) neighbor

Output snapshot CSV columns:
  step, substep, snapshot, node, prey_occ, predator_occ, predator_hunger
"""

using Random: AbstractRNG, Xoshiro, rand, shuffle!
using JSON3
using CSV, DataFrames

const SNAPSHOT_NAMES = (
    "x_t",
    "x_t_prey_move",
    "x_t_prey_birth",
    "x_t_pred_move",
    "x_t_pred_death",
    "x_t1",
)

# ---------------- Grid helpers ----------------

cell_xy(idx::Int, W::Int) = ((idx - 1) % W, (idx - 1) ÷ W)
cell_id(x::Int, y::Int, W::Int) = y * W + x + 1

function build_moore_neighbors(W::Int, H::Int)
    N = W * H
    neighbors = [Int[] for _ in 1:N]
    for cell in 1:N
        x, y = cell_xy(cell, W)
        local_nbrs = neighbors[cell]
        for dx in -1:1, dy in -1:1
            (dx == 0 && dy == 0) && continue
            nx, ny = x + dx, y + dy
            if 0 ≤ nx < W && 0 ≤ ny < H
                push!(local_nbrs, cell_id(nx, ny, W))
            end
        end
    end
    return neighbors
end

"""Chebyshev (chessboard) distance: max(|dx|, |dy|). Unlike Euclidean
distance, this gives every one of the 8 Moore-neighborhood cells the same
distance (1), matching both the 1-step movement grid (Moore-8) and the
GNN's own square sensing graph (build_bounded_grid_graph, which bounds dx
and dy independently) -- Euclidean distance would otherwise split the 8
first neighbors into "orthogonal" (d=1) and "diagonal" (d=sqrt(2)) groups,
silently excluding diagonal neighbors from a radius=1 hunting range even
though they're one Moore-move away."""
chebyshev_dist(a::Int, b::Int, W::Int) = begin
    xa, ya = cell_xy(a, W)
    xb, yb = cell_xy(b, W)
    Float64(max(abs(xa - xb), abs(ya - yb)))
end

"""Nearest cell index with `target[cell]==true` within `radius` of `src`
(Chebyshev), or `nothing` if none. Linear scan -- fine for the small grids
this model targets."""
function nearest_within(src::Int, target::Vector{Bool}, W::Int, radius::Float64)
    best = nothing
    best_d = radius
    @inbounds for c in eachindex(target)
        target[c] || continue
        c == src && continue
        d = chebyshev_dist(src, c, W)
        if d ≤ best_d
            best_d = d
            best = c
        end
    end
    return best
end

# ---------------- Initialization ----------------

function initialize_grid(W::Int, H::Int, n_prey::Int, n_pred::Int, rng::AbstractRNG)
    N = W * H
    @assert n_prey ≤ N "n_prey exceeds grid size"
    @assert n_pred ≤ N "n_predators exceeds grid size"

    prey_occ = fill(false, N)
    predator_occ = fill(false, N)
    predator_hunger = fill(0, N)

    prey_cells = shuffle!(rng, collect(1:N))[1:n_prey]
    for c in prey_cells
        prey_occ[c] = true
    end

    pred_cells = shuffle!(rng, collect(1:N))[1:n_pred]
    for c in pred_cells
        predator_occ[c] = true
    end

    return prey_occ, predator_occ, predator_hunger
end

# ---------------- Substeps ----------------

"""Appends one realized move event (src, dst, both 0-based) for `stage` at
step `t` to `move_log`. This is the *actual* destination the agent ended up
at, recorded at the moment it happens -- unlike birth, whose parent can't be
attributed after the fact, a move's source and destination are known
unambiguously right here, so we log them directly instead of trying to
reconstruct them later from before/after occupancy snapshots."""
function log_move!(move_log, t::Int, stage::String, src::Int, dst::Int)
    push!(move_log.step, t)
    push!(move_log.stage, stage)
    push!(move_log.src, src - 1)
    push!(move_log.dst, dst - 1)
end

"""Prey always random-walks -- it does not react to predators at all, in
either ABM. Only predator hunting behavior differs between ABM1 (hard
nearest-target radius, see pred_move_step! below) and ABM2 (weighted,
PredatorPreyModel_weighted.jl), so any behavioral divergence measured
between the two is attributable purely to the predator side."""
function prey_move_step!(prey_occ, neighbors, rng, t, move_log)
    agents = findall(prey_occ)
    shuffle!(rng, agents)

    for src in agents
        prey_occ[src] || continue
        nbrs = neighbors[src]
        isempty(nbrs) && continue

        free_nbrs = [n for n in nbrs if !prey_occ[n]]
        isempty(free_nbrs) && continue

        dst = rand(rng, free_nbrs)

        if dst != src
            prey_occ[dst] = true
            prey_occ[src] = false
            log_move!(move_log, t, "prey_move", src, dst)
        end
    end
end

function prey_birth_step!(prey_occ, prey_reproduce, neighbors, rng)
    parents = findall(prey_occ)
    shuffle!(rng, parents)
    newborn = Set{Int}()

    for parent in parents
        prey_occ[parent] || continue
        rand(rng) < prey_reproduce || continue
        empty_nbrs = [n for n in neighbors[parent] if !prey_occ[n] && n ∉ newborn]
        isempty(empty_nbrs) && continue
        child = rand(rng, empty_nbrs)
        prey_occ[child] = true
        push!(newborn, child)
    end
end

function pred_move_step!(prey_occ, predator_occ, predator_hunger, neighbors, W, hunting_radius, rng, t, move_log)
    agents = findall(predator_occ)
    shuffle!(rng, agents)

    for src in agents
        predator_occ[src] || continue
        nbrs = neighbors[src]
        free_nbrs = [n for n in nbrs if !predator_occ[n]]

        target = nearest_within(src, prey_occ, W, hunting_radius)

        dst = src
        if !isempty(free_nbrs)
            if target === nothing
                dst = rand(rng, free_nbrs)
            else
                dists = [chebyshev_dist(n, target, W) for n in free_nbrs]
                mind = minimum(dists)
                best = [n for (n, d) in zip(free_nbrs, dists) if d == mind]
                dst = rand(rng, best)
            end
        end

        hunger = predator_hunger[src]
        if dst != src
            predator_occ[dst] = true
            predator_occ[src] = false
            predator_hunger[src] = 0
            log_move!(move_log, t, "pred_move", src, dst)
        end

        if prey_occ[dst]
            prey_occ[dst] = false
            predator_hunger[dst] = 0
        else
            predator_hunger[dst] = hunger + 1
        end
    end
end

function pred_death_step!(predator_occ, predator_hunger, hunger_death_threshold)
    @inbounds for c in eachindex(predator_occ)
        if predator_occ[c] && predator_hunger[c] > hunger_death_threshold
            predator_occ[c] = false
            predator_hunger[c] = 0
        end
    end
end

function pred_birth_step!(predator_occ, predator_hunger, pred_reproduce, neighbors, rng)
    parents = findall(predator_occ)
    shuffle!(rng, parents)
    newborn = Set{Int}()

    for parent in parents
        predator_occ[parent] || continue
        predator_hunger[parent] == 0 || continue  # only just-fed predators reproduce
        rand(rng) < pred_reproduce || continue
        empty_nbrs = [n for n in neighbors[parent] if !predator_occ[n] && n ∉ newborn]
        isempty(empty_nbrs) && continue
        child = rand(rng, empty_nbrs)
        predator_occ[child] = true
        predator_hunger[child] = 0
        push!(newborn, child)
    end
end

# ---------------- Simulation ----------------

function simulate(T::Int;
                  griddims=(20, 20),
                  n_prey::Int=80,
                  n_predators::Int=20,
                  prey_reproduce::Float64=0.2,
                  pred_reproduce::Float64=0.06,
                  hunting_radius::Float64=1.0,
                  hunger_death_threshold::Int=6,
                  seed::Int=42,
                  verbose::Bool=false)
    W, H = griddims
    rng = Xoshiro(seed)
    neighbors = build_moore_neighbors(W, H)
    N = W * H

    prey_occ, predator_occ, predator_hunger = initialize_grid(W, H, n_prey, n_predators, rng)
    move_log = (step=Int[], stage=String[], src=Int[], dst=Int[])

    n_rows = T * length(SNAPSHOT_NAMES) * N
    col_step = Vector{Int}(undef, n_rows)
    col_substep = Vector{Int}(undef, n_rows)
    col_snapshot = Vector{String}(undef, n_rows)
    col_node = Vector{Int}(undef, n_rows)
    col_prey = Vector{Int}(undef, n_rows)
    col_pred = Vector{Int}(undef, n_rows)
    col_hunger = Vector{Int}(undef, n_rows)

    function record!(t::Int, sub::Int)
        base = (t * length(SNAPSHOT_NAMES) + sub) * N
        snapshot_name = SNAPSHOT_NAMES[sub + 1]
        for node in 1:N
            idx = base + node
            col_step[idx] = t
            col_substep[idx] = sub
            col_snapshot[idx] = snapshot_name
            col_node[idx] = node - 1
            col_prey[idx] = prey_occ[node] ? 1 : 0
            col_pred[idx] = predator_occ[node] ? 1 : 0
            col_hunger[idx] = predator_hunger[node]
        end
    end

    for t in 0:(T - 1)
        record!(t, 0)

        prey_move_step!(prey_occ, neighbors, rng, t, move_log)
        record!(t, 1)

        prey_birth_step!(prey_occ, prey_reproduce, neighbors, rng)
        record!(t, 2)

        pred_move_step!(prey_occ, predator_occ, predator_hunger, neighbors, W, hunting_radius, rng, t, move_log)
        record!(t, 3)

        pred_death_step!(predator_occ, predator_hunger, hunger_death_threshold)
        record!(t, 4)

        pred_birth_step!(predator_occ, predator_hunger, pred_reproduce, neighbors, rng)
        record!(t, 5)

        if verbose
            n_prey_now = count(prey_occ)
            n_pred_now = count(predator_occ)
            println("step=$(t) prey=$(n_prey_now) predators=$(n_pred_now)")
        end
    end

    states_df = DataFrame(
        step=col_step,
        substep=col_substep,
        snapshot=col_snapshot,
        node=col_node,
        prey_occ=col_prey,
        predator_occ=col_pred,
        predator_hunger=col_hunger,
    )
    moves_df = DataFrame(
        step=move_log.step,
        stage=move_log.stage,
        src=move_log.src,
        dst=move_log.dst,
    )
    return states_df, moves_df
end

# ---------------- main ----------------
if abspath(PROGRAM_FILE) == @__FILE__

    params = Dict(
        "T" => 20,
        "griddims" => [20, 20],
        "n_prey" => 80,
        "n_predators" => 20,
        "prey_reproduce" => 0.2,
        "pred_reproduce" => 0.06,
        "hunting_radius" => 1.0,
        "hunger_death_threshold" => 6,
        "seed" => 42,
        "run" => 0,
        "micro_dir" => "output/data",
        "verbose" => false,
    )

    if length(ARGS) > 0
        try
            incoming_raw = JSON3.read(ARGS[1])
            incoming = Dict((k isa Symbol ? String(k) : k) => v for (k, v) in pairs(incoming_raw))
            merge!(params, incoming)
        catch e
            @warn "Failed to parse JSON argument; using defaults." exception=e
        end
    end

    T = Int(params["T"])
    griddims = Tuple(Int.(params["griddims"]))
    n_prey = Int(params["n_prey"])
    n_predators = Int(params["n_predators"])
    prey_reproduce = Float64(params["prey_reproduce"])
    pred_reproduce = Float64(params["pred_reproduce"])
    hunting_radius = Float64(params["hunting_radius"])
    hunger_death_threshold = Int(params["hunger_death_threshold"])
    seed = Int(params["seed"])
    run = params["run"]
    micro_dir = String(params["micro_dir"])
    verbose = Bool(params["verbose"])

    states_df, moves_df = simulate(
        T;
        griddims=griddims,
        n_prey=n_prey,
        n_predators=n_predators,
        prey_reproduce=prey_reproduce,
        pred_reproduce=pred_reproduce,
        hunting_radius=hunting_radius,
        hunger_death_threshold=hunger_death_threshold,
        seed=seed,
        verbose=verbose,
    )

    mkpath(micro_dir)
    CSV.write(joinpath(micro_dir, "train_micro_states_$(run).csv"), states_df)
    CSV.write(joinpath(micro_dir, "train_micro_moves_$(run).csv"), moves_df)
end
