# ---------------- Schelling model (multi-class + vacancies, count threshold) ----------------

using Agents
using Random: Xoshiro
using JSON3
using CSV, DataFrames

# ---------------- Agent definition ----------------
@agent struct SchellingAgent(GridAgent{2})
    happy::Bool
    group::Int              # class/group id: 1..ngroups
end

# ---------------- Happiness rule (COUNT, no divisions) ----------------
# Happy if number of same-group neighbors >= threshold_count
function is_happy(agent, model)
    same = 0
    for id in nearby_ids(agent, model)          # may be a lazy iterator: OK
        same += (model[id].group == agent.group)
    end
    return same ≥ model.threshold_count
end

# ---------------- Agent step ----------------
function schelling_step!(agent, model)
    agent.happy = is_happy(agent, model)
    if !agent.happy
        move_agent_single!(agent, model)        # move to random empty cell
    end
end

# ---------------- Initialize model ----------------
"""
Initialize a multi-class Schelling model with vacancies.

- griddims = (W,H)
- ngroups: number of classes (>=2)
- threshold_count: minimum number of same-group neighbors to be happy
- vacancy_ratio: fraction of empty cells (used if numagents is nothing)
- numagents: if provided, overrides vacancy_ratio
"""
function initialize(;
    griddims=(10,10),
    ngroups::Int=2,
    threshold_count::Int=3,
    vacancy_ratio::Float64=0.2,
    numagents::Union{Int,Nothing}=nothing,
    seed=42
)
    space = GridSpaceSingle(griddims; periodic=false)

    W, H = griddims
    N = W * H

    if numagents === nothing
        numagents = Int(round(N * (1 - vacancy_ratio)))
    end
    numagents = clamp(numagents, 0, N)

    props = Dict(
        :ngroups => ngroups,
        :threshold_count => threshold_count,
        :vacancy_ratio => vacancy_ratio
    )

    model = StandardABM(
        SchellingAgent, space;
        agent_step! = schelling_step!,
        properties = props,
        scheduler = Schedulers.Randomly(),
        rng = Xoshiro(seed)
    )

    # Distribute groups approximately evenly: 1..ngroups
    for i in 1:numagents
        g = 1 + mod(i - 1, ngroups)
        add_agent_single!(model; happy=false, group=g)
    end

    return model
end

# ---------------- Utilities for your output format ----------------
# Row-major node id (0-based for Python): idx0 = (y-1)*W + (x-1)
node_id_0based(pos, W) = (pos[2]-1) * W + (pos[1]-1)

"""
Return per-node vectors:
- node_class: 0 if empty else 1..ngroups
- happy: 1 if occupied & happy else 0 (empty -> 0)
"""
function grid_state_vector(model, griddims)
    W, H = griddims
    N = W * H
    node_class = zeros(Int, N)  # 0 empty, 1..ngroups occupied class
    happy = zeros(Int, N)       # 0/1, empty -> 0

    for a in allagents(model)
        idx0 = node_id_0based(a.pos, W)
        node_class[idx0 + 1] = a.group
        happy[idx0 + 1] = a.happy ? 1 : 0
    end
    return node_class, happy
end

# ---------------- Simulation ----------------
function simulate(T;
    griddims=(10,10),
    ngroups=2,
    threshold_count=3,
    vacancy_ratio=0.2,
    numagents::Union{Int,Nothing}=nothing,
    seed=42
)
    model = initialize(; griddims=griddims, ngroups=ngroups,
                       threshold_count=threshold_count,
                       vacancy_ratio=vacancy_ratio,
                       numagents=numagents,
                       seed=seed)

    W, H = griddims
    N = W * H

    # Output rows: step, node (0-based), x_state (binary occupancy),
    # node_class (0 if empty else 1..ngroups), happy
    rows = Vector{NamedTuple{(:step, :node, :x_state, :node_class, :happy),
                             Tuple{Int, Int, Int, Int, Int}}}()

    function push_rows!(t)
        node_class, happy = grid_state_vector(model, griddims)
        for node0 in 0:(N-1)
            cls = node_class[node0 + 1]
            occ = cls > 0 ? 1 : 0
            push!(rows, (step=t, node=node0, x_state=occ, node_class=cls, happy=happy[node0 + 1]))
        end
    end

    push_rows!(0)
    for t in 1:T
        step!(model, 1)
        push_rows!(t)
    end

    states_df = DataFrame(rows)
    return states_df, model
end

# ---------------- main ----------------
if abspath(PROGRAM_FILE) == @__FILE__

    params = Dict(
        "T" => 20,
        "griddims" => [8, 8],
        "ngroups" => 3,
        "threshold_count" => 3,
        "vacancy_ratio" => 0.2,
        "numagents" => nothing,   # set Int to override vacancy_ratio
        "seed" => 42,
        "run" => 0,
        "micro_dir" => "output/data",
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
    griddims = Tuple(params["griddims"])
    ngroups = Int(params["ngroups"])
    threshold_count = Int(params["threshold_count"])
    vacancy_ratio = Float64(params["vacancy_ratio"])
    numagents = params["numagents"] === nothing ? nothing : Int(params["numagents"])
    seed = Int(params["seed"])
    run = params["run"]
    micro_dir = String(params["micro_dir"])

    states_df, model = simulate(
        T;
        griddims=griddims,
        ngroups=ngroups,
        threshold_count=threshold_count,
        vacancy_ratio=vacancy_ratio,
        numagents=numagents,
        seed=seed
    )

    mkpath(micro_dir)
    CSV.write(joinpath(micro_dir, "train_micro_states_$(run).csv"), states_df)
end
