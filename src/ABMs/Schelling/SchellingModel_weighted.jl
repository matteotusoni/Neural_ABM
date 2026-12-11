# ---------- Weighted Schelling model (distance-weighted neighbor influence) ----------
#
# Modification of the standard Schelling model: each neighbor's contribution to
# the happiness score is weighted by a kernel of the Euclidean distance between
# grid positions.  Agents with a larger neighborhood radius feel the influence
# of farther-away agents, but those far agents count less.
#
#   w(d) = 1 / d^α          (default α = 1)
#
# An agent is happy when:
#   weighted_same_score  ≥  threshold_weighted
#
# where weighted_same_score = Σ_{j ∈ same-group neighbors} w(d(i,j))

using Agents
using Random: Xoshiro
using JSON3
using CSV, DataFrames

# ---------------- Agent definition ----------------
@agent struct WSchellingAgent(GridAgent{2})
    happy::Bool
    group::Int                      # 1..ngroups
end

# ---------------- Distance kernel ----------------
function distance_weight(pos_a, pos_b, alpha)
    dx = pos_a[1] - pos_b[1]
    dy = pos_a[2] - pos_b[2]
    d  = sqrt(dx^2 + dy^2)
    d == 0.0 && return 0.0
    return 1.0 / d^alpha
end

# ---------------- Happiness rule (weighted) ----------------
function weighted_same_score(agent, model)
    score = 0.0
    for id in nearby_ids(agent, model, model.radius)
        nb = model[id]
        if nb.group == agent.group
            score += distance_weight(agent.pos, nb.pos, model.alpha)
        end
    end
    return score
end

# ---------------- Agent step ----------------
function weighted_schelling_step!(agent, model)
    agent.happy = weighted_same_score(agent, model) ≥ model.threshold_weighted
    if !agent.happy
        move_agent_single!(agent, model)
    end
end

# ---------------- Initialize model ----------------
function initialize(;
    griddims=(10,10),
    ngroups::Int=2,
    threshold_weighted::Float64=1.5,
    alpha::Float64=1.0,
    radius::Int=2,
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
        :ngroups            => ngroups,
        :threshold_weighted => threshold_weighted,
        :alpha              => alpha,
        :radius             => radius,
        :vacancy_ratio      => vacancy_ratio,
    )

    model = StandardABM(
        WSchellingAgent, space;
        agent_step! = weighted_schelling_step!,
        properties = props,
        scheduler  = Schedulers.Randomly(),
        rng        = Xoshiro(seed),
    )

    for i in 1:numagents
        g = 1 + mod(i - 1, ngroups)
        add_agent_single!(model; happy=false, group=g)
    end

    return model
end

# ---------------- Grid state (micro data, same format as original) ----------------
node_id_0based(pos, W) = (pos[2]-1) * W + (pos[1]-1)

function grid_state_vector(model, griddims)
    W, H = griddims
    N = W * H
    node_class = zeros(Int, N)
    happy      = zeros(Int, N)

    for a in allagents(model)
        idx = node_id_0based(a.pos, W) + 1
        node_class[idx] = a.group
        happy[idx]      = a.happy ? 1 : 0
    end
    return node_class, happy
end

# ---------------- Simulation ----------------
function simulate(T;
    griddims=(10,10),
    ngroups=2,
    threshold_weighted=1.5,
    alpha=1.0,
    radius=2,
    vacancy_ratio=0.2,
    numagents::Union{Int,Nothing}=nothing,
    seed=42
)
    model = initialize(;
        griddims=griddims, ngroups=ngroups,
        threshold_weighted=threshold_weighted,
        alpha=alpha, radius=radius,
        vacancy_ratio=vacancy_ratio,
        numagents=numagents, seed=seed,
    )

    W, H = griddims
    N = W * H

    micro_rows = Vector{NamedTuple{(:step,:node,:x_state,:node_class,:happy),
                                    Tuple{Int,Int,Int,Int,Int}}}()

    function push_micro!(t)
        nc, hp = grid_state_vector(model, griddims)
        for node0 in 0:(N-1)
            cls = nc[node0+1]
            occ = cls > 0 ? 1 : 0
            push!(micro_rows, (step=t, node=node0, x_state=occ, node_class=cls, happy=hp[node0+1]))
        end
    end

    # step 0: record initial happiness without moving
    for a in allagents(model)
        a.happy = weighted_same_score(a, model) ≥ model.threshold_weighted
    end
    push_micro!(0)

    for t in 1:T
        step!(model, 1)
        push_micro!(t)
    end

    return DataFrame(micro_rows), model
end

# ---------------- main ----------------
if abspath(PROGRAM_FILE) == @__FILE__

    params = Dict(
        "T"                  => 20,
        "griddims"           => [8, 8],
        "ngroups"            => 3,
        "threshold_weighted" => 1.5,
        "alpha"              => 1.0,
        "radius"             => 2,
        "vacancy_ratio"      => 0.2,
        "numagents"          => nothing,
        "seed"               => 42,
        "run"                => 0,
        "micro_dir"          => "output/data",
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

    T                  = Int(params["T"])
    griddims           = Tuple(params["griddims"])
    ngroups            = Int(params["ngroups"])
    threshold_weighted = Float64(params["threshold_weighted"])
    alpha              = Float64(params["alpha"])
    radius             = Int(params["radius"])
    vacancy_ratio      = Float64(params["vacancy_ratio"])
    numagents          = params["numagents"] === nothing ? nothing : Int(params["numagents"])
    seed               = Int(params["seed"])
    run                = params["run"]
    micro_dir          = String(params["micro_dir"])

    micro_df, model = simulate(
        T;
        griddims=griddims, ngroups=ngroups,
        threshold_weighted=threshold_weighted,
        alpha=alpha, radius=radius,
        vacancy_ratio=vacancy_ratio,
        numagents=numagents, seed=seed,
    )

    mkpath(micro_dir)
    CSV.write(joinpath(micro_dir, "train_micro_states_$(run).csv"), micro_df)
end
