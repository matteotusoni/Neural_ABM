using CSV, JSON3

module Standard
include("PredatorPreyModel.jl")
end

module Weighted
include("PredatorPreyModel_weighted.jl")
end

function main()
    params = JSON3.read(only(ARGS))
    simulate = Dict(
        "PredatorPreyModel.jl" => Standard.simulate,
        "PredatorPreyModel_weighted.jl" => Weighted.simulate,
    )[params.model]
    options = haskey(params, :hunting_radius) ?
        (; hunting_radius=Float64(params.hunting_radius)) :
        (; radius=Float64(params.radius), alpha=Float64(params.alpha))
    directory = mkpath(String(params.micro_dir))

    for run in params.runs
        states, moves = simulate(
            Int(params.T);
            griddims=Tuple(Int.(params.griddims)),
            n_prey=Int(params.n_prey), n_predators=Int(params.n_predators),
            prey_reproduce=Float64(params.prey_reproduce),
            pred_reproduce=Float64(params.pred_reproduce),
            hunger_death_threshold=Int(params.hunger_death_threshold),
            seed=Int(params.seed_offset) + Int(run), verbose=false, options...,
        )
        CSV.write(joinpath(directory, "train_micro_states_$(run).csv"), states)
        CSV.write(joinpath(directory, "train_micro_moves_$(run).csv"), moves)
    end
end

main()
