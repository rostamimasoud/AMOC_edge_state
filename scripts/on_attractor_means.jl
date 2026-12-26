# Time means of x, Delta = y^2 + z^2 (unscaled atmospheric variables), T and S on the on attractor of the coupled model, for test E1 of
# results/edge_vs_recovery_confirmation_2026-11-26.txt: 100 time units after 20 of spin-up from the start state of the on basin.
# usage: julia --project=. scripts/on_attractor_means.jl <output file> <sigma0> [<sigma0> ...]
include(joinpath(@__DIR__, "..", "src", "stommel_l84.jl"))
using .StommelL84, DynamicalSystems, OrdinaryDiffEqLowOrderRK, Statistics, Printf
out = ARGS[1]; sigmas = parse.(Float64, ARGS[2:end])
scale = 5000.0; diffeq = (alg = DP5(), adaptive = false, dt = 7.5e-6)
u1 = [2.0, 1.0, 0.0, 1.5, 0.5] ./ [scale, scale, scale, 1.0, 1.0]
open(out, "w") do io
    println(io, "sigma0,mean_x,mean_Delta,mean_T,mean_S,min_q")
    for s0 in sigmas
        ds = CoupledODEs(rhs_scaled!, collect(u1), parameters_scaled(s0); diffeq = diffeq)
        X = Matrix(trajectory(ds, 100.0, u1; Ttr = 20.0, Δt = 7.5e-5)[1])
        x = scale .* X[:, 1]; D = scale^2 .* (X[:, 2] .^ 2 .+ X[:, 3] .^ 2)
        @printf(io, "%.3f,%.6f,%.6f,%.6f,%.6f,%.6f\n", s0, mean(x), mean(D), mean(X[:, 4]), mean(X[:, 5]), minimum(X[:, 4] .- X[:, 5]))
        flush(io)
    end
end
