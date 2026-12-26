# Edge tracking on the Stommel-Lorenz-84 model with the current packages (Attractors.jl), same settings as the
# foundation code: bisection tolerance 0.0025, separation threshold 0.004, attractor recognition by a proximity radius of
# 0.01 around the time mean of each attractor, fixed-step Dormand-Prince with dt = 7.5e-6.
# usage:  julia --project=. scripts/edge_tracking_m1.jl <sigma0> <iterations> <output file .jld2> [<time step of the tracking> [<F1>]]
# F1 is the feedback of the oceanic temperature difference on the atmosphere (default 0.1, the value of the study).
include(joinpath(@__DIR__, "..", "src", "stommel_l84.jl"))
using .StommelL84, DynamicalSystems, OrdinaryDiffEqLowOrderRK, Statistics, Printf, JLD2, Dates

sigma0 = parse(Float64, ARGS[1]); maxiter = parse(Int, ARGS[2]); outfile = ARGS[3]
dt_track = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 7.5e-5
F1 = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 0.1
dt = 7.5e-6; scale = 5000.0
diffeq = (alg = DP5(), adaptive = false, dt = dt)
p = parameters_scaled(sigma0; F1 = F1)
u1 = [2.0, 1.0, 0.0, 1.5, 0.5] ./ [scale, scale, scale, 1.0, 1.0]       # start state, basin 1 ("on")
u2 = [1.0, 0.0, 2.0, 1.5, 1.125] ./ [scale, scale, scale, 1.0, 1.0]     # start state, basin 2 ("off")
ds = CoupledODEs(rhs_scaled!, collect(u1), p; diffeq = diffeq)   # in-place form, see rhs_scaled!

# attractors: time mean of a trajectory of 100 time units after 150 time units of spin-up
function attractor_mean(ds, u0)
    X, _ = trajectory(ds, 100.0, u0; Ttr = 150.0, Δt = dt * 10)
    return vec(mean(Matrix(X); dims = 1))
end
t0 = now()
a1 = attractor_mean(ds, u1); a2 = attractor_mean(ds, u2)
attractors = Dict(1 => StateSpaceSet([a1]), 2 => StateSpaceSet([a2]))
@printf("sigma0 = %.3f: attractor 1 (T, S) = (%.4f, %.4f), attractor 2 = (%.4f, %.4f) [%s]\n", sigma0, a1[4], a1[5], a2[4], a2[5], string(canonicalize(now() - t0)))

t1 = now()
res = edgetracking(ds, attractors; u1 = u1, u2 = u2, bisect_thresh = 0.0025, diverge_thresh = 0.004,
                   maxiter = maxiter, abstol = 1e-5, Δt = dt_track, ϵ_mapper = 0.01, consecutive_lost_steps = 100_000_000,
                   show_progress = false, verbose = true)
@printf("edge tracking: success %s, %d iterations requested, %d points, track length %.3f time units, wall-clock %s\n",
        res.success, maxiter, length(res.time), res.time[end] - res.time[1], string(canonicalize(now() - t1)))
E = Matrix(res.edge)
@printf("edge state mean (T, S) = (%.4f, %.4f), (x, y, z) scaled std = %.2e %.2e %.2e\n", mean(E[:, 4]), mean(E[:, 5]), std(E[:, 1]), std(E[:, 2]), std(E[:, 3]))
jldsave(outfile; edge = E, time = res.time, bisect_idx = res.bisect_idx, success = res.success, sigma0 = sigma0, a1 = a1, a2 = a2)
# raw export for the escape-rate driver of the foundation code: Float32, five numbers per sample, one sample after another
open(replace(outfile, ".jld2" => ".f32"), "w") do io
    write(io, Float32.(permutedims(E)))
end
