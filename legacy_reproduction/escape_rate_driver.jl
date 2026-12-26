# Escape rate kappa of the chaotic saddle from an edge-tracking pseudo-trajectory (legacy environment).
#
# usage: julia --project=<amoc-edgetrack> escape_rate_driver.jl <sigma0> <edge file .h5 or .f32> <spinup rows> <stride in rows> <tag> [<box scale>]
# (legacy files have one row per step, 7.5e-6; the raw files of the modern script one row per 7.5e-5: set EDGE_ROW_DT and divide spinup and stride by 10)
#
# Protocol of escape_rates.jl in amoc-edgetrack (MIT licence, copyright 2023 Oliver Mehling): saddle points are taken
# from the pseudo-trajectory every <stride> steps after <spinup steps> (repository: 300000 and 10000), each point is
# perturbed 5 times by a random vector of size 1e-9, the perturbed states are integrated, and the share of states that
# remain inside the bounding box of the saddle is recorded until it falls below 0.007 or 20 time units have passed.
# The linear fit of ln N(t)/N0 for N/N0 in [0.03, 0.7] follows the paper; the repository contains no code for it.
include(joinpath(ENV["EDGETRACK_SRC"], "model_definitions.jl"))
using DynamicalSystemsBase, OrdinaryDiffEq, Statistics, Printf, Dates, HDF5, Random, DataFrames, CSV, StaticArrays
using LinearAlgebra: norm

sigma_0 = parse(Float64, ARGS[1]); edgefile = ARGS[2]
spinup_steps = parse(Int, ARGS[3]); stride = parse(Int, ARGS[4]); tag = ARGS[5]
Random.seed!(20261124)

u_edge = if endswith(edgefile, ".f32")      # raw export of the modern edge-tracking script: Float32, five numbers per sample
    v = Vector{Float32}(undef, filesize(edgefile) ÷ 4); read!(edgefile, v)
    permutedims(reshape(v, 5, :))
else
    h5open(edgefile, "r") do f; read(f, "u_edge"); end   # (steps, 5) Float32
end
row_dt = parse(Float64, get(ENV, "EDGE_ROW_DT", "7.5e-6"))   # time between two rows of the edge file (legacy: one row per step)

sys2(u, p, t) = gottwald_noice_scaled(u, p, t; stochsys = false)
scale = 5000.
p_default = param_gwn_default()
p_scaled = zeros(length(p_default) + 1)
p_scaled[1:end-1] = p_default[:]
p_scaled[7] = 0.1; p_scaled[5] = 3e-4; p_scaled[12] = sigma_0; p_scaled[end] = scale
u1 = [2., 1., 0., 1.5, 0.5] ./ [scale, scale, scale, 1., 1.]
ds = ContinuousDynamicalSystem(sys2, u1, p_scaled)
diffeq_args = (alg = DP5(), adaptive = false, dt = 7.5e-6)

nsteps = size(u_edge, 1)
starts = spinup_steps:stride:nsteps
lo = vec(minimum(u_edge[spinup_steps:end, :]; dims = 1)); hi = vec(maximum(u_edge[spinup_steps:end, :]; dims = 1))
# optional 6th argument: scale of the bounding box about its centre (default 1, the repository protocol)
box_scale = length(ARGS) >= 6 ? parse(Float64, ARGS[6]) : 1.0
ctr = (lo .+ hi) ./ 2; hw = (hi .- lo) ./ 2 .* box_scale; lo = ctr .- hw; hi = ctr .+ hw
inbox(u) = all(lo .<= u .<= hi)

eps_init = 1e-9; S = 5; Tsim = 20.; pmin = 0.007; dtout = diffeq_args.dt * 100
inits = SVector{5, Float64}[]
for i in starts, j in 1:S
    q = randn(SVector{5, Float64}); q = eps_init * q / norm(q)
    push!(inits, SVector{5, Float64}(Float64.(u_edge[i, :])) .+ q)
end
@printf("sigma0 = %.3f, edge steps %d (%.2f time units), starts %d, perturbed states %d, box width %s\n",
        sigma_0, nsteps, nsteps * row_dt, length(starts), length(inits), string(round.(hi .- lo; sigdigits = 3)))

pinteg = parallel_integrator(ds, inits; diffeq = diffeq_args)
n = dimension(pinteg) == 0 ? length(inits) : length(inits)
ts = Float64[]; frac = Float64[]
nst = length(inits); maxk = Int(ceil(Tsim / dtout)) + 2
inb = falses(nst, maxk)                      # in-box indicator of every state at every output time (re-entries count, as in the paper)
inb[:, 1] .= true
push!(ts, pinteg.t); push!(frac, 1.0)
t1 = now(); k = 1
while pinteg.t < Tsim && frac[end] > pmin
    step!(pinteg, dtout); global k += 1
    for i in 1:nst; inb[i, k] = inbox(get_state(pinteg, i)); end
    push!(ts, pinteg.t); push!(frac, count(@view inb[:, k]) / nst)
end
@printf("integrated to t = %.2f in %s\n", ts[end], string(canonicalize(now() - t1)))

# linear fit of ln N(t)/N0 for N/N0 in [0.03, 0.7]
idx = findall(f -> 0.03 <= f <= 0.7, frac)
if length(idx) >= 3
    t = ts[idx]; y = log.(frac[idx]); tm = mean(t); ym = mean(y)
    kappa = -sum((t .- tm) .* (y .- ym)) / sum((t .- tm) .^ 2)
    # bootstrap over the start points (each start has S perturbed states; curves are not stored per state, so refit the curve)
    @printf("kappa = %.4f per time unit (tau = %.3f), fit range %d points, t = %.2f to %.2f\n", kappa, 1 / kappa, length(idx), t[1], t[end])
else
    @printf("fit range has too few points (%d)\n", length(idx))
end
CSV.write("escape_curve_$(tag).csv", DataFrame(t = ts, fraction_in_box = frac))

# bootstrap over start points (groups of S perturbed states): refit the same N/N0 window on the resampled curves
function fit_curve(tt, ff)
    ii = findall(f -> 0.03 <= f <= 0.7, ff); length(ii) < 3 && return NaN
    x = tt[ii]; y = log.(ff[ii]); xm = mean(x); ym = mean(y)
    return -sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2)
end
ngroups = length(starts); K = length(ts)
gsum = zeros(Int, ngroups, K)
for g in 1:ngroups, kk in 1:K
    gsum[g, kk] = count(@view inb[((g - 1) * S + 1):(g * S), kk])
end
kb = Float64[]
for b in 1:500
    pick = rand(1:ngroups, ngroups)
    fb = vec(sum(gsum[pick, :]; dims = 1)) ./ (S * ngroups)
    kk = fit_curve(ts, fb); isnan(kk) || push!(kb, kk)
end
sort!(kb)
if !isempty(kb)
    @printf("bootstrap over %d start points: kappa 90%% interval [%.4f, %.4f], median %.4f (n = %d)\n", ngroups, kb[max(1, round(Int, 0.05 * length(kb)))], kb[min(length(kb), round(Int, 0.95 * length(kb)))], kb[length(kb) ÷ 2], length(kb))
end
