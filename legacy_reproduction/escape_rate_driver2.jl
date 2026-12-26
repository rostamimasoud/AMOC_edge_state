# Escape rate kappa of the chaotic saddle from an edge-tracking pseudo-trajectory (legacy environment, Julia 1.8.5).
# Version 2 of escape_rate_driver.jl: five boxes from one integration, a block bootstrap and the thirds of the track.
#
# usage: julia --project=<amoc-edgetrack> escape_rate_driver2.jl <sigma0> <edge file .h5 or .f32> <spinup rows> <stride in rows> <tag> [<block length, time units> [<F1>]]
# F1: feedback of the oceanic temperature difference on the atmosphere (default 0.1, the value of the study).
# environment: EDGETRACK_SRC = src folder of amoc-edgetrack, EDGE_ROW_DT = time between two rows of the edge file (legacy files 7.5e-6 = one row per
# step, default; the raw files of the modern edge-tracking script 7.5e-5, with spinup and stride divided by 10).
#
# Protocol of escape_rates.jl in amoc-edgetrack (MIT licence, copyright 2023 Oliver Mehling): saddle points are taken from the pseudo-trajectory every
# <stride> rows after <spinup rows>, each point is perturbed 5 times by a random vector of size 1e-9, the perturbed states are integrated, and the share
# of states that are currently inside a box is recorded until it falls below 0.007 or 20 time units have passed (re-entries count, as N(t)/N0 of the paper).
# The perturbation vectors are those of escape_rate_driver.jl for the same file and stride (same seed, same order of draws).
# Boxes (all from the same integration): "full1" = bounding box of the track after the spin-up, "full2" = the same with half-widths doubled, and for
# each third of the track its own bounding box ("third1" to "third3"). kappa = minus the slope of ln N(t)/N0 for N/N0 in [0.03, 0.7].
# Uncertainty: bootstrap over single start points (independent, a lower bound) and block bootstrap over contiguous blocks of <block> time units of the
# track (default 3, START of decision-rule draft 2.1): the slow variables T and S decorrelate over 2 to 3 time units, so start points are not independent.
include(joinpath(ENV["EDGETRACK_SRC"], "model_definitions.jl"))
using DynamicalSystemsBase, OrdinaryDiffEq, Statistics, Printf, Dates, HDF5, Random, DataFrames, CSV, StaticArrays
using LinearAlgebra: norm

sigma_0 = parse(Float64, ARGS[1]); edgefile = ARGS[2]
spinup_steps = parse(Int, ARGS[3]); stride = parse(Int, ARGS[4]); tag = ARGS[5]
block_tu = length(ARGS) >= 6 ? parse(Float64, ARGS[6]) : 3.0
F1 = length(ARGS) >= 7 ? parse(Float64, ARGS[7]) : 0.1
row_dt = parse(Float64, get(ENV, "EDGE_ROW_DT", "7.5e-6"))
Random.seed!(20261124)

u_edge = if endswith(edgefile, ".f32")      # raw export of the modern edge-tracking script: Float32, five numbers per sample
    v = Vector{Float32}(undef, filesize(edgefile) ÷ 4); read!(edgefile, v)
    permutedims(reshape(v, 5, :))
else
    h5open(edgefile, "r") do f; read(f, "u_edge"); end   # (rows, 5) Float32
end

sys2(u, p, t) = gottwald_noice_scaled(u, p, t; stochsys = false)
scale = 5000.
p_default = param_gwn_default()
p_scaled = zeros(length(p_default) + 1)
p_scaled[1:end-1] = p_default[:]
p_scaled[7] = F1; p_scaled[5] = 3e-4; p_scaled[12] = sigma_0; p_scaled[end] = scale
u1 = [2., 1., 0., 1.5, 0.5] ./ [scale, scale, scale, 1., 1.]
ds = ContinuousDynamicalSystem(sys2, u1, p_scaled)
diffeq_args = (alg = DP5(), adaptive = false, dt = 7.5e-6)

nrows = size(u_edge, 1)
starts = collect(spinup_steps:stride:nrows)
ngroups = length(starts)
post = u_edge[spinup_steps:end, :]; npost = size(post, 1)
third_edges = round.(Int, range(1, npost + 1; length = 4))
function boxof(rows, sc)
    lo = vec(minimum(rows; dims = 1)); hi = vec(maximum(rows; dims = 1))
    ctr = (lo .+ hi) ./ 2; hw = (hi .- lo) ./ 2 .* sc
    return (ctr .- hw, ctr .+ hw)
end
names = ["full1", "full2", "third1", "third2", "third3"]
boxes = [boxof(post, 1.0), boxof(post, 2.0),
         [boxof(post[third_edges[k]:(third_edges[k + 1] - 1), :], 1.0) for k in 1:3]...]
inbox(b, u) = all(b[1] .<= u .<= b[2])
third_of(g) = clamp(searchsortedlast(third_edges, starts[g] - spinup_steps + 1), 1, 3)
start_time(g) = (starts[g] - spinup_steps) * row_dt
block_of(g) = floor(Int, start_time(g) / block_tu)

eps_init = 1e-9; S = 5; Tsim = parse(Float64, get(ENV, "KAPPA_TSIM", "20")); pmin = 0.007; dtout = diffeq_args.dt * 100   # KAPPA_TSIM only for quick tests
inits = SVector{5, Float64}[]
for i in starts, j in 1:S
    q = randn(SVector{5, Float64}); q = eps_init * q / norm(q)
    push!(inits, SVector{5, Float64}(Float64.(u_edge[i, :])) .+ q)
end
@printf("sigma0 = %.3f, edge rows %d (%.2f time units), starts %d, perturbed states %d, block %.1f time units (%d blocks), thirds start at groups %s\n",
        sigma_0, nrows, nrows * row_dt, ngroups, length(inits), block_tu, length(unique(block_of.(1:ngroups))), string([count(g -> third_of(g) == k, 1:ngroups) for k in 1:3]))
for (nm, b) in zip(names, boxes)
    @printf("box %-7s width %s\n", nm, string(round.(b[2] .- b[1]; sigdigits = 3)))
end

pinteg = parallel_integrator(ds, inits; diffeq = diffeq_args)
nst = length(inits); maxk = Int(ceil(Tsim / dtout)) + 2
inb = [falses(nst, maxk) for _ in boxes]
for m in inb; m[:, 1] .= true; end
ts = Float64[pinteg.t]; frac2 = Float64[1.0]
t1 = now(); k = 1
while pinteg.t < Tsim && frac2[end] > pmin             # stop when the largest box (full2) is nearly empty
    step!(pinteg, dtout); global k += 1
    for i in 1:nst
        u = get_state(pinteg, i)
        for (m, b) in zip(inb, boxes); m[i, k] = inbox(b, u); end
    end
    push!(ts, pinteg.t); push!(frac2, count(@view inb[2][:, k]) / nst)
end
K = length(ts)
@printf("integrated to t = %.2f in %s\n", ts[end], string(canonicalize(now() - t1)))

# window of the fit: the first contiguous stretch of the curve from N/N0 = 0.7 down to 0.03 (stable under resampling); fit_curve_all is the rule of driver 1,
# all points with N/N0 in [0.03, 0.7], which can reach into a noisy tail when re-entries into the box occur
function lsq_slope(x, y); xm = mean(x); ym = mean(y); return -sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2); end
function fit_curve(tt, ff)
    i0 = findfirst(f -> f <= 0.7, ff); i0 === nothing && return (NaN, NaN, NaN)
    r = findfirst(f -> f < 0.03, @view ff[i0:end]); i1 = r === nothing ? length(ff) : i0 + r - 2
    i1 - i0 + 1 < 3 && return (NaN, NaN, NaN)
    return (lsq_slope(tt[i0:i1], log.(ff[i0:i1])), tt[i0], tt[i1])
end
function fit_curve_all(tt, ff)
    ii = findall(f -> 0.03 <= f <= 0.7, ff); length(ii) < 3 && return NaN
    return lsq_slope(tt[ii], log.(ff[ii]))
end
# per-group counts: gs[b][:, g] = number of the S states of group g inside box b at each output time
gs = [zeros(Int32, K, ngroups) for _ in boxes]
for (bi, m) in enumerate(inb), g in 1:ngroups, kk in 1:K
    gs[bi][kk, g] = count(@view m[((g - 1) * S + 1):(g * S), kk])
end
function curve(bi, groups)
    acc = zeros(Int, K)
    for g in groups; acc .+= @view gs[bi][:, g]; end
    return acc ./ (S * length(groups))
end
pct(v, p) = isempty(v) ? NaN : v[clamp(round(Int, p * length(v)), 1, length(v))]
all_groups = collect(1:ngroups)
blocks = sort(unique(block_of.(all_groups)))
members = Dict(b => [g for g in all_groups if block_of(g) == b] for b in blocks)
nboot = 2000
CSV.write("escape_curve_$(tag).csv", DataFrame(; t = ts, [Symbol(nm) => curve(bi, all_groups) for (bi, nm) in enumerate(names)]...))
for bi in 1:2
    kap, t0, t1f = fit_curve(ts, curve(bi, all_groups))
    kiid = Float64[]; kblk = Float64[]
    for b in 1:nboot
        r = fit_curve(ts, curve(bi, rand(all_groups, ngroups)))[1]; isnan(r) || push!(kiid, r)
        pick = rand(blocks, length(blocks))
        r = fit_curve(ts, curve(bi, reduce(vcat, [members[x] for x in pick])))[1]; isnan(r) || push!(kblk, r)
    end
    sort!(kiid); sort!(kblk)
    @printf("RESULT box=%s kappa=%.4f tau=%.3f iid_lo=%.4f iid_hi=%.4f block_lo=%.4f block_hi=%.4f starts=%d blocks=%d fit_t0=%.2f fit_t1=%.2f nboot=%d kappa_findall=%.4f\n",
            names[bi], kap, 1 / kap, pct(kiid, 0.05), pct(kiid, 0.95), pct(kblk, 0.05), pct(kblk, 0.95), ngroups, length(blocks), t0, t1f, nboot, fit_curve_all(ts, curve(bi, all_groups)))
end
for k3 in 1:3
    gk = [g for g in all_groups if third_of(g) == k3]
    kfull = fit_curve(ts, curve(1, gk))[1]; kown = fit_curve(ts, curve(2 + k3, gk))[1]
    @printf("THIRD k=%d starts=%d kappa_fullbox=%.4f kappa_ownbox=%.4f\n", k3, length(gk), kfull, kown)
end
