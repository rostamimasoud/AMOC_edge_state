# Escape rate kappa of the chaotic saddle from an edge-tracking pseudo-trajectory (legacy environment, Julia 1.8.5).
# Estimator check V0 (a) and (d) of results/decision_rule_step2_predictions_2026-11-30.txt, sections 1.3 and 1.4.
# Copy of escape_rate_driver2.jl: integration, start points, perturbations and random draws unchanged, so that box full1 with the stored
# window reproduces the stored kappa. Added (after the unchanged part, own random generator):
#   box V0 of rule 1.4: rectangle in (T, S) centred on the mean of the track after the spin-up, half-widths 0.25 of |mean of O - mean of E|
#   per coordinate (mean of E = the same track mean); exclusion check against O and C (gap >= 3 standard deviations in at least one
#   coordinate); if it fails, every half-width whose gap is below 3 is halved once; if it still fails, the box is VOID.
#   N(t) = members that have not yet left the box (first exit); window of rule 1.3: t_a = first time N/N0 <= 0.9, t_b = last time
#   N >= max(30, 0.05 N0); interval = union of the 95 percent bootstrap over members (1000 resamples, seed 20261130) and the
#   range over the three thirds of the start points; reported beside it: the bootstrap over start points (groups of the 5 perturbed
#   members), the share of members outside the box at the first output time, and the share that leave the box and re-enter it before t_b.
#   The integration goes on past the stop of driver 2 while N >= max(30, 0.05 N0), up to V0_TSIM time units (default 40); the
#   driver-2 part uses only the output times up to its own stop.
#
# usage: julia --project=<amoc-edgetrack> escape_rate_v0.jl <sigma0> <edge file .h5 or .f32> <spinup rows> <stride in rows> <tag> <block length, time units> <F1> <attractor file>
# attractor file: key=value text with O_T O_S O_sdT O_sdS C_T C_S C_sdT C_sdS (written by scripts/v0_pulse.jl).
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
attr = Dict(begin kv = split(w, "="); kv[1] => parse(Float64, kv[2]) end for w in split(read(ARGS[8], String)) if occursin("=", w))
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

# box V0 of rule 1.4, fixed from positions and spreads before the integration
vc = [mean(Float64.(post[:, 4])), mean(Float64.(post[:, 5]))]
mO = [attr["O_T"], attr["O_S"]]; sO = [attr["O_sdT"], attr["O_sdS"]]
mC = [attr["C_T"], attr["C_S"]]; sC = [attr["C_sdT"], attr["C_sdS"]]
vh0 = 0.25 .* abs.(mO .- vc)
gaps(h, m, s) = (abs.(m .- vc) .- h) ./ s
excl_ok(h) = maximum(gaps(h, mO, sO)) >= 3 && maximum(gaps(h, mC, sC)) >= 3
vh = copy(vh0); halved = "none"
if !excl_ok(vh)
    fail = [any(gaps(vh, m, s)[j] < 3 for (m, s) in ((mO, sO), (mC, sC)) if maximum(gaps(vh, m, s)) < 3) for j in 1:2]
    vh[fail] ./= 2; halved = join(["T", "S"][fail])
end
v0_void = !excl_ok(vh)
gO0 = gaps(vh0, mO, sO); gC0 = gaps(vh0, mC, sC); gO = gaps(vh, mO, sO); gC = gaps(vh, mC, sC)
@printf("V0BOX centre_T=%.6f centre_S=%.6f hw0_T=%.6f hw0_S=%.6f hw_T=%.6f hw_S=%.6f halved=%s gapO0_T=%.3f gapO0_S=%.3f gapC0_T=%.3f gapC0_S=%.3f gapO_T=%.3f gapO_S=%.3f gapC_T=%.3f gapC_S=%.3f status=%s\n",
        vc[1], vc[2], vh0[1], vh0[2], vh[1], vh[2], halved, gO0..., gC0..., gO..., gC..., v0_void ? "VOID" : "OK")
inv0(u) = abs(u[4] - vc[1]) <= vh[1] && abs(u[5] - vc[2]) <= vh[2]

pinteg = parallel_integrator(ds, inits; diffeq = diffeq_args)
nst = length(inits); maxk = Int(ceil(Tsim / dtout)) + 2
inb = [falses(nst, maxk) for _ in boxes]
for m in inb; m[:, 1] .= true; end
ts = Float64[pinteg.t]; frac2 = Float64[1.0]
v0_nmin = max(30, 0.05 * nst); v0_tsim = parse(Float64, get(ENV, "V0_TSIM", "40"))
exit_k = fill(typemax(Int), nst); reent_k = fill(typemax(Int), nst); nalive = nst
t1 = now(); k = 1; K0 = 0
while (K0 == 0 && pinteg.t < Tsim && frac2[end] > pmin) || (!v0_void && nalive >= v0_nmin && pinteg.t < v0_tsim)
    if K0 == 0 && !(pinteg.t < Tsim && frac2[end] > pmin)   # stop of driver 2
        global K0 = k
    end
    step!(pinteg, dtout); global k += 1
    for i in 1:nst
        u = get_state(pinteg, i)
        if K0 == 0
            for (m, b) in zip(inb, boxes); m[i, k] = inbox(b, u); end
        end
        if exit_k[i] == typemax(Int)
            if !inv0(u)
                exit_k[i] = k; global nalive -= 1
            end
        elseif reent_k[i] == typemax(Int) && inv0(u)
            reent_k[i] = k
        end
    end
    push!(ts, pinteg.t); K0 == 0 && push!(frac2, count(@view inb[2][:, k]) / nst)
end
K0 == 0 && (K0 = k)
ts_all = ts; ts = ts_all[1:K0]
K = length(ts)
@printf("integrated to t = %.2f in %s (driver-2 part to t = %.2f)\n", ts_all[end], string(canonicalize(now() - t1)), ts[end])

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

# ---- estimator of rules 1.3 and 1.4 (box V0, first exit, window [t_a, t_b]) ----
if v0_void
    println("V0RESULT status=VOID")
else
    KA = length(ts_all)
    group_of(i) = (i - 1) ÷ S + 1
    gexit = [zeros(Int, KA + 1) for _ in 1:ngroups]          # exits per output index and start point
    for i in 1:nst
        gexit[group_of(i)][min(exit_k[i], KA + 1)] += 1
    end
    function surv(groups)                                    # N(t) for a multiset of start points
        h = zeros(Int, KA + 1)
        for g in groups; h .+= gexit[g]; end
        return S * length(groups) .- cumsum(h)[1:KA]
    end
    function fit_v0(N)
        N0 = N[1]; nmin = max(30, 0.05 * N0)
        ia = findfirst(n -> n <= 0.9 * N0, N); ib = findlast(n -> n >= nmin, N)
        (ia === nothing || ib === nothing || ib - ia + 1 < 3) && return (NaN, NaN, NaN, false)
        return (lsq_slope(ts_all[ia:ib], log.(N[ia:ib] ./ N0)), ts_all[ia], ts_all[ib], N[end] < nmin)
    end
    kv, ta, tb, closed = fit_v0(surv(all_groups))
    function surv_m(ms)                                      # N(t) for a multiset of members
        h = zeros(Int, KA + 1)
        for i in ms; h[min(exit_k[i], KA + 1)] += 1; end
        return length(ms) .- cumsum(h)[1:KA]
    end
    rng = MersenneTwister(20261130)
    kb = Float64[]; kg = Float64[]
    for b in 1:1000                                          # primary: members; secondary (reported): start points
        r = fit_v0(surv_m(rand(rng, 1:nst, nst)))[1]; isnan(r) || push!(kb, r)
    end
    for b in 1:1000
        r = fit_v0(surv(rand(rng, all_groups, ngroups)))[1]; isnan(r) || push!(kg, r)
    end
    sort!(kb); sort!(kg)
    q(v, p) = isempty(v) ? NaN : v[clamp(round(Int, p * length(v)), 1, length(v))]
    k3 = [fit_v0(surv([g for g in all_groups if third_of(g) == j]))[1] for j in 1:3]
    lo = min(q(kb, 0.025), minimum(k3)); hi = max(q(kb, 0.975), maximum(k3))
    kbidx = isnan(tb) ? length(ts_all) : findlast(t -> t <= tb, ts_all)
    nre = count(i -> reent_k[i] <= kbidx, 1:nst); nleft = count(i -> exit_k[i] <= kbidx, 1:nst)
    @printf("V0RESULT status=OK kappa=%.4f lo=%.4f hi=%.4f boot_lo=%.4f boot_hi=%.4f nboot=%d bootstart_lo=%.4f bootstart_hi=%.4f start_outside=%.4f third1=%.4f third2=%.4f third3=%.4f t_a=%.4f t_b=%.4f N0=%d nmin=%.1f reached_nmin=%s reentry_share=%.4f reentry_share_of_leavers=%.4f t_end=%.2f\n",
            kv, lo, hi, q(kb, 0.025), q(kb, 0.975), length(kb), q(kg, 0.025), q(kg, 0.975), count(u -> !inv0(u), inits) / nst, k3..., ta, tb, nst, v0_nmin, string(closed), nre / nst, nre / max(nleft, 1), ts_all[end])
    tt(k) = k == typemax(Int) ? NaN : ts_all[k]
    CSV.write("v0_members_$(tag).csv", DataFrame(member = 1:nst, start = group_of.(1:nst), third = third_of.(group_of.(1:nst)),
                                                  t_exit = tt.(exit_k), t_reentry = tt.(reent_k)))
    CSV.write("v0_survival_$(tag).csv", DataFrame(t = ts_all, N = surv(all_groups)))
end
