# Closed test of the mechanism (rule in results/decision_rule_closed_mechanism_2026-11-27.txt).
# Part A: the Lorenz-84 atmosphere alone at fixed oceanic temperature difference T (ocean held fixed, F = F0 + F1*T,
#   G1 = 0), two runs per T from two different atmospheric states; means of x and Delta with batch means.
# Part D3: one long coupled run per forcing value on the on attractor (reference noise).
# Every mean uses the integrator states at every 10th step; every run is checked against the mean balance of the
# x equation, <Delta> = a (F0 + F1 <T> - <x>).
# usage: julia --project=. -t 4 scripts/closed_mechanism.jl <output folder> <edge folder>
include(joinpath(@__DIR__, "..", "src", "stommel_l84.jl"))
using .StommelL84, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEq, JLD2, Printf, Dates

const SC = 5000.0
const DT = 7.5e-6
const QUICK = get(ENV, "QUICK", "0") == "1"   # smoke test: two T values, one forcing value, short runs
const TSPIN_A, TRUN_A, NB_A = QUICK ? (0.02, 0.05, 2) : (2.0, 500.0, 10)
const TSPIN_C, TRUN_C, NB_C = QUICK ? (0.02, 0.05, 2) : (10.0, 500.0, 10)

outdir = ARGS[1]; edgedir = ARGS[2]
mkpath(outdir)
Tgrid = QUICK ? [0.0, 0.6] : vcat(0.0, [round(0.46 + 0.01 * i, digits = 2) for i in 0:34])
sigmas = QUICK ? [0.9] : [0.800, 0.830, 0.850, 0.870, 0.890, 0.900, 0.910, 0.920, 0.923, 0.926]

"Scaled model with the ocean held fixed: the atmospheric part is computed by the same function as in the coupled model."
function rhs_atm!(du, u, p, t)
    rhs_scaled!(du, u, p, t)
    du[4] = 0.0; du[5] = 0.0
    return nothing
end

make_integ(f, u0, p) = init(ODEProblem(f, collect(u0), (0.0, 1e6), p), DP5(); adaptive = false, dt = DT,
                            save_everystep = false, save_start = false, save_end = false, dense = false, maxiters = typemax(Int))

"Run of length tlen after spin-up tspin; nb batch means of (T, S, x, Delta) from every 10th integrator state."
function batch_run(f, u0, p, tspin, tlen, nb)
    integ = make_integ(f, u0, p)
    for _ in 1:round(Int, tspin / DT); step!(integ); end
    nper = round(Int, tlen / DT / nb); B = zeros(nb, 4)
    for b in 1:nb
        acc = zeros(4); cnt = 0
        for st in 1:nper
            step!(integ)
            st % 10 == 0 || continue
            u = integ.u
            acc[1] += u[4]; acc[2] += u[5]; acc[3] += SC * u[1]; acc[4] += SC^2 * (u[2]^2 + u[3]^2); cnt += 1
        end
        B[b, :] .= acc ./ cnt
    end
    return B
end

# start states
f9 = joinpath(edgedir, "edge_s0900_n2000.jld2")
a1, a2 = load(f9, "a1"), load(f9, "a2")
p0 = parameters_scaled(0.9)
@assert p0[9] == 0.0 "G1 must be zero"
@assert p0[7] == 0.1 && p0[6] == 8.0 && p0[2] == 4.0 && p0[1] == 0.25
ons = Dict{Float64,Vector{Float64}}()
for s0 in sigmas
    f = joinpath(edgedir, @sprintf("edge_s%04d_n2000.jld2", round(Int, 1000 * s0)))
    b1, b2 = load(f, "a1"), load(f, "a2")
    ons[s0] = Vector{Float64}(b1[4] - b1[5] > 0 ? b1 : b2)
end

jobs = vcat([(:atm, T, r) for T in Tgrid for r in 1:2], [(:cpl, s0, 0) for s0 in sigmas])
res = Vector{Any}(undef, length(jobs))
t0 = now()
Threads.@threads :dynamic for j in eachindex(jobs)
    kind, v, r = jobs[j]
    if kind == :atm
        a = r == 1 ? a1 : a2
        u0 = [a[1], a[2], a[3], v, 0.4]
        res[j] = batch_run(rhs_atm!, u0, p0, TSPIN_A, TRUN_A, NB_A)
    else
        res[j] = batch_run(rhs_scaled!, ons[v], parameters_scaled(v), TSPIN_C, TRUN_C, NB_C)
    end
    @printf("job %s %.3f %d done [%s]\n", kind, v, r, string(canonicalize(now() - t0))); flush(stdout)
end

balance(B) = (m = vec(sum(B, dims = 1)) ./ size(B, 1); m[4] - 0.25 * (8.0 + 0.1 * m[1] - m[3]))
open(joinpath(outdir, "uncoupled_runs.csv"), "w") do io
    println(io, "T,run,mean_x,mean_D,balance_resid,", join(["bx$b" for b in 1:NB_A], ","), ",", join(["bD$b" for b in 1:NB_A], ","))
    for (j, (kind, v, r)) in enumerate(jobs)
        kind == :atm || continue
        B = res[j]; m = vec(sum(B, dims = 1)) ./ size(B, 1)
        @printf(io, "%.2f,%d,%.8f,%.8f,%.3e,%s,%s\n", v, r, m[3], m[4], balance(B),
                join((@sprintf("%.8f", x) for x in B[:, 3]), ","), join((@sprintf("%.8f", x) for x in B[:, 4]), ","))
    end
end
open(joinpath(outdir, "coupled_long.csv"), "w") do io
    println(io, "sigma0,batch,T,S,x,D")
    for (j, (kind, v, r)) in enumerate(jobs)
        kind == :cpl || continue
        B = res[j]
        for b in 1:size(B, 1)
            @printf(io, "%.3f,%d,%.8f,%.8f,%.8f,%.8f\n", v, b, B[b, 1], B[b, 2], B[b, 3], B[b, 4])
        end
    end
end
worst = maximum(abs(balance(res[j])) for j in eachindex(jobs))
@printf("largest balance residual over all runs: %.2e\n", worst)
println("all done [", canonicalize(now() - t0), "]")
