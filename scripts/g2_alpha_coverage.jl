# Gate G2-A, uncertainty exponent on the escape map (benchmark B1): coverage and bias of the estimators of
# src/alpha_estimators.jl on maps that were not used to design them. Protocol: results/decision_rule_g2_benchmarks_2026-11-25.txt
# Usage:  julia --project=. scripts/g2_alpha_coverage.jl OUTFILE NREP NPAIRS s1,N1 s2,N2 ...
# Per replicate: eps = 2^-k, k = 1 .. ceil(log2 s) + 30, NPAIRS pairs per eps in 200 bands, W = 9, S = 6, 200 bootstrap
# resamples, seed 100000 s + 1000 N + r + 13 NPAIRS.
include(joinpath(@__DIR__, "..", "src", "escape_map.jl"))
include(joinpath(@__DIR__, "..", "src", "alpha_estimators.jl"))
using .EscapeMaps, .AlphaEstimators, Random, Printf
out = ARGS[1]; nrep = parse(Int, ARGS[2]); npairs = parse(Int, ARGS[3])
maps = [Tuple(parse.(Int, split(a, ","))) for a in ARGS[4:end]]
open(out, "w") do io
    println(io, "# s N alpha npairs r i0 ok | per kind (plain, lin): shift0 lo0 hi0 mean mlo mhi ulo uhi")
    for (s, N) in maps
        m = EscapeMap(s, N); alpha = exact_values(m).alpha
        K = ceil(Int, log2(s)) + 30; eps = [2.0^-k for k in 1:K]; t0 = time()
        for r in 1:nrep
            rng = MersenneTwister(100000 * s + 1000 * N + r + 13 * npairs)
            inds = Vector{Vector{Bool}}(); bst = Vector{Vector{Int}}()
            for k in 1:K
                v, b = uncertain_indicators_generic(m, 1 // big(2)^k, npairs; rng = rng, bands = true)
                push!(inds, v); push!(bst, b)
            end
            est = alpha_estimate(eps, inds, bst; W = 9, S = 6, nboot = 200, level = 0.9, rng = rng)
            i0 = est.i0 === nothing ? -1 : est.i0
            @printf(io, "%d %d %.6f %d %d %d %d", s, N, alpha, npairs, r, i0, est.ok ? 1 : 0)
            if est.ok
                for kind in (:plain, :lin)
                    e = est.est[kind]
                    @printf(io, " | %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f", e.point, e.lo, e.hi, e.mean, e.mlo, e.mhi, e.ulo, e.uhi)
                end
            end
            print(io, "\n"); flush(io)
        end
        @printf(io, "# map (%d,%d) npairs %d: %d replicates in %.0f s\n", s, N, npairs, nrep, time() - t0)
    end
end
