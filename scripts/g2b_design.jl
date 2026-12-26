# Runs of the frozen alpha estimators of gate G2-A (src/alpha_estimators.jl: W = 9, S = 6, plateau cut, bands, bootstrap) on
# skew-product maps (benchmark B2) with sampled final states of pairs. Every window shift is written out, for the sampled labels
# and for the noiseless shares (mean exact probability of the same pairs, window start of the labels).
# Usage:  julia --project=. scripts/g2b_design.jl OUTFILE NREP NPAIRS K DEPTHFACTOR SEEDOFFSET s1,a1,g1 s2,a2,g2 ...
# Grid eps = 2^-k, k = 1 .. K; seed 100000 s + round(Int, 1e4 a) + 1000 g + r + 7 NPAIRS + SEEDOFFSET.
include(joinpath(@__DIR__, "..", "src", "skew_product.jl"))
include(joinpath(@__DIR__, "..", "src", "alpha_estimators.jl"))
using .SkewProducts, .AlphaEstimators, Random, Printf
out = ARGS[1]; nrep = parse(Int, ARGS[2]); npairs = parse(Int, ARGS[3]); K = parse(Int, ARGS[4])
dfac = parse(Float64, ARGS[5]); soff = parse(Int, ARGS[6])
conds = [(parse(Int, split(c, ",")[1]), parse(Float64, split(c, ",")[2]), parse(Float64, split(c, ",")[3])) for c in ARGS[7:end]]
v2s(v) = join([@sprintf("%.6f", x) for x in v], ",")
const W = 9; const S = 6
open(out, "w") do io
    println(io, "# s a g alpha npairs r K i0 ok | label plain: shifts los his mean mlo mhi | label lin: same | noiseless plain shifts | noiseless lin shifts | f labels | f noiseless")
    for (s, a, g) in conds
        m = SkewProduct(s, a); alpha = exact_values(m).alpha
        eps = [2.0^-k for k in 1:K]; t0 = time()
        for r in 1:nrep
            rng = MersenneTwister(100000 * s + round(Int, 1e4 * a) + 1000 * round(Int, g) + r + 7 * npairs + soff)
            inds = Vector{Vector{Bool}}(); bst = Vector{Vector{Int}}(); fn = Float64[]
            for k in 1:K
                p, ind, b = pair_probabilities(m, 1 // big(2)^k, npairs; g = g, depthfactor = dfac, rng = rng)
                push!(inds, ind); push!(bst, b); push!(fn, sum(p) / length(p))
            end
            est = alpha_estimate(eps, inds, bst; W = W, S = S, nboot = 200, level = 0.9, rng = rng)
            i0 = est.i0 === nothing ? -1 : est.i0
            @printf(io, "%d %.6f %.3f %.6f %d %d %d %d %d", s, a, g, alpha, npairs, r, K, i0, est.ok ? 1 : 0)
            if est.ok
                for kind in (:plain, :lin)
                    e = est.est[kind]
                    @printf(io, " | %s %s %s %.6f %.6f %.6f", v2s(e.shifts), v2s(e.los), v2s(e.his), e.mean, e.mlo, e.mhi)
                end
                for kind in (:plain, :lin)
                    sh = [kind === :plain ? fit_plain(log.(eps[i0 + j:i0 + j + W - 1]), log.(fn[i0 + j:i0 + j + W - 1])) :
                          fit_lin(eps[i0 + j:i0 + j + W - 1], fn[i0 + j:i0 + j + W - 1]) for j in 0:S]
                    @printf(io, " | %s", v2s(sh))
                end
                @printf(io, " | %s | %s", v2s(est.f), v2s(fn))
            end
            print(io, "\n"); flush(io)
        end
        @printf(io, "# cond (%d,%.4f,g=%.1f) npairs %d: %d replicates in %.0f s\n", s, a, g, npairs, nrep, time() - t0)
    end
end
