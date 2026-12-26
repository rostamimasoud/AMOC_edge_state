# Runs of the alpha estimators (src/alpha_estimators.jl) on maps of the design set of gate G2, with every window shift written
# out, to set the grid length, the number of shifts and the fit before the protocol is fixed.
# Usage:  julia --project=. scripts/g2_alpha_design.jl OUTFILE NREP NPAIRS W S EXTRA s1,N1 s2,N2 ...
# Grid eps = 2^-k, k = 1 .. ceil(log2 s) + EXTRA; seed 100000 s + 1000 N + r + 7 NPAIRS (differs from the verdict runs).
include(joinpath(@__DIR__, "..", "src", "escape_map.jl"))
include(joinpath(@__DIR__, "..", "src", "alpha_estimators.jl"))
using .EscapeMaps, .AlphaEstimators, Random, Printf
out = ARGS[1]; nrep = parse(Int, ARGS[2]); npairs = parse(Int, ARGS[3]); W = parse(Int, ARGS[4]); S = parse(Int, ARGS[5])
extra = parse(Int, ARGS[6]); maps = [Tuple(parse.(Int, split(a, ","))) for a in ARGS[7:end]]
v2s(v) = join([@sprintf("%.6f", x) for x in v], ",")
open(out, "w") do io
    println(io, "# s N alpha npairs r K i0 ok kind points(shift 0..S) los his    (W = $W, S = $S)")
    for (s, N) in maps
        m = EscapeMap(s, N); alpha = exact_values(m).alpha
        K = ceil(Int, log2(s)) + extra; eps = [2.0^-k for k in 1:K]; t0 = time()
        for r in 1:nrep
            rng = MersenneTwister(100000 * s + 1000 * N + r + 7 * npairs)
            inds = Vector{Vector{Bool}}(); bst = Vector{Vector{Int}}()
            for k in 1:K
                v, b = uncertain_indicators_generic(m, 1 // big(2)^k, npairs; rng = rng, bands = true)
                push!(inds, v); push!(bst, b)
            end
            est = alpha_estimate(eps, inds, bst; W = W, S = S, nboot = 200, level = 0.9, rng = rng)
            i0 = est.i0 === nothing ? -1 : est.i0
            if est.ok
                for kind in (:plain, :lin)
                    e = est.est[kind]
                    @printf(io, "%d %d %.6f %d %d %d %d 1 %s %s %s %s\n", s, N, alpha, npairs, r, K, i0, kind, v2s(e.shifts), v2s(e.los), v2s(e.his))
                end
            else
                @printf(io, "%d %d %.6f %d %d %d %d 0 none\n", s, N, alpha, npairs, r, K, i0)
            end
            flush(io)
        end
        @printf(io, "# map (%d,%d) npairs %d: %d replicates in %.0f s\n", s, N, npairs, nrep, time() - t0)
    end
end
