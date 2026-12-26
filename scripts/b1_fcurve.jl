# Share f(eps) of uncertain pairs of the escape map (benchmark B1) on a long grid of perturbation sizes, with generic
# sizes in bands [eps, 2 eps). Used to find the origin of the window bias of the sampled uncertainty exponent.
# Usage:  julia --project=. scripts/b1_fcurve.jl OUTFILE NPAIRS BITS KMIN KMAX s1,N1 s2,N2 ...
# eps = 2^-k for k = KMIN..KMAX; one line per (map, k): s N k eps npairs_used nuncertain f; seed 1000 s + N + 7 bits.
include(joinpath(@__DIR__, "..", "src", "escape_map.jl"))
using .EscapeMaps, Random, Printf
out = ARGS[1]; npairs = parse(Int, ARGS[2]); bits = parse(Int, ARGS[3]); kmin = parse(Int, ARGS[4]); kmax = parse(Int, ARGS[5])
maps = [Tuple(parse.(Int, split(a, ","))) for a in ARGS[6:end]]
open(out, "w") do io
    println(io, "# s N k eps npairs nuncertain f   (bits = $bits)")
    for (s, N) in maps
        m = EscapeMap(s, N); rng = MersenneTwister(1000 * s + N + 7 * bits)
        t0 = time()
        for k in kmin:kmax
            ind = uncertain_indicators_generic(m, 1 // big(2)^k, npairs; rng = rng, bits = bits)
            @printf(io, "%d %d %d %.6e %d %d %.8e\n", s, N, k, 2.0^-k, length(ind), count(ind), count(ind) / length(ind))
            flush(io)
        end
        @printf(io, "# map (%d,%d) done in %.0f s\n", s, N, time() - t0)
    end
end
