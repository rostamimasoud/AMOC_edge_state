# Calibration of the sampled uncertainty exponent on the exactly solvable escape map (benchmark B1).
# Design: generic perturbation sizes in bands, 9 values of eps over 2.5 decades from 2^-3, 1e5 pairs per eps,
# 30 replicates per map. Run:  julia --project=. scripts/b1_alpha_calibration.jl
include(joinpath(@__DIR__, "..", "src", "escape_map.jl"))
using .EscapeMaps, Random, Printf, Statistics
rng = MersenneTwister(11)
# f(eps) for a generic perturbation: check against double precision for small s where it is valid
let m = EscapeMap(4,2)
    @printf("check s=4: f(generic) vs f(double precision, eps jittered)\n")
    for j in (3,6,9)
        fg = mean(uncertain_indicators_generic(m, 1//2^j, 200_000; rng=rng))
        fd = mean([uncertain_fraction(m, 2.0^-j*(1+rand(rng)), 1000; rng=rng).fraction for _ in 1:200])
        @printf("  eps=2^-%d: generic %.4f   double %.4f\n", j, fg, fd)
    end
end
function study(s; ndec = 2.5, npairs = 100_000, nrep = 30)
    m = EscapeMap(s, s - 2); ex = exact_values(m)
    nj = round(Int, ndec * log2(10)); js = 3:3+nj
    eps = [1 // 2^j for j in js]
    errs = Float64[]; cover = Bool[]
    for r in 1:nrep
        fa = fit_alpha_generic(m, eps, npairs; nboot = 100, rng = rng)
        push!(errs, (fa.alpha - ex.alpha) / ex.alpha); push!(cover, fa.lo <= ex.alpha <= fa.hi)
    end
    return (alpha = ex.alpha, bias = mean(errs), sd = std(errs), medabs = median(abs.(errs)), cov = mean(cover), abserr = median(abs.(errs .* ex.alpha)))
end
@printf("\ndesign: generic eps in bands over 2.5 decades from 2^-3 (9 values), 1e5 pairs per eps, 30 replicates per map\n")
@printf("%-10s %-8s %-9s %-9s %-11s %-9s %-8s\n","(s,N)","alpha","bias","sd","median|err|","abs err","coverage")
for s in (4, 6, 10, 20, 50, 100, 300)
    r = study(s)
    @printf("(%d,%d)  %8.4f %+8.1f%% %8.1f%% %9.1f%% %10.4f %8.2f\n", s, s-2, r.alpha, 100*r.bias, 100*r.sd, 100*r.medabs, r.abserr, r.cov)
end
