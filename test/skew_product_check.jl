# Check of the skew product benchmark: the sampled uncertainty exponent equals kappa / lambda_max, not kappa / lambda_slow.
# Run from the code folder:  julia --project=. test/skew_product_check.jl
include(joinpath(@__DIR__, "..", "src", "skew_product.jl"))
using .SkewProducts, Random, Printf
rng = MersenneTwister(5); failures = 0
@printf("%-6s %-10s %-10s %-12s %-10s\n", "a", "alpha", "measured", "rel. error", "slow-exponent value")
for a in (1.1, 1.3, 1.6)
    m = SkewProduct(3, a); ex = exact_values(m)
    fit = fit_alpha_skew(m, [1 // 2^j for j in 6:2:24], 40_000; rng = rng)
    rel = (fit.alpha - ex.alpha) / ex.alpha
    @printf("%-6.2f %-10.4f %-10.4f %+10.1f%% %10.1f\n", a, ex.alpha, fit.alpha, 100 * rel, ex.alpha_if_slow_exponent)
    global failures += !(abs(rel) < 0.10)
end
println(failures == 0 ? "All checks passed (alpha within 10 percent of kappa / lambda_max)." : "$failures check(s) FAILED.")
exit(failures == 0 ? 0 : 1)
