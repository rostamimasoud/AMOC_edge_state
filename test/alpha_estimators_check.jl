# Check of the alpha estimators on synthetic shares f = min(0.5, A eps^alpha + B eps) with binomial noise in bands.
# The model estimator must recover alpha within 3 percent where the plain slope is biased by the linear term.
# Run from the code folder:  julia --project=. test/alpha_estimators_check.jl
include(joinpath(@__DIR__, "..", "src", "alpha_estimators.jl"))
using .AlphaEstimators, Random, Printf, Statistics
rng = MersenneTwister(3); failures = 0
function synth(alpha, A, B, eps; nb = 200, per = 500, rng)
    inds = Vector{Vector{Bool}}(); bst = Vector{Vector{Int}}()
    for e in eps
        p = clamp(min(0.5, A * e^alpha + B * e), 1e-9, 1.0)
        v = rand(rng, nb * per) .< p
        push!(inds, v); push!(bst, collect(1:per:(nb * per)))
    end
    return inds, bst
end
eps = [2.0^-k for k in 1:24]
@printf("%-7s %-6s %-8s %-8s %-8s\n", "alpha", "B/A", "plain", "lin", "i0")
for (alpha, BA) in ((0.5, -0.8), (0.2, -0.5), (0.1, -0.3), (0.5, 0.0))
    A = 0.6
    est = [alpha_estimate(eps, synth(alpha, A, BA * A, eps; rng = rng)...; nboot = 50, rng = rng) for _ in 1:10]
    pl = mean(e.est[:plain].point for e in est); li = mean(e.est[:lin].point for e in est)
    @printf("%-7.3f %-6.2f %+7.1f%% %+7.1f%% %4d\n", alpha, BA, 100 * (pl / alpha - 1), 100 * (li / alpha - 1), est[1].i0)
    global failures += !(abs(li / alpha - 1) < 0.03)
end
println(failures == 0 ? "All checks passed (model estimator within 3 percent)." : "$failures check(s) FAILED.")
exit(failures == 0 ? 0 : 1)
