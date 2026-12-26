# Check of the estimators on the one-dimensional escape map: every estimate is compared with the exact value.
# Run from the code folder:  julia --project=. test/escape_map_check.jl
include(joinpath(@__DIR__, "..", "src", "escape_map.jl"))
using .EscapeMaps, Random, Printf

rng = MersenneTwister(20261124)
failures = 0
check(name, ok) = (global failures += !ok; @printf("  %-62s %s\n", name, ok ? "ok" : "FAILED"))

for (s, N) in ((4, 2), (10, 8))
    m = EscapeMap(s, N); ex = exact_values(m)
    @printf("\n=== s = %d, N = %d | exact: lambda %.4f, kappa %.4f, D0 %.4f, alpha %.4f ===\n", s, N, ex.lambda, ex.kappa, ex.D0, ex.alpha)

    # escape rate from the survival curve (fit range 0.03 to 0.7 of the initial number)
    kh = fit_kappa(survival_curve(m, 400_000, 60; rng = rng))
    @printf("kappa from the survival fit: %.4f (exact %.4f)\n", kh, ex.kappa)
    check("kappa within 3 percent", abs(kh - ex.kappa) / ex.kappa < 0.03)

    # share of boundary boxes and basin entropy on the aligned grid (exact formulas hold for an even hole width)
    for n in (2, 3)
        s^n > 2000 && continue
        bc = box_counts(m, n; per_box = 80, rng = rng)
        be = basin_entropy_aligned(m, n; per_box = 400, rng = rng)
        fe = exact_share_aligned(m, n)
        @printf("n = %d: boundary share %.4f (exact %.4f), S_b %.5f (exact %.5f), S_bb %.4f (exact %.4f)\n", n, bc.boundary / bc.boxes, fe, be.Sb, fe * log(2), be.Sbb, log(2))
        check("boundary share equals (N/s)^n", abs(bc.boundary / bc.boxes - fe) < 1e-9)
        check("S_b within 2 percent of (N/s)^n log 2", abs(be.Sb - fe * log(2)) / (fe * log(2)) < 0.02)
        check("S_bb within 1 percent of log 2", abs(be.Sbb - log(2)) / log(2) < 0.01)
    end

    # uncertainty exponent with generic perturbations: 9 values over 2.5 decades from 2^-3, 1e5 pairs each.
    # The estimate carries a window bias (about -10 to -14 percent for alpha down to 0.035, see the calibration).
    eps = [1 // 2^j for j in 3:11]
    fa = fit_alpha_generic(m, eps, 100_000; rng = rng)
    rel = (fa.alpha - ex.alpha) / ex.alpha
    @printf("alpha from sampling: %.4f, 90%% bootstrap interval [%.4f, %.4f], exact %.4f, relative error %+.1f%%\n", fa.alpha, fa.lo, fa.hi, ex.alpha, 100 * rel)
    check("alpha within 25 percent (window bias included)", abs(rel) < 0.25)
end
println(failures == 0 ? "\nAll checks passed." : "\n$failures check(s) FAILED.")
exit(failures == 0 ? 0 : 1)
