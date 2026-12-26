# Checks of the pair sampler of the skew product (gate G2-B). Run from the code folder:  julia --project=. test/skew_pairs_check.jl
# 1. The sign rule sign(x - h(y)) agrees with the final state of the iterated map (BigFloat, 512 bits).
# 3. With a slow component (g = 1, 10) the mean probability equals the share of an independent construction with sampled x.
# 2. For the fast-only design (g = 0) the mean probability equals the mean graph difference / 2L of graph_differences
#    (within 4 standard errors of the band means; both draw one perturbation size per band).
include(joinpath(@__DIR__, "..", "src", "skew_product.jl"))
using .SkewProducts, Random, Printf, Statistics
rng = MersenneTwister(17); failures = 0
println("1. sign rule against iteration (300 points per map)")
for (s, a) in ((3, 1.1), (3, 1.6), (20, 1.05), (3, 1.01))
    m = SkewProduct(s, a); L = box_halfwidth(m); P = ceil(Int, 40 / log(a))
    agree = 0; open_ = 0
    for _ in 1:300
        d = rand(rng, 0:s - 1, P); x = L * (2 * rand(rng) - 1)
        st, _ = final_state_by_iteration(m, x, d)
        st == 0 && (open_ += 1; continue)
        agree += (st == Int(sign(x - graph_value(m, d))))
    end
    @printf("   (s, a) = (%d, %.2f): %d of %d agree, %d not escaped within %d digits\n", s, a, agree, 300 - open_, open_, P)
    global failures += (agree != 300 - open_) || open_ > 3
end
println("2. fast-only pairs against graph_differences")
for (s, a) in ((3, 1.3), (3, 1.6), (5, 1.5))
    m = SkewProduct(s, a); L = box_halfwidth(m)
    for k in (4, 10)
        e = 1 // big(2)^k
        p, ind, bst = pair_probabilities(m, e, 200_000; g = 0.0, rng = rng)
        gd = graph_differences(m, e, 200_000; rng = rng) / (2L)          # 100 bands
        bm = [mean(p[bst[j]:(j < length(bst) ? bst[j + 1] - 1 : length(p))]) for j in eachindex(bst)]
        se_p = std(bm) / sqrt(length(bm)); se_gd = se_p * sqrt(length(bm) / 100)   # band noise dominates both
        z = (mean(p) - gd) / sqrt(se_p^2 + se_gd^2)
        @printf("   (s, a) = (%d, %.2f), eps = 2^-%d: mean p %.5f, graph difference / 2L %.5f, z %+.2f, labels %.5f\n",
                s, a, k, mean(p), gd, z, mean(ind))
        global failures += !(abs(z) < 4)
    end
end
println("3. pairs with a slow component (g = 1, 10) against an independent BigFloat construction with sampled x")
# Independent construction: y from random digits, y' = y + r sin(theta) in BigFloat, digits of y' by repeated multiplication,
# x uniform in [-L, L], final states sign(x - h(y)) and sign(x + 2L g r cos(theta) - h(y')); one (r, theta) per band.
function independent_share(m, e, g, nbands, per, rng)
    s = m.s; L = box_halfwidth(m); P = depth_digits(m, Float64(e)); cnt = 0; n = 0; bmeans = Float64[]
    setprecision(BigFloat, ceil(Int, P * log2(s)) + 64) do
        for _ in 1:nbands
            r = BigFloat(e) * (1 + rand(rng)); th = pi * rand(rng)
            dv = r * sin(BigFloat(th)); dx = 2L * g * Float64(r) * cos(th)
            c0 = 0; n0 = 0
            for _ in 1:per
                d = rand(rng, 0:s - 1, P)
                y = sum(BigFloat(d[i]) / BigFloat(s)^i for i in 1:P) + dv
                y >= 1 && continue
                d2 = Vector{Int}(undef, P); z = y
                for i in 1:P; z *= s; d2[i] = Int(floor(z)); z -= d2[i]; end
                x = L * (2 * rand(rng) - 1)
                c0 += sign(x - graph_value(m, d)) != sign(x + dx - graph_value(m, d2)); n0 += 1
            end
            cnt += c0; n += n0; push!(bmeans, c0 / max(n0, 1))
        end
    end
    return cnt / n, std(bmeans) / sqrt(length(bmeans))
end
for (s, a, g, k) in ((3, 1.3, 1.0, 6), (3, 1.3, 10.0, 6), (5, 1.5, 1.0, 9), (3, 1.6, 10.0, 9))
    m = SkewProduct(s, a); e = 1 // big(2)^k
    p, ind, bst = pair_probabilities(m, e, 100_000; g = g, nbands = 1000, rng = rng)
    bm = [mean(p[bst[j]:(j < length(bst) ? bst[j + 1] - 1 : length(p))]) for j in eachindex(bst)]
    fi, se_i = independent_share(m, e, g, 1000, 40, rng)
    z = (mean(p) - fi) / sqrt((std(bm) / sqrt(length(bm)))^2 + se_i^2)
    @printf("   (s, a) = (%d, %.2f), g = %g, eps = 2^-%d: mean p %.5f, independent %.5f, z %+.2f\n", s, a, g, k, mean(p), fi, z)
    global failures += !(abs(z) < 4)
end
println(failures == 0 ? "All checks passed." : "$failures check(s) FAILED.")
exit(failures == 0 ? 0 : 1)
