# One-dimensional piecewise-linear escape map with exactly known exponents.
#
# The map acts on the interval [0, 1]. The interval is cut into s equal pieces. A block of
# m = s - N neighbouring pieces in the middle is a hole. A point that lands in the left half of the
# hole is sent to the attractor xa (to the right of [0, 1]), a point in the right half of the hole to
# the attractor xb (to the left of [0, 1]). Every other piece k is stretched onto [0, 1] by
# x -> s*x - k. The points that never leave form a Cantor set. For this map
#
#   unstable Lyapunov exponent        lambda = log(s)
#   escape rate                       kappa  = log(s / N)
#   box dimension of the boundary     D0     = log(N) / log(s)
#   uncertainty exponent              alpha  = 1 - D0 = kappa / lambda   (holds exactly)
#   share of uncertain boxes          f(eps) = (N/s)^n  for eps = s^(-n)
#   basin entropy of aligned boxes    S_b(eps) = f(eps) * log(2)         (hole split in equal halves)
#
# These values are the reference for the estimators of the uncertainty exponent, the escape rate and
# the basin entropy that are applied to the climate models later.

module EscapeMaps

using Random, Statistics

export EscapeMap, exact_values, label, step_map, uncertain_fraction, fit_alpha,
       survival_curve, fit_kappa, box_counts, basin_entropy_aligned, bootstrap_interval,
       digits_of, uncertain_indicators_digits, fit_alpha_digits, exact_share_aligned,
       uncertain_indicators_generic, fit_alpha_generic

struct EscapeMap
    s::Int        # number of pieces and slope of every retained branch
    N::Int        # number of retained pieces, 1 <= N < s, s - N even
    xa::Float64   # attractor reached through the left half of the hole
    xb::Float64   # attractor reached through the right half of the hole
    function EscapeMap(s::Int, N::Int; xa::Float64 = 3.0, xb::Float64 = -2.0)
        (s >= 2 && 1 <= N < s) || throw(ArgumentError("need s >= 2 and 1 <= N < s"))
        iseven(s - N) || throw(ArgumentError("s - N must be even: the midpoint of the hole then lies on a box edge and the aligned-box formulas are exact"))
        new(s, N, xa, xb)
    end
end

function exact_values(m::EscapeMap)
    D0 = log(m.N) / log(m.s)
    (lambda = log(m.s), kappa = log(m.s / m.N), h_top = log(m.N), D0 = D0, alpha = 1 - D0,
     tau = 1 / log(m.s / m.N), entropy_coefficient = log(2.0))
end

# first and one past the last index of the hole
hole_range(m::EscapeMap) = (div(m.N, 2), div(m.N, 2) + (m.s - m.N))

"""
    step_map(m, x)

One iteration. Returns the new state and a code: 0 inside [0, 1) after a retained branch, 1 if the point
is now in the basin region of xa, 2 if it is in the basin region of xb.
"""
function step_map(m::EscapeMap, x::Float64)
    if x >= 1.0
        return m.xa + 0.5 * (x - m.xa), 1
    elseif x < 0.0
        return m.xb + 0.5 * (x - m.xb), 2
    end
    k = floor(Int, m.s * x)
    a, b = hole_range(m)
    if k >= a && k < b
        mid = a + (b - a) / 2
        return (m.s * x < mid) ? (1.5, 1) : (-0.5, 2)
    end
    return m.s * x - k, 0
end

"""
    label(m, x; nmax = 30)

Final state of the initial condition x: 1 or 2, or 0 if the point stays inside [0, 1) for nmax iterations
(undecided).
"""
function label(m::EscapeMap, x::Float64; nmax::Int = 30)
    for _ in 1:nmax
        x, code = step_map(m, x)
        code != 0 && return code
    end
    return 0
end

"""
    uncertain_fraction(m, eps, npairs; rng)

Share of pairs (x, x + eps), x uniform in [0, 1 - eps], that end in different attractors. Undecided pairs
are dropped; their number is returned as well.
"""
function uncertain_fraction(m::EscapeMap, eps::Float64, npairs::Int; rng = Random.default_rng(), nmax::Int = 30)
    different = 0; used = 0
    for _ in 1:npairs
        x = rand(rng) * (1 - eps)
        l1 = label(m, x; nmax = nmax); l2 = label(m, x + eps; nmax = nmax)
        (l1 == 0 || l2 == 0) && continue
        used += 1
        different += (l1 != l2)
    end
    return (fraction = used > 0 ? different / used : NaN, used = used, dropped = npairs - used)
end

"""
    bootstrap_interval(values; nboot, level, rng, stat)

Percentile bootstrap interval (default 90 percent) of a statistic of a vector of values.
"""
function bootstrap_interval(values::AbstractVector; nboot::Int = 2000, level::Float64 = 0.9,
                            rng = Random.default_rng(), stat = mean)
    n = length(values)
    boots = [stat(values[rand(rng, 1:n, n)]) for _ in 1:nboot]
    q = (1 - level) / 2
    return (lo = quantile(boots, q), hi = quantile(boots, 1 - q), point = stat(values))
end

# slope of y against x by least squares
function slope(x::AbstractVector, y::AbstractVector)
    xm = mean(x); ym = mean(y)
    return sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2)
end

"""
    fit_alpha(m, epsilons, npairs; nboot, rng)

Uncertainty exponent from the slope of log f(eps) against log eps, with a bootstrap interval over the
pairs (pairs are resampled within each eps).
"""
function fit_alpha(m::EscapeMap, epsilons::AbstractVector{<:Real}, npairs::Int; nboot::Int = 500,
                   level::Float64 = 0.9, rng = Random.default_rng(), nmax::Int = 30)
    # keep the raw indicator of every pair so that the bootstrap can resample them
    ind = Vector{Vector{Bool}}()
    for eps in epsilons
        v = Bool[]
        for _ in 1:npairs
            x = rand(rng) * (1 - eps)
            l1 = label(m, x; nmax = nmax); l2 = label(m, x + eps; nmax = nmax)
            (l1 == 0 || l2 == 0) && continue
            push!(v, l1 != l2)
        end
        push!(ind, v)
    end
    lx = log.(Float64.(epsilons))
    fhat(idx) = [max(mean(idx[i]), 1 / (10 * length(idx[i]))) for i in eachindex(idx)]
    point = slope(lx, log.(fhat(ind)))
    boots = Float64[]
    for _ in 1:nboot
        idx = [v[rand(rng, 1:length(v), length(v))] for v in ind]
        push!(boots, slope(lx, log.(fhat(idx))))
    end
    q = (1 - level) / 2
    return (alpha = point, lo = quantile(boots, q), hi = quantile(boots, 1 - q))
end

"""
    survival_curve(m, nstart, tmax; rng)

Fraction of nstart uniform initial conditions in [0, 1) that are still inside [0, 1) after t = 0, 1, ..., tmax
iterations (the points that have not left through the hole). The decay is exponential with rate kappa.
"""
function survival_curve(m::EscapeMap, nstart::Int, tmax::Int; rng = Random.default_rng())
    alive = zeros(Int, tmax + 1)
    for _ in 1:nstart
        x = rand(rng); t = 0
        alive[1] += 1
        while t < tmax
            x, code = step_map(m, x)
            code != 0 && break
            t += 1
            alive[t + 1] += 1
        end
    end
    return alive ./ nstart
end

"""
    fit_kappa(curve; lo = 0.03, hi = 0.7)

Escape rate from a linear fit of log N(t)/N0 against t over the range lo <= N/N0 <= hi, the recipe of the
foundation paper.
"""
function fit_kappa(curve::AbstractVector; lo::Float64 = 0.03, hi::Float64 = 0.7, dt::Float64 = 1.0)
    idx = [i for i in eachindex(curve) if lo <= curve[i] <= hi]
    length(idx) >= 3 || return NaN
    t = (idx .- 1) .* dt
    return -slope(t, log.(curve[idx]))
end

"""
    box_counts(m, n; per_box, rng)

For the aligned grid of boxes of size s^(-n): the number of boxes that contain points of both basins
(boundary boxes), found from per_box random points in every box. Uses nmax large enough for depth n.
"""
function box_counts(m::EscapeMap, n::Int; per_box::Int = 40, rng = Random.default_rng())
    nb = m.s^n
    nmax = max(30, n + 20)
    boundary = 0
    for j in 0:(nb - 1)
        seen1 = false; seen2 = false
        for _ in 1:per_box
            x = (j + rand(rng)) / nb
            l = label(m, x; nmax = nmax)
            seen1 |= (l == 1); seen2 |= (l == 2)
        end
        boundary += (seen1 && seen2)
    end
    return (boxes = nb, boundary = boundary)
end

"""
    basin_entropy_aligned(m, n; per_box, rng)

Basin entropy S_b and boundary-box entropy S_bb for the aligned grid of boxes of size s^(-n), from per_box
random points in every box (Daza et al. 2016: S_j = -sum_i p_ij log p_ij over the attractors i, S_b the mean
over all boxes, S_bb the mean over boundary boxes). Returns also the share of boundary boxes.
"""
function basin_entropy_aligned(m::EscapeMap, n::Int; per_box::Int = 200, rng = Random.default_rng())
    nb = m.s^n
    nmax = max(30, n + 20)
    total = 0.0; boundary = 0; sum_boundary = 0.0
    for j in 0:(nb - 1)
        c1 = 0; c2 = 0
        for _ in 1:per_box
            l = label(m, (j + rand(rng)) / nb; nmax = nmax)
            c1 += (l == 1); c2 += (l == 2)
        end
        c = c1 + c2
        c == 0 && continue
        p1 = c1 / c; p2 = c2 / c
        S = -(p1 > 0 ? p1 * log(p1) : 0.0) - (p2 > 0 ? p2 * log(p2) : 0.0)
        total += S
        if p1 > 0 && p2 > 0
            boundary += 1; sum_boundary += S
        end
    end
    return (Sb = total / nb, Sbb = boundary > 0 ? sum_boundary / boundary : 0.0, share = boundary / nb)
end


# ---------------------------------------------------------------------------------------------
# Exact sampling in base-s digits.
#
# A point x of [0, 1) with the base-s digits d_1 d_2 ... leaves through the first digit that lies in the
# hole block, and the half of the block (left or right) decides the final state. A double precision orbit
# loses one digit per iteration, so labels from the iterated map are noise after about 53/log2(s) steps.
# The digit form has no depth limit: for a pair (x, x + eps) only the first P digits of x (P = number of
# digits of eps) differ from those of x + eps; the tail is shared. If neither head contains a hole digit,
# both points get the same final state; if exactly one does, the other point takes the state of the
# shared tail, which is either state with probability 1/2.
# ---------------------------------------------------------------------------------------------

"First P base-s digits of the rational number num/den in (0, 1), exactly."
function digits_of(num::Integer, den::Integer, s::Int, P::Int)
    d = Vector{Int}(undef, P); r = BigInt(num); dn = BigInt(den)
    for i in 1:P
        r *= s
        d[i] = Int(div(r, dn)); r = rem(r, dn)
    end
    return d
end

hole_type(m::EscapeMap, d::Int) = begin
    a, b = hole_range(m)
    (d < a || d >= b) ? 0 : ((d < a + div(b - a, 2)) ? 1 : 2)
end

function first_hole(m::EscapeMap, digits::Vector{Int})
    for d in digits
        t = hole_type(m, d)
        t != 0 && return t
    end
    return 0
end

"""
    uncertain_indicators_digits(m, edigits, npairs; rng)

Indicators (true if the final states differ) of npairs random pairs (x, x + eps), where eps has the base-s
digits edigits; x is uniform. Pairs whose sum would leave [0, 1) are skipped.
"""
function uncertain_indicators_digits(m::EscapeMap, edigits::Vector{Int}, npairs::Int; rng = Random.default_rng())
    P = length(edigits); s = m.s
    x = Vector{Int}(undef, P); y = similar(x)
    out = Bool[]
    sizehint!(out, npairs)
    for _ in 1:npairs
        for i in 1:P; x[i] = rand(rng, 0:s - 1); end
        carry = 0
        for i in P:-1:1
            v = x[i] + edigits[i] + carry
            if v >= s; y[i] = v - s; carry = 1 else y[i] = v; carry = 0 end
        end
        carry == 1 && continue
        t1 = first_hole(m, x); t2 = first_hole(m, y)
        if t1 == 0 && t2 == 0
            push!(out, false)
        elseif t1 == 0 || t2 == 0
            push!(out, rand(rng, Bool))
        else
            push!(out, t1 != t2)
        end
    end
    return out
end

"""
    fit_alpha_digits(m, epsilons, npairs; nboot, level, rng, P)

Uncertainty exponent from the slope of log f(eps) against log eps, as in fit_alpha, with exact digit sampling.
epsilons is a vector of rational numbers (for example 1 // 2^j); P digits are used for each eps.
"""
function fit_alpha_digits(m::EscapeMap, epsilons::AbstractVector{<:Rational}, npairs::Int; nboot::Int = 400,
                          level::Float64 = 0.9, rng = Random.default_rng(), P::Int = 0)
    P = P == 0 ? ceil(Int, maximum(log(1 / Float64(e)) for e in epsilons) / log(m.s)) + 8 : P
    ind = [uncertain_indicators_digits(m, digits_of(numerator(e), denominator(e), m.s, P), npairs; rng = rng) for e in epsilons]
    lx = log.(Float64.(epsilons))
    fhat(idx) = [max(mean(idx[i]), 1 / (10 * length(idx[i]))) for i in eachindex(idx)]
    point = slope(lx, log.(fhat(ind)))
    boots = Float64[]
    for _ in 1:nboot
        idx = [v[rand(rng, 1:length(v), length(v))] for v in ind]
        push!(boots, slope(lx, log.(fhat(idx))))
    end
    q = (1 - level) / 2
    return (alpha = point, lo = quantile(boots, q), hi = quantile(boots, 1 - q))
end

"Share of boundary boxes (N/s)^n of the aligned grid with boxes of size s^-n (exact for an even hole width)."
exact_share_aligned(m::EscapeMap, n::Int) = (m.N / m.s)^n


# ---------------------------------------------------------------------------------------------
# Generic perturbation sizes.
#
# The pair sampler above treats eps as an exactly terminating base-s number, so that the pair shares its
# whole tail. A physical perturbation has no such structure: the digits of x + e differ from those of x
# all the way down, and the tails of the two points are independent. Here e is drawn from a band
# [eps, jitter*eps) with 256 random bits for every band member, and if neither point leaves within the
# first P digits the two final states are independent (equal with probability 1/2).
# ---------------------------------------------------------------------------------------------

"""
    uncertain_indicators_generic(m, eps, npairs; jitter = 2, nbands = 200, rng)

Indicators for pairs (x, x + e) with e drawn at random from [eps, jitter*eps) (nbands different values of e,
npairs / nbands pairs each). eps is a Rational. bits sets the depth of the exact digit expansion (P = bits*log 2/log s
digits); a point without a hole digit in the first P digits gets a random final state, which matters when (N/s)^P is not
small (large s). With bands = true the function also returns the index of the first pair of every band.
"""
function uncertain_indicators_generic(m::EscapeMap, eps::Rational, npairs::Int; jitter::Int = 2, nbands::Int = 200,
                                      rng = Random.default_rng(), bits::Int = 250, bands::Bool = false)
    s = m.s
    P = max(8, floor(Int, bits * log(2) / log(s)))
    per = max(1, div(npairs, nbands))
    out = Bool[]; sizehint!(out, per * nbands); bandstart = Int[]
    x = Vector{Int}(undef, P); y = similar(x)
    two256 = big(2)^256
    for _ in 1:nbands
        v = (big(rand(rng, UInt128)) << 128) + big(rand(rng, UInt128))
        e = eps * (1 + (jitter - 1) * (v // two256))
        bands && push!(bandstart, length(out) + 1)
        ed = digits_of(numerator(e), denominator(e), s, P)
        for _ in 1:per
            for i in 1:P; x[i] = rand(rng, 0:s - 1); end
            carry = 0
            for i in P:-1:1
                w = x[i] + ed[i] + carry
                if w >= s; y[i] = w - s; carry = 1 else y[i] = w; carry = 0 end
            end
            carry == 1 && continue
            t1 = first_hole(m, x); t2 = first_hole(m, y)
            if t1 == 0 || t2 == 0
                push!(out, (t1 == 0 && t2 == 0) ? rand(rng, Bool) : rand(rng, Bool))
            else
                push!(out, t1 != t2)
            end
        end
    end
    return bands ? (out, bandstart) : out
end

"""
    fit_alpha_generic(m, epsilons, npairs; nboot, level, rng)

Uncertainty exponent as in fit_alpha, with generic perturbation sizes (see uncertain_indicators_generic).
"""
function fit_alpha_generic(m::EscapeMap, epsilons::AbstractVector{<:Rational}, npairs::Int; nboot::Int = 100,
                           level::Float64 = 0.9, rng = Random.default_rng())
    ind = [uncertain_indicators_generic(m, e, npairs; rng = rng) for e in epsilons]
    lx = log.(Float64.(epsilons))
    fhat(idx) = [max(mean(idx[i]), 1 / (10 * length(idx[i]))) for i in eachindex(idx)]
    point = slope(lx, log.(fhat(ind)))
    boots = Float64[]
    for _ in 1:nboot
        idx = [v[rand(rng, 1:length(v), length(v))] for v in ind]
        push!(boots, slope(lx, log.(fhat(idx))))
    end
    q = (1 - level) / 2
    return (alpha = point, lo = quantile(boots, q), hi = quantile(boots, 1 - q), f = fhat(ind))
end

end # module
