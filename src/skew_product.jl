# Slow-fast skew product with an explicit fractal basin boundary (benchmark B2).
#
#   x' = a*x + c*psi(d_1(y)),   y' = s*y mod 1,   psi(d) = d - (s - 1)/2,   d_1(y) = first base-s digit of y.
#
# The fast variable y is chaotic (expansion s, exponent lambda_y = log s); the slow variable x is unstable with
# expansion a, 1 < a < s (exponent lambda_x = log a). Points above the graph x = h(y) escape to +inf, points below
# to -inf, with
#
#   h(y) = -c * sum_{n >= 1} a^(-n) * psi(d_n(y)).
#
# h is a self-affine function with Holder exponent log(a)/log(s), so the basin boundary (its graph) has box dimension
# D_b = 2 - log(a)/log(s) and the uncertainty exponent is alpha = 2 - D_b = log(a)/log(s). The escape rate of a strip
# around the graph is kappa = log(a). Hence
#
#   alpha = kappa / lambda_max   with lambda_max = log(s) the LARGEST exponent (the fast one),
#
# the relation used with lambda_1 in Mehling et al. (2024, Eq. 6), and not kappa / lambda_x (which equals 1).
module SkewProducts

using Random, Statistics

export SkewProduct, exact_values, graph_differences, fit_alpha_skew, box_halfwidth, depth_digits, pair_probabilities,
       graph_value, final_state_by_iteration

struct SkewProduct
    s::Int       # expansion of the fast map (number of digits)
    a::Float64   # expansion of the slow variable, 1 < a < s
    c::Float64   # strength of the forcing of the slow variable
    function SkewProduct(s::Int, a::Float64; c::Float64 = 1.0)
        (s >= 2 && 1 < a < s) || throw(ArgumentError("need s >= 2 and 1 < a < s"))
        new(s, a, c)
    end
end

function exact_values(m::SkewProduct)
    (lambda_fast = log(m.s), lambda_slow = log(m.a), kappa = log(m.a), alpha = log(m.a) / log(m.s),
     D_b = 2 - log(m.a) / log(m.s), alpha_if_slow_exponent = 1.0)
end

"""
    graph_differences(m, eps, npairs; jitter = 2, nbands = 100, rng)

Mean of |h(y + delta) - h(y)| over y uniform and delta drawn at random from [eps, 2 eps) (nbands values, exact base-s
digits from 240 random bits). The share of pairs whose final states differ is proportional to this mean, so it scales
as eps^alpha. eps is a Rational.
"""
function graph_differences(m::SkewProduct, eps::Rational, npairs::Int; nbands::Int = 100, rng = Random.default_rng())
    s = m.s; P = floor(Int, 240 * log(2) / log(s))
    wts = [m.a^(-n) for n in 1:P]
    per = max(1, div(npairs, nbands))
    x = Vector{Int}(undef, P); y = similar(x); ed = Vector{Int}(undef, P)
    two = big(2)^240; acc = 0.0; n = 0
    for _ in 1:nbands
        v = (big(rand(rng, UInt128)) << 112) + big(rand(rng, UInt128) >> 16)
        e = eps * (1 + v // two); r = numerator(e); dn = denominator(e)
        for i in 1:P; r *= s; ed[i] = Int(div(r, dn)); r = rem(r, dn); end
        for _ in 1:per
            for i in 1:P; x[i] = rand(rng, 0:s - 1); end
            carry = 0
            for i in P:-1:1
                w = x[i] + ed[i] + carry
                if w >= s; y[i] = w - s; carry = 1 else y[i] = w; carry = 0 end
            end
            carry == 1 && continue
            d = 0.0
            for i in 1:P; d += wts[i] * (y[i] - x[i]); end
            acc += abs(m.c * d); n += 1
        end
    end
    return acc / n
end

function fit_alpha_skew(m::SkewProduct, epsilons::AbstractVector{<:Rational}, npairs::Int; rng = Random.default_rng())
    f = [graph_differences(m, e, npairs; rng = rng) for e in epsilons]
    lx = log.(Float64.(epsilons)); ly = log.(f)
    xm = mean(lx); ym = mean(ly)
    return (alpha = sum((lx .- xm) .* (ly .- ym)) / sum((lx .- xm) .^ 2), f = f)
end


# ---------------------------------------------------------------------------------------------
# Sampled final states of pairs (gate G2-B).
#
# Shock space: the box [-L, L] x [0, 1) with L = 1.2 * max|h| = 1.2 c (s - 1) / (2 (a - 1)) (the range of the graph enlarged by
# 20 percent), in box-normalised coordinates u = (x + L) / (2L), v = y. With this rule the strength c drops out of every
# share of pairs. A pair is (x, y) and (x, y) + delta with delta = (2L du, dv):
#   g = 0   fast variable only: dv = r, du = 0;
#   g > 0   direction theta uniform in [0, pi): dv = r sin(theta), du = g r cos(theta)  (dv >= 0 by the symmetry of the pair).
# r and theta are drawn once per band (r from [eps, 2 eps) with 256 random bits); the pairs of a band differ in (x, y). The final state is the sign of x - h(y) (above the graph:
# escape to +inf), since x' - h(y') = a (x - h(y)) along an orbit. For x uniform in [-L, L] the probability that the two states
# differ, given y and delta, is the length of the part of [-L, L] between h(y) and h(y + dv) - dx, divided by 2L; it is returned
# with a Bernoulli sample of it (the outcome of one uniform x). The digit depth P keeps the truncated tail of h below e^-8 of the
# difference at the scale of the perturbation (depth_digits).
# ---------------------------------------------------------------------------------------------

box_halfwidth(m::SkewProduct; enlarge::Float64 = 0.2) = (1 + enlarge) * m.c * (m.s - 1) / (2 * (m.a - 1))

"Digits of y used for perturbation size eps: the digits of eps plus ceil(factor / ln a) (default factor 8)."
depth_digits(m::SkewProduct, eps::Real; factor::Real = 8) = ceil(Int, log(1 / eps) / log(m.s)) + 2 + ceil(Int, factor / log(m.a))

"h(y) from the first length(d) base-s digits d of y."
function graph_value(m::SkewProduct, d::AbstractVector{<:Integer})
    acc = 0.0; w = 1.0; mid = (m.s - 1) / 2
    for n in eachindex(d)
        w /= m.a; acc += w * (d[n] - mid)
    end
    return -m.c * acc
end

"""
    final_state_by_iteration(m, x0, d; L_escape, prec)

Iterates x' = a x + c psi(d_n), y' = s y mod 1 in BigFloat arithmetic from x0 with the digits d of y0, until |x| > L_escape.
Returns +1 or -1 (sign at escape) and the number of iterations, or (0, n) if the digits run out first. Independent check of
the sign rule used by pair_probabilities.
"""
function final_state_by_iteration(m::SkewProduct, x0::Real, d::AbstractVector{<:Integer}; L_escape::Real = 10 * box_halfwidth(m),
                                  prec::Int = 512)
    setprecision(BigFloat, prec) do
        x = BigFloat(x0); a = BigFloat(m.a); c = BigFloat(m.c); mid = BigFloat(m.s - 1) / 2
        for n in eachindex(d)
            x = a * x + c * (d[n] - mid)
            abs(x) > L_escape && return (Int(sign(x)), n)
        end
        return (0, length(d))
    end
end

"""
    pair_probabilities(m, eps, npairs; g = 1.0, nbands = 200, rng)

See the block comment above. Returns (p, ind, bandstart).
"""
function pair_probabilities(m::SkewProduct, eps::Rational, npairs::Int; g::Float64 = 1.0, nbands::Int = 200,
                            depthfactor::Real = 8, rng = Random.default_rng())
    s = m.s; L = box_halfwidth(m); P = depth_digits(m, Float64(eps); factor = depthfactor); mid = (s - 1) / 2
    wts = [m.a^(-n) for n in 1:P]
    per = max(1, div(npairs, nbands))
    p = Float64[]; ind = Bool[]; bst = Int[]; sizehint!(p, per * nbands); sizehint!(ind, per * nbands)
    y = Vector{Int}(undef, P); y2 = similar(y); dd = Vector{Int}(undef, P)
    two256 = big(2)^256
    for _ in 1:nbands
        push!(bst, length(p) + 1)
        v = (big(rand(rng, UInt128)) << 128) + big(rand(rng, UInt128))
        r = eps * (1 + v // two256)
        if g == 0
            dv = r; du = 0.0
        else
            th = pi * rand(rng)
            dv = r * Rational{BigInt}(sin(th)); du = g * Float64(r) * cos(th)
        end
        num = numerator(dv); den = denominator(dv); rr = num          # exact digits of dv, once per band
        for i in 1:P
            rr *= s; dd[i] = Int(div(rr, den)); rr = rem(rr, den)
        end
        for _ in 1:per
            for i in 1:P; y[i] = rand(rng, 0:s - 1); end
            carry = 0
            for i in P:-1:1
                w = y[i] + dd[i] + carry
                if w >= s; y2[i] = w - s; carry = 1 else y2[i] = w; carry = 0 end
            end
            carry == 1 && continue
            h1 = 0.0; dh = 0.0
            for i in 1:P
                h1 += wts[i] * (y[i] - mid); dh += wts[i] * (y2[i] - y[i])
            end
            h1 = -m.c * h1; h2 = h1 - m.c * dh
            t1 = h1; t2 = h2 - 2L * du
            lo = max(min(t1, t2), -L); hi = min(max(t1, t2), L)
            q = hi > lo ? (hi - lo) / (2L) : 0.0
            push!(p, q); push!(ind, rand(rng) < q)
        end
    end
    return p, ind, bst
end

end # module
