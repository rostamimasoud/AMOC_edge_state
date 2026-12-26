# Estimators of the uncertainty exponent alpha from the share f(eps) of uncertain pairs.
#
# Input: a geometric grid of perturbation sizes eps_1 > eps_2 > ... (ratio 2) and, for every eps, the indicators of the
# pairs (true if the two final states differ) grouped in bands (pairs of one band share one perturbation size).
#
# Steps (all fixed in code/results/decision_rule_g2_benchmarks_2026-11-25.txt before the coverage runs):
#  1. Plateau cut. For large eps the two members of a pair are nearly independent and f stays near its maximum. The fit
#     window starts at the first grid point after the maximum of f-hat from which on every f-hat lies more than three
#     standard errors below the maximum.
#  2. Fit on W consecutive grid points from there:
#       plain   slope of ln f-hat against ln eps;
#       lin     ln f-hat against ln(A eps^alpha + B eps), the leading correction of a boundary that also has smooth
#               (or isolated) parts, with alpha by a grid search and A, B by weighted linear least squares.
#  3. Statistical interval: percentile bootstrap over bands within every eps (the plateau cut is kept fixed).
#  4. Window interval: the union of the statistical intervals of the windows shifted by 0, 1, ..., S grid points toward
#     smaller eps. It contains the systematic change of the estimate with the placement of the window (log-periodic
#     modulation and pre-asymptotic curvature of f), which a bootstrap over pairs cannot see.
#  5. Shift mean: the mean of the estimates of the windows shifted by 0..S (it averages the log-periodic modulation over
#     S octaves), with the percentile bootstrap of the same mean (mlo, mhi).
module AlphaEstimators

using Random, Statistics

export plateau_start, fit_plain, fit_lin, alpha_estimate

"Index of the first grid point of the fit window (see step 1); nothing if the grid never leaves the plateau."
function plateau_start(f::AbstractVector, n::AbstractVector)
    imax = argmax(f); fm = f[imax]
    se = sqrt(max(fm * (1 - fm), 1e-12) / n[imax])
    for i in (imax + 1):length(f)
        all(f[j] < fm - 3se for j in i:length(f)) && return i
    end
    return nothing
end

function fit_plain(le::AbstractVector, lf::AbstractVector)
    xm = mean(le); ym = mean(lf)
    return sum((le .- xm) .* (lf .- ym)) / sum((le .- xm) .^ 2)
end

# A and B for fixed alpha by least squares of the relative residual (A e^a + B e - f)/f; returns the residual sum
function _linres(e, f, a)
    s11 = 0.0; s12 = 0.0; s22 = 0.0; t1 = 0.0; t2 = 0.0
    @inbounds for i in eachindex(e)
        u = e[i]^a / f[i]; v = e[i] / f[i]
        s11 += u * u; s12 += u * v; s22 += v * v; t1 += u; t2 += v
    end
    det = s11 * s22 - s12^2
    abs(det) < 1e-300 && return Inf
    A = (s22 * t1 - s12 * t2) / det; B = (s11 * t2 - s12 * t1) / det
    A <= 0 && return Inf
    r = 0.0
    @inbounds for i in eachindex(e)
        g = A * e[i]^a + B * e[i]
        g <= 0 && return Inf
        r += (log(g) - log(f[i]))^2
    end
    return r
end

"alpha of the model f = A eps^alpha + B eps (grid search on [amin, amax], then golden-section refinement)."
function fit_lin(e::AbstractVector, f::AbstractVector; amin = 1e-4, amax = 1.2, ngrid = 300)
    grid = exp.(range(log(amin), log(amax), length = ngrid))
    rs = [_linres(e, f, a) for a in grid]
    i = argmin(rs); isfinite(rs[i]) || return NaN
    lo = grid[max(i - 1, 1)]; hi = grid[min(i + 1, ngrid)]
    g = (sqrt(5) - 1) / 2
    for _ in 1:40
        a1 = hi - g * (hi - lo); a2 = lo + g * (hi - lo)
        _linres(e, f, a1) < _linres(e, f, a2) ? (hi = a2) : (lo = a1)
    end
    return (lo + hi) / 2
end

_fit(kind, e, f) = kind === :plain ? fit_plain(log.(e), log.(f)) : fit_lin(e, f)

"""
    alpha_estimate(eps, inds, bstarts; W = 9, S = 3, nboot = 200, level = 0.9, kinds = (:plain, :lin), rng)

eps: grid (decreasing); inds[k]: indicators at eps[k]; bstarts[k]: index of the first pair of every band.
Returns a named tuple per kind with the point estimate of the window at shift 0, its bootstrap interval (lo, hi) and the
window interval (ulo, uhi), plus the window start i0.
"""
function alpha_estimate(eps::AbstractVector, inds::AbstractVector, bstarts::AbstractVector; W::Int = 9, S::Int = 3,
                        nboot::Int = 200, level::Float64 = 0.9, kinds = (:plain, :lin), rng = Random.default_rng())
    K = length(eps)
    cnt = [[count(@view inds[k][b:(j < length(bstarts[k]) ? bstarts[k][j + 1] - 1 : length(inds[k]))])
            for (j, b) in enumerate(bstarts[k])] for k in 1:K]
    num = [[(j < length(bstarts[k]) ? bstarts[k][j + 1] : length(inds[k]) + 1) - b for (j, b) in enumerate(bstarts[k])] for k in 1:K]
    f = [sum(cnt[k]) / sum(num[k]) for k in 1:K]; n = [sum(num[k]) for k in 1:K]
    i0 = plateau_start(f, n)
    (i0 === nothing || i0 + W - 1 + S > K || any(f[i0:(i0 + W - 1 + S)] .<= 0)) && return (i0 = i0, ok = false)
    boots = [Vector{Float64}(undef, K) for _ in 1:nboot]
    for b in 1:nboot, k in i0:(i0 + W - 1 + S)
        nb = length(cnt[k]); c = 0; m = 0
        for _ in 1:nb
            j = rand(rng, 1:nb); c += cnt[k][j]; m += num[k][j]
        end
        boots[b][k] = max(c, 0.1) / m
    end
    q = (1 - level) / 2
    res = Dict{Symbol, Any}()
    for kind in kinds
        pts = Float64[]; los = Float64[]; his = Float64[]
        Bm = Matrix{Float64}(undef, nboot, S + 1)
        for sh in 0:S
            idx = (i0 + sh):(i0 + sh + W - 1)
            push!(pts, _fit(kind, eps[idx], f[idx]))
            bs = [_fit(kind, eps[idx], boots[b][idx]) for b in 1:nboot]
            Bm[:, sh + 1] = bs
            bs = filter(isfinite, bs)
            if length(bs) < nboot ÷ 2
                push!(los, NaN); push!(his, NaN)       # too few finite fits: interval undefined, counts as not covered
            else
                push!(los, quantile(bs, q)); push!(his, quantile(bs, 1 - q))
            end
        end
        # mean over the shifts 0..S: point estimate and percentile bootstrap of the same statistic
        bm = filter(isfinite, vec(sum(Bm, dims = 2)) ./ (S + 1))
        mlo, mhi = length(bm) < nboot ÷ 2 ? (NaN, NaN) : (quantile(bm, q), quantile(bm, 1 - q))
        res[kind] = (point = pts[1], lo = los[1], hi = his[1], ulo = minimum(los), uhi = maximum(his), shifts = pts,
                     los = los, his = his, mean = sum(pts) / (S + 1), mlo = mlo, mhi = mhi)
    end
    return (i0 = i0, ok = true, f = f, est = res)
end

end # module
