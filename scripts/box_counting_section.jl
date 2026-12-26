# Box counting of the basin boundary on random one-dimensional sections of the Stommel-Lorenz-84 model (labels only).
# Protocol of basin_boundary_section.jl of amoc-edgetrack (MIT licence, see LICENSE-THIRD-PARTY-amoc-edgetrack.txt): two random states with different final
# states are bisected to a pair 1e-3 apart that straddles the boundary, the straight line between the two end points carries N equally spaced states, and each
# state is labelled by the attractor whose mean (T, S) is nearest to its (T, S) after 15 time units. The original stores every trajectory (about 2.5 GB per
# section); here only the labels are kept, and a state is labelled as soon as its (T, S) lies within <radius> of an attractor mean (the two means are about
# 0.37 apart and the boundary 0.15 or more from each of them); mode "full" integrates every state to 15 time units for a check.
#
# usage: julia --project=. scripts/box_counting_section.jl <sigma0> <points N, a power of 2> <sections> <seed> <output prefix> [<mode: early | full>]
include(joinpath(@__DIR__, "..", "src", "stommel_l84.jl"))
using .StommelL84, DynamicalSystems, OrdinaryDiffEqLowOrderRK, Statistics, Random, Printf, Dates, LinearAlgebra

sigma0 = parse(Float64, ARGS[1]); N = parse(Int, ARGS[2]); nsect = parse(Int, ARGS[3]); seed = parse(Int, ARGS[4]); prefix = ARGS[5]
mode = length(ARGS) >= 6 ? ARGS[6] : "early"
Random.seed!(seed)
scale = 5000.0; Tmax = 15.0; chunk = 0.25; radius = 0.05; tol_section = 1e-3
p = parameters_scaled(sigma0)
diffeq = (alg = DP5(), adaptive = false, dt = 7.5e-6)
u1 = [2.0, 1.0, 0.0, 1.5, 0.5] ./ [scale, scale, scale, 1.0, 1.0]
u2 = [1.0, 0.0, 2.0, 1.5, 1.125] ./ [scale, scale, scale, 1.0, 1.0]
ds = CoupledODEs(rhs_scaled!, collect(u1), p; diffeq = diffeq)

# attractor means (T, S): a trajectory of 100 time units after 150 of spin-up, as in the edge tracking script
function attractor_mean(u0)
    X, _ = trajectory(ds, 100.0, u0; Ttr = 150.0, Δt = 7.5e-5)
    return vec(mean(Matrix(X); dims = 1))[4:5]
end
means = [attractor_mean(u1), attractor_mean(u2)]
@printf("sigma0 = %.3f, attractor means (T, S): %s and %s, N = %d, sections %d, mode %s\n", sigma0, string(round.(means[1]; digits = 4)), string(round.(means[2]; digits = 4)), N, nsect, mode)

# labels of many states; states drop out of the stacked system once they are within <radius> of a mean (mode early)
function label_states(states)
    n = length(states); labels = zeros(Int8, n); cur = [copy(s) for s in states]; alive = collect(1:n); t = 0.0
    while t < Tmax && !isempty(alive)
        pds = ParallelDynamicalSystem(ds, [cur[i] for i in alive])
        step!(pds, chunk, true); t += chunk
        keep = Int[]
        for (a, i) in enumerate(alive)
            cur[i] = copy(current_state(pds, a)); hit = 0
            if mode == "early"
                for j in 1:2; norm(cur[i][4:5] .- means[j]) < radius && (hit = j; break); end
            end
            hit == 0 ? push!(keep, i) : (labels[i] = hit)
        end
        alive = keep
    end
    for i in alive; labels[i] = argmin([norm(cur[i][4:5] .- means[j]) for j in 1:2]); end
    return labels
end
label_one(u) = label_states([collect(u)])[1]
random_state() = [rand() * 2 / scale, rand() * 2 / scale, rand() * 2 / scale, 0.5 + 0.4 * rand(), 0.35 + 0.45 * rand()]

function boundary_pair()
    a = random_state(); la = label_one(a); b = random_state(); lb = label_one(b)
    while la == lb; b = random_state(); lb = label_one(b); end
    while norm(a - b) > tol_section
        m = (a + b) / 2; lm = label_one(m)
        lm == la ? (a = m) : (b = m)
    end
    return a, b
end

# box counting: boxes of 2^k consecutive states; a box is a boundary box when it holds both labels
function box_counts(labels)
    out = Tuple{Int, Int, Int}[]
    k = 0
    while 2^k <= length(labels)
        s = 2^k; nb = length(labels) ÷ s
        cnt = count(b -> length(unique(labels[((b - 1) * s + 1):(b * s)])) > 1, 1:nb)
        push!(out, (s, nb, cnt)); k += 1
    end
    return out
end
slope(x, y) = (xm = mean(x); ym = mean(y); sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2))
for n in 1:nsect
    t0 = now(); a, b = boundary_pair(); tb = now()
    pts = [a + (b - a) * e for e in range(0, 1; length = N)]
    labels = label_states(pts)
    @printf("section %d: bisection %s, labelling of %d states %s; label 1 share %.4f, label changes along the line %d\n", n,
            string(canonicalize(tb - t0)), N, string(canonicalize(now() - tb)), mean(labels .== 1), count(i -> labels[i] != labels[i + 1], 1:N-1))
    open("$(prefix)_n$(lpad(n, 2, '0')).csv", "w") do io
        println(io, "# sigma0 $sigma0 N $N mode $mode end points follow, then one label per line")
        println(io, join(a, ",")); println(io, join(b, ","))
        for l in labels; println(io, l); end
    end
    bc = box_counts(labels)
    for (s, nb, cnt) in bc; @printf("   box of %5d states: %5d boxes, %5d boundary boxes, share %.4f\n", s, nb, cnt, cnt / nb); end
    for (lo, hi) in ((1, 10), (2, 11), (3, 13))      # exponents k of the box sizes used in the fit
        ks = [k for k in lo:hi if k + 1 <= length(bc) && bc[k + 1][3] > 0]
        length(ks) >= 3 || continue
        x = [log(bc[k + 1][1]) for k in ks]; y = [log(bc[k + 1][3] / bc[k + 1][2]) for k in ks]
        @printf("   fit over box sizes 2^%d to 2^%d: uncertainty exponent alpha = %.4f, box-counting dimension of the section D_box = 1 - alpha = %.4f\n", lo, hi, slope(x, y), 1 - slope(x, y))
    end
end
