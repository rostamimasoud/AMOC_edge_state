# Estimator check V0 (b), (c) and the attractor statistics for V0 (a), (d); rule results/decision_rule_step2_predictions_2026-11-30.txt,
# sections 1.4, 1.5 and 1.10.
# Attractors: the on (O) and off (C) states of the stored edge file, spin-up 10 time units, then means and standard deviations of T and S
# over 50 time units from the integrator states (every 10th step), as on_run of scripts/review_controls.jl.
# Pulse (rule 1.5 with the parameters of V0 (b)): 200 on-attractor states 0.25 time units apart after the spin-up of 10; each state is run
# twice, once unchanged and once with (T, S) shifted by 0.01 along the unit vector from the on mean toward the saddle of the averaged
# ocean; D(t) = mean over pairs of the difference in Psi = T - S, sampled every 0.01 time units up to 2.5; r = minus the slope of a least
# squares fit of ln|D| against t over [0.25, 2.5], r' over [0.5, 2.5]; 95 percent bootstrap over pairs, 1000 resamples, seed 20261130.
# usage: julia --project=. -t <n> scripts/v0_pulse.jl <output folder> <runs folder> <sigma0:F1:pulse|stats> ...
include(joinpath(@__DIR__, "..", "src", "stommel_l84.jl"))
using .StommelL84, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEq, LinearAlgebra, JLD2, Printf, Random, Statistics, DelimitedFiles

const DT = 7.5e-6
const THETA0, EPS_A, MU = 1.0, 0.34, 7.5
const QUICK = get(ENV, "QUICK", "0") == "1"
const TSPIN, TMEAN, NPAIR, SPACING, TPULSE, DELTA = QUICK ? (0.05, 0.1, 4, 0.02, 0.6, 0.01) : (10.0, 50.0, 200, 0.25, 2.5, 0.01)
const SEED, NBOOT = 20261130, 1000

outdir = ARGS[1]; runsdir = ARGS[2]; cases = ARGS[3:end]
mkpath(outdir)

"Positive roots of the cubic of the averaged ocean as (T, S, Psi), sorted by Psi (saddle first); copy of scripts/review_controls.jl."
function averaged_fixed_points(s0; th = THETA0)
    A(q) = 1 / EPS_A + 1 + MU * q; B(q) = 1 + MU * q
    P(q) = th / EPS_A * B(q) - s0 * A(q) - q * A(q) * B(q)
    grid = range(1e-7, 1.5, length = 150001); out = NTuple{3,Float64}[]
    for i in 1:length(grid)-1
        a, b = grid[i], grid[i+1]
        if sign(P(a)) != sign(P(b))
            for _ in 1:100
                m = (a + b) / 2
                sign(P(a)) == sign(P(m)) ? (a = m) : (b = m)
            end
            r = (a + b) / 2
            push!(out, (th / (EPS_A * A(r)), s0 / B(r), r))
        end
    end
    return out
end

make_integ(u0, p) = init(ODEProblem(rhs_scaled!, collect(u0), (0.0, 1e6), p), DP5(); adaptive = false, dt = DT,
                         save_everystep = false, save_start = false, save_end = false, dense = false, maxiters = typemax(Int))

"Spin-up, then means and standard deviations of T and S over TMEAN; with npick > 0 also the states every SPACING time units."
function attractor_run(a, p; npick = 0)
    integ = make_integ(Vector(a), p)
    for _ in 1:round(Int, TSPIN / DT); step!(integ); end
    nmean = round(Int, TMEAN / DT); every = round(Int, SPACING / DT); nall = max(nmean, npick * every)
    acc = zeros(4); cnt = 0; picks = Vector{Vector{Float64}}()
    for st in 1:nall
        step!(integ); u = integ.u
        if st <= nmean && st % 10 == 0
            acc .+= (u[4], u[5], u[4]^2, u[5]^2); cnt += 1
        end
        st % every == 0 && length(picks) < npick && push!(picks, copy(u))
    end
    m = acc ./ cnt
    return (T = m[1], S = m[2], sdT = sqrt(max(m[3] - m[1]^2, 0)), sdS = sqrt(max(m[4] - m[2]^2, 0))), picks
end

"Per-pair differences in Psi (rows: times 0.01, 0.02, ..., TPULSE; columns: pairs)."
function pulse_pairs(states, e, p)
    every = round(Int, 0.01 / DT); nout = round(Int, TPULSE / 0.01); d = zeros(nout, length(states))
    for (j, u0) in enumerate(states)
        i1 = make_integ(u0, p); uk = copy(u0); uk[4] += DELTA * e[1]; uk[5] += DELTA * e[2]; i2 = make_integ(uk, p)
        for st in 1:nout * every
            step!(i1); step!(i2)
            st % every == 0 && (d[st ÷ every, j] = (i2.u[4] - i2.u[5]) - (i1.u[4] - i1.u[5]))
        end
    end
    return d
end

lsq_slope(x, y) = (xm = mean(x); ym = mean(y); -sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2))
function rate(D, t, w)
    ii = findall(s -> w[1] - 1e-9 <= s <= w[2] + 1e-9, t)
    return lsq_slope(t[ii], log.(abs.(D[ii]))), any(D[ii] .* D[ii[1]] .<= 0)
end

results = Vector{String}(undef, length(cases))
Threads.@threads for c in 1:length(cases)
    s0s, F1s, mode = split(cases[c], ":"); s0 = parse(Float64, s0s); F1 = parse(Float64, F1s)
    tag = @sprintf("s%04d_f%s", round(Int, 1000 * s0), F1 == 0 ? "0" : replace(F1s, "." => ""))
    f = joinpath(runsdir, F1 == 0 ? @sprintf("edge_s%04d_f0_n2600.jld2", round(Int, 1000 * s0)) : @sprintf("edge_s%04d_n2000.jld2", round(Int, 1000 * s0)))
    a1, a2 = load(f, "a1"), load(f, "a2")
    aon, aoff = (a1[4] - a1[5] > 0) ? (a1, a2) : (a2, a1)
    p = parameters_scaled(s0; F1 = F1)
    on, picks = attractor_run(aon, p; npick = mode == "pulse" ? NPAIR : 0)
    off, _ = attractor_run(aoff, p)
    open(joinpath(outdir, "attractors_$(tag).txt"), "w") do io
        @printf(io, "sigma0=%.3f F1=%.3f O_T=%.6f O_S=%.6f O_sdT=%.6f O_sdS=%.6f C_T=%.6f C_S=%.6f C_sdT=%.6f C_sdS=%.6f\n",
                s0, F1, on.T, on.S, on.sdT, on.sdS, off.T, off.S, off.sdT, off.sdS)
    end
    line = @sprintf("CASE %s stats done", tag)
    if mode == "pulse"
        sad = averaged_fixed_points(s0)[1]
        e = [sad[1] - on.T, sad[2] - on.S]; e ./= norm(e)
        d = pulse_pairs(picks, e, p); t = collect(1:size(d, 1)) .* 0.01
        D = vec(mean(d; dims = 2))
        r, cross = rate(D, t, (0.25, TPULSE)); r2, _ = rate(D, t, (0.5, TPULSE))
        rng = MersenneTwister(SEED); rb = Float64[]; rb2 = Float64[]; npr = size(d, 2)
        for _ in 1:NBOOT
            Db = vec(mean(d[:, rand(rng, 1:npr, npr)]; dims = 2))
            push!(rb, rate(Db, t, (0.25, TPULSE))[1]); push!(rb2, rate(Db, t, (0.5, TPULSE))[1])
        end
        sort!(rb); sort!(rb2)
        q(v, pp) = v[clamp(round(Int, pp * length(v)), 1, length(v))]
        writedlm(joinpath(outdir, "pulse_D_$(tag).csv"), hcat(t, D), ',')
        line = @sprintf("PULSE %s sigma0=%.3f F1=%.3f pairs=%d e=%.6f,%.6f r=%.4f r_lo=%.4f r_hi=%.4f r2=%.4f r2_lo=%.4f r2_hi=%.4f sign_change=%s D0p25=%.4e D2p5=%.4e",
                        tag, s0, F1, npr, e[1], e[2], r, q(rb, 0.025), q(rb, 0.975), r2, q(rb2, 0.025), q(rb2, 0.975), string(cross), D[25 > length(D) ? 1 : 25], D[end])
        open(joinpath(outdir, "pulse_$(tag).txt"), "w") do io; println(io, line); end
    end
    results[c] = line
    println(line); flush(stdout)
end
println("all done")
