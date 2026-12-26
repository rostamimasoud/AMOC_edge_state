# Controls asked for by the review of 27 Nov 2026; rules in results/decision_rule_review_controls_2026-11-27.txt.
# R1: position of the edge state from free trajectories released from the track (no bisection).
# R2 inputs: exact time means of x and Delta on the on attractor and near the edge state.
# R3: recovery of the on state measured directly (kick of an ensemble; autocorrelation of Psi).
# R4: finite-time spectrum of the edge state without selection by lifetime (sigma0 = 0.9).
# All means use the integrator states (every 10th step), not the interpolated output of trajectory().
# usage: julia --project=. -t 4 scripts/review_controls.jl <output folder> <edge folder> [sigma0 ...]
include(joinpath(@__DIR__, "..", "src", "stommel_l84.jl"))
using .StommelL84, DynamicalSystems, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEq, LinearAlgebra, JLD2, Printf, Dates, DelimitedFiles

const SC = 5000.0
const DT = 7.5e-6
const THETA0, EPS_A, MU = 1.0, 0.34, 7.5
const QUICK = get(ENV, "QUICK", "0") == "1"   # smoke test: tiny ensembles and short runs
const NPICK, TSPIN, TMEAN, TALL, TKICK, NKICK = QUICK ? (3, 0.05, 0.1, 0.3, 0.1, 1) : (200, 10.0, 50.0, 60.0, 4.0, 200)

outdir = ARGS[1]; edgedir = ARGS[2]
sigmas = QUICK ? [0.9] : length(ARGS) > 2 ? parse.(Float64, ARGS[3:end]) :
         [0.800, 0.830, 0.850, 0.870, 0.890, 0.900, 0.910, 0.920, 0.923, 0.926]
mkpath(outdir)

"Positive roots of the cubic of the averaged ocean as (T, S, Psi), sorted by Psi (saddle first, on state last)."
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

"Larger eigenvalue (real part) of the oceanic Jacobian of Eq. (15) at (T, S)."
function lam_plus(T, S)
    s = sign(T - S)
    j11 = -1 / EPS_A - 1 - MU * s * (2T - S); j12 = MU * s * T
    j21 = -MU * s * S; j22 = -1 - MU * s * (T - 2S)
    tr = j11 + j22; dt = j11 * j22 - j12 * j21; disc = (tr / 2)^2 - dt
    return disc >= 0 ? tr / 2 + sqrt(disc) : tr / 2
end

make_integ(u0, p) = init(ODEProblem(rhs_scaled!, collect(u0), (0.0, 1e6), p), DP5(); adaptive = false, dt = DT,
                         save_everystep = false, save_start = false, save_end = false, dense = false, maxiters = typemax(Int))

near(u, a) = hypot(u[4] - a[4], u[5] - a[5]) < 0.05

function r1_edge(E, picks, aon, aoff, p)
    nsteps = round(Int, 0.6 / DT); acc = zeros(8); cnt = 0; ntr = 0
    for k in picks
        integ = make_integ(Vector(E[k, :]), p); contributed = false
        for st in 1:nsteps
            step!(integ)
            st % 10 == 0 || continue
            u = integ.u
            (near(u, aon) || near(u, aoff)) && break
            st * DT >= 0.3 || continue
            T, S = u[4], u[5]
            acc .+= (T, S, SC * u[1], SC^2 * (u[2]^2 + u[3]^2), T^2, S^2, lam_plus(T, S), (T - S))
            cnt += 1; contributed = true
        end
        ntr += contributed
    end
    m = acc ./ cnt
    return (ntraj = ntr, nsamp = cnt, T = m[1], S = m[2], x = m[3], D = m[4], sdT = sqrt(max(m[5] - m[1]^2, 0)),
            sdS = sqrt(max(m[6] - m[2]^2, 0)), lam = m[7])
end

function on_run(aon, p)
    integ = make_integ(Vector(aon), p)
    for _ in 1:round(Int, TSPIN / DT); step!(integ); end
    nmean = round(Int, TMEAN / DT); nall = round(Int, TALL / DT); kick_every = round(Int, 0.25 / DT)
    acc = zeros(7); cnt = 0; psi = Float64[]; kicks = Vector{Vector{Float64}}()
    for st in 1:nall
        step!(integ); u = integ.u
        if st <= nmean && st % 10 == 0
            T, S = u[4], u[5]
            acc .+= (T, S, SC * u[1], SC^2 * (u[2]^2 + u[3]^2), T^2, S^2, lam_plus(T, S)); cnt += 1
        end
        st % 1000 == 0 && push!(psi, u[4] - u[5])
        if st % kick_every == 0 && length(kicks) < NKICK
            push!(kicks, copy(u))
        end
    end
    m = acc ./ cnt
    return (T = m[1], S = m[2], x = m[3], D = m[4], sdT = sqrt(max(m[5] - m[1]^2, 0)), sdS = sqrt(max(m[6] - m[2]^2, 0)),
            lam = m[7]), psi, kicks
end

function kick_run(states, e, p; δ = 0.01, tlen = TKICK)
    nsteps = round(Int, tlen / DT); every = round(Int, 0.01 / DT); d = zeros(nsteps ÷ every)
    for u0 in states
        i1 = make_integ(u0, p); uk = copy(u0); uk[4] += δ * e[1]; uk[5] += δ * e[2]; i2 = make_integ(uk, p); r = 0
        for st in 1:nsteps
            step!(i1); step!(i2)
            if st % every == 0
                r += 1; d[r] += (i2.u[4] - i1.u[4]) * e[1] + (i2.u[5] - i1.u[5]) * e[2]
            end
        end
    end
    return d ./ length(states)
end

function r4_spectrum(E, picks, aon, aoff, p)
    Δt = 7.5e-4; nwin = round(Int, 0.6 / Δt); ntr = round(Int, 0.1 / Δt); sums = zeros(5); m = 0
    for k in picks
        ds = CoupledODEs(rhs_scaled!, Vector(E[k, :]), p; diffeq = (alg = DP5(), adaptive = false, dt = DT))
        tands = TangentDynamicalSystem(ds; k = 5); λs = zeros(5); ok = true
        for w in 1:nwin
            step!(tands, Δt, true)
            u = current_state(tands)
            if near(u, aon) || near(u, aoff)
                ok = false; break
            end
            F = qr(Matrix(current_deviations(tands)))
            w > ntr && (λs .+= log.(abs.(diag(F.R))))
            set_deviations!(tands, Matrix(F.Q))
        end
        if ok
            sums .+= λs ./ ((nwin - ntr) * Δt); m += 1
        end
    end
    return sums ./ max(m, 1), m
end

t0 = now()
tracks = Dict{Float64,Any}()
for s0 in sigmas   # serial loading; the threaded loop below only computes
    tag = @sprintf("%04d", round(Int, 1000 * s0))
    f = joinpath(edgedir, "edge_s$(tag)_n2000.jld2")
    tracks[s0] = (Matrix(load(f, "edge")), load(f, "time"), load(f, "a1"), load(f, "a2"))
end
Threads.@threads for s0 in sigmas
    tag = @sprintf("%04d", round(Int, 1000 * s0))
    E, tE, a1, a2 = tracks[s0]
    aon, aoff = (a1[4] - a1[5] > 0) ? (a1, a2) : (a2, a1)
    p = parameters_scaled(s0)
    idx = findall(>=(2.25), tE); picks = round.(Int, range(idx[1], idx[end], length = NPICK))
    trT = sum(E[i, 4] for i in idx) / length(idx); trS = sum(E[i, 5] for i in idx) / length(idx)
    trlam = sum(lam_plus(E[i, 4], E[i, 5]) for i in idx) / length(idx)
    r1 = r1_edge(E, picks, aon, aoff, p)
    on, psi, kicks = on_run(aon, p)
    fp = averaged_fixed_points(s0); sad = fp[1]
    e = [sad[1] - on.T, sad[2] - on.S]; e ./= norm(e)
    d = kick_run(kicks, e, p)
    writedlm(joinpath(outdir, "psi_$(tag).csv"), psi, ',')
    writedlm(joinpath(outdir, "kick_$(tag).csv"), d, ',')
    open(joinpath(outdir, "summary_$(tag).txt"), "w") do io
        @printf(io, "sigma0=%.3f\n", s0)
        @printf(io, "track_T=%.6f track_S=%.6f track_lam=%.6f\n", trT, trS, trlam)
        @printf(io, "free_edge_ntraj=%d free_edge_nsamp=%d free_edge_T=%.6f free_edge_S=%.6f free_edge_x=%.6f free_edge_D=%.6f free_edge_sdT=%.6f free_edge_sdS=%.6f free_edge_lam=%.6f\n",
                r1.ntraj, r1.nsamp, r1.T, r1.S, r1.x, r1.D, r1.sdT, r1.sdS, r1.lam)
        @printf(io, "on_T=%.6f on_S=%.6f on_x=%.6f on_D=%.6f on_sdT=%.6f on_sdS=%.6f on_lam_mean=%.6f on_lam_at_mean=%.6f\n",
                on.T, on.S, on.x, on.D, on.sdT, on.sdS, on.lam, lam_plus(on.T, on.S))
        @printf(io, "avg_saddle_T=%.6f avg_saddle_S=%.6f avg_on_T=%.6f avg_on_S=%.6f kick_e=%.6f,%.6f\n",
                sad[1], sad[2], length(fp) > 1 ? fp[end][1] : NaN, length(fp) > 1 ? fp[end][2] : NaN, e[1], e[2])
        @printf(io, "attr_on_T=%.6f attr_on_S=%.6f attr_off_T=%.6f attr_off_S=%.6f\n", aon[4], aon[5], aoff[4], aoff[5])
    end
    if abs(s0 - 0.9) < 1e-9
        lam, m = r4_spectrum(E, picks, aon, aoff, p)
        open(joinpath(outdir, "spectrum_unselected_0900.txt"), "w") do io
            @printf(io, "members=%d lambda=%s\n", m, join((@sprintf("%.4f", v) for v in lam), ","))
        end
    end
    @printf("sigma0 %.3f done [%s]\n", s0, string(canonicalize(now() - t0))); flush(stdout)
end
println("all done [", canonicalize(now() - t0), "]")
