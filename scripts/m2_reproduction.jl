# Reproduction of the three-box model M2 (Alkhayuon et al. 2019) against the pass test results/m2_reproduction_pass_test_2026-11-26.txt.
# Usage:  julia --project=. scripts/m2_reproduction.jl OUTFILE
include(joinpath(@__DIR__, "..", "src", "box_model_m2.jl"))
using .BoxModelM2, OrdinaryDiffEq, Printf, LinearAlgebra
const SV = 1e6
out = ARGS[1]
io = open(out, "w")
say(s) = (println(s); println(io, s); flush(io))

say("M2 reproduction run, $(Libc.strftime("%Y-%m-%d %H:%M", time())) local; pass test commit f243862")
targets = (lsn = -0.05445, hopf = 0.2133, usn = 0.2138)

function summarize(p, label)
    pts = branch_points(p)
    say("  branch points ($label):")
    for b in pts
        J = m2_jacobian(p, b.SN, b.ST); ev = eigvals(J) .* BoxModelM2.YEAR
        say(@sprintf("    %-4s on %-4s q = %8.4f Sv  H = %+.6f  (S_N, S_T) = (%.6f, %.6f)  eigenvalues per year %s", b.kind, b.branch, b.q / SV, b.H,
                     b.SN, b.ST, join([@sprintf("%.4g%+.4gi", real(x), imag(x)) for x in ev], ", ")))
    end
    return pts
end

# ---------------- primary test, 1 x CO2 ----------------
p1 = m2_params(:co2x1)
say("\nPRIMARY TEST (1 x CO2)")
pts = summarize(p1, "1 x CO2")
f_neg = [b for b in pts if b.kind == :fold && b.branch == :qneg]
f_pos = [b for b in pts if b.kind == :fold && b.branch == :qpos]
h_pos = [b for b in pts if b.kind == :hopf && b.branch == :qpos]
Hlsn = isempty(f_neg) ? NaN : minimum(b.H for b in f_neg)
Husn = isempty(f_pos) ? NaN : maximum(b.H for b in f_pos)
HHopf = isempty(h_pos) ? NaN : h_pos[argmax([b.q for b in h_pos])].H
ok = all(isfinite, (Hlsn, Husn, HHopf)) && abs(Hlsn - targets.lsn) <= 2e-4 && abs(HHopf - targets.hopf) <= 2e-4 &&
     abs(Husn - targets.usn) <= 2e-4 && HHopf < Husn
say(@sprintf("  H_lsn  %+.5f  target %+.5f  difference %+.5f", Hlsn, targets.lsn, Hlsn - targets.lsn))
say(@sprintf("  H_Hopf %+.5f  target %+.5f  difference %+.5f", HHopf, targets.hopf, HHopf - targets.hopf))
say(@sprintf("  H_usn  %+.5f  target %+.5f  difference %+.5f", Husn, targets.usn, Husn - targets.usn))
say("  Hopf below the upper fold on the q > 0 branch: $(HHopf < Husn)")
say("  VERDICT OF THE PRIMARY TEST: $(ok ? "PASS" : "FAIL")")

# ---------------- secondary checks ----------------
# on-state equilibrium at hosing H: the q > 0 root of H(q) = H above the upper fold q
function on_state(p, H, qfold)
    g(q) = equilibrium_from_q(p, q)[1] - H
    lo = qfold; hi = 80 * SV
    for _ in 1:200
        m = (lo + hi) / 2
        (g(lo) * g(m) <= 0) ? (hi = m) : (lo = m)
    end
    e = equilibrium_from_q(p, (lo + hi) / 2)
    return e[2], e[3]
end
function saddle_state(p, H, qfold)
    g(q) = equilibrium_from_q(p, q)[1] - H
    qs = range(1e-6 * SV, qfold, length = 4001); v = g.(qs)
    i = findlast(k -> v[k] * v[k + 1] <= 0, 1:length(qs) - 1)
    i === nothing && return nothing
    lo, hi = qs[i], qs[i + 1]
    for _ in 1:200
        m = (lo + hi) / 2
        (g(lo) * g(m) <= 0) ? (hi = m) : (lo = m)
    end
    e = equilibrium_from_q(p, (lo + hi) / 2)
    return e[2], e[3]
end
sc(S, p) = 100 * (S - p.S0)
function rev_rhs!(dx, x, ph, t)
    scaled_rhs!(dx, x, ph, t); dx .*= -1; return nothing
end
# true if a reversed-time trajectory from next to the on state stays bounded (unstable periodic orbit around the on state)
function upo_exists(p, H, qfold; years = 6000.0)
    SNo, STo = on_state(p, H, qfold); sd = saddle_state(p, H, qfold)
    xo = [sc(SNo, p), sc(STo, p)]; xs = [sc(sd[1], p), sc(sd[2], p)]; R = 3 * norm(xo - xs)
    x0 = xo .+ [1e-4, 0.0]
    cb = DiscreteCallback((u, t, integ) -> norm(u - xo) > R, terminate!)
    sol = solve(ODEProblem(rev_rhs!, x0, (0.0, years), (p, H)), Tsit5(); reltol = 1e-10, abstol = 1e-12, callback = cb, save_everystep = false)
    return sol.t[end] >= years - 1e-6
end
say("\nSECONDARY CHECKS (descriptive)")
qfold = f_pos[argmax([b.H for b in f_pos])].q
# S2: subcritical Hopf
Hs2 = HHopf - 2e-5
say(@sprintf("  S2 unstable periodic orbit at H = H_Hopf - 2e-5 = %.5f: %s", Hs2, upo_exists(p1, Hs2, qfold)))
# S1: homoclinic point by bisection on the existence of the orbit
function bisect_hom(p, lo, hi, qf)
    (!upo_exists(p, lo, qf) && upo_exists(p, hi, qf)) || return (NaN, NaN)
    for _ in 1:30
        m = (lo + hi) / 2
        upo_exists(p, m, qf) ? (hi = m) : (lo = m)
    end
    return (lo, hi)
end
say(@sprintf("     orbit at H = 0.190: %s", upo_exists(p1, 0.19, qfold)))
let (lo, hi) = bisect_hom(p1, 0.19, Hs2, qfold)
    say(isfinite(lo) ? @sprintf("  S1 H_hom %.5f (bracket [%.6f, %.6f]) against 0.2128", (lo + hi) / 2, lo, hi) :
        "  S1 H_hom not bracketed between 0.19 and H_Hopf")
end
# S3: Bogdanov-Takens point, gamma varied: trace at the upper fold changes sign
function fold_trace(gm)
    p = m2_params(:co2x1; gamma = gm)
    detq(q) = (e = equilibrium_from_q(p, q); J = m2_jacobian(p, e[2], e[3]); det(J))
    qs = range(1e-6 * SV, 60 * SV, length = 20001); d = detq.(qs)
    is = [i for i in 1:length(qs) - 1 if d[i] * d[i + 1] < 0]
    isempty(is) && return (NaN, NaN)
    best = nothing; bestH = -Inf
    for i in is
        lo_, hi_ = qs[i], qs[i + 1]
        for _ in 1:200
            m = (lo_ + hi_) / 2
            (detq(lo_) * detq(m) <= 0) ? (hi_ = m) : (lo_ = m)
        end
        e = equilibrium_from_q(p, (lo_ + hi_) / 2)
        if e[1] > bestH
            bestH = e[1]; best = e
        end
    end
    J = m2_jacobian(p, best[2], best[3])
    return tr(J), best[1]
end
let glo = 0.10, ghi = 0.39
    tlo, _ = fold_trace(glo); thi, _ = fold_trace(ghi)
    if isfinite(tlo) && isfinite(thi) && tlo * thi < 0
        for _ in 1:60
            m = (glo + ghi) / 2; tm, _ = fold_trace(m)
            (tlo * tm <= 0) ? (ghi = m) : (glo = m; tlo = tm)
        end
        gbt = (glo + ghi) / 2; _, Hbt = fold_trace(gbt)
        say(@sprintf("  S3 Bogdanov-Takens point (H, gamma) = (%.4f, %.4f) against (0.2268, 0.1559)", Hbt, gbt))
    else
        say(@sprintf("  S3 no sign change of the trace at the upper fold between gamma 0.10 (%.3g) and 0.39 (%.3g)", tlo, thi))
    end
end
# S4: 2 x CO2 with the hosing pattern of Table 1 (assumption)
p2 = m2_params(:co2x2)
pts2 = summarize(p2, "2 x CO2, pattern of Table 1 assumed")
f2n = [b.H for b in pts2 if b.kind == :fold && b.branch == :qneg]; f2p = [b.H for b in pts2 if b.kind == :fold && b.branch == :qpos]
h2 = [b for b in pts2 if b.kind == :hopf && b.branch == :qpos]
H2lsn = isempty(f2n) ? NaN : minimum(f2n); H2usn = isempty(f2p) ? NaN : maximum(f2p)
H2hopf = isempty(h2) ? NaN : h2[argmax([b.q for b in h2])].H
say(@sprintf("  S4 2 x CO2: H_lsn %+.5f (target -0.3792), H_Hopf %+.5f (0.3888), H_usn %+.5f (0.4225)", H2lsn, H2hopf, H2usn))
if all(isfinite, (H2hopf, H2usn))
    qf2 = [b.q for b in pts2 if b.kind == :fold && b.branch == :qpos][argmax(f2p)]
    let (lo, hi) = bisect_hom(p2, H2hopf - 0.2, H2hopf - 2e-5, qf2)
        say(isfinite(lo) ? @sprintf("     2 x CO2 H_hom %.5f (target 0.3555)", (lo + hi) / 2) : "     2 x CO2 H_hom not bracketed")
    end
end
# S5: overturning at H = 0 and at the salinities of Table 3
SNo, STo = on_state(p1, 0.0, qfold)
say(@sprintf("  S5 1 x CO2, H = 0: on state q = %.3f Sv at (S_N, S_T) = (%.6f, %.6f); q at the salinities of Table 3: %.3f Sv",
             overturning(p1, SNo) / SV, SNo, STo, overturning(p1, 0.034912) / SV))
close(io)
