# Box model M2: the three-box reduction of the five-box model of Wood et al., as given by Alkhayuon, Ashwin, Jackson, Quinn and Wood
# (2019, Proc. R. Soc. A 475, 20190051), Eqs. (8) and (9), with the parameters of their Tables 1, 3 and 4 (1 x CO2) and 5 and 6
# (2 x CO2). Reproduction test: results/m2_reproduction_pass_test_2026-11-26.txt.
#
# State (S_N, S_T), salinities of the North and Tropical Atlantic boxes; S_S and S_B are fixed; S_IP follows from the conservation of
# salt C = V_N S_N + V_T S_T + V_S S_S + V_IP S_IP + V_B S_B with C from the salinities of Table 3 (or 5). The overturning is
#   q = lambda [alpha (T_S - T_0) + beta (S_N - S_S)] / (1 + lambda alpha mu)     (m^3/s)
# and for q >= 0
#   V_N dS_N/dt = q (S_T - S_N) + K_N (S_T - S_N) - F_N S_0
#   V_T dS_T/dt = q [gamma S_S + (1 - gamma) S_IP - S_T] + K_S (S_S - S_T) + K_N (S_N - S_T) - F_T S_0
# for q < 0
#   V_N dS_N/dt = |q| (S_B - S_N) + K_N (S_T - S_N) - F_N S_0
#   V_T dS_T/dt = |q| (S_N - S_T) + K_S (S_S - S_T) + K_N (S_N - S_T) - F_T S_0
# Surface fluxes F_X = F_X0 + c_X H (Sv) with the hosing pattern of Table 1. SI units; mu in deg C s m^-3 (see the pass test, reading ii).
module BoxModelM2

export M2Params, m2_params, overturning, salinity_ip, m2_rhs, m2_jacobian, equilibrium_from_q, branch_points, scaled_rhs!

const SV = 1e6           # m^3/s
const YEAR = 3.15e7      # s, as in Appendix B of the paper

struct M2Params
    VN::Float64; VT::Float64; VS::Float64; VIP::Float64; VB::Float64
    SS::Float64; SB::Float64; C::Float64
    alpha::Float64; beta::Float64; S0::Float64; TS::Float64; T0::Float64
    KN::Float64; KS::Float64; lambda::Float64; gamma::Float64; mu::Float64
    FN0::Float64; FT0::Float64; cN::Float64; cT::Float64
end

"""
    m2_params(set = :co2x1; gamma = nothing)

Parameters of Tables 3 and 4 (:co2x1) or 5 and 6 (:co2x2). The hosing pattern (c_N, c_T) of Table 1 is printed for 1 x CO2 only; for
:co2x2 the same pattern is used on the baseline fluxes of Table 5 (an assumption, secondary check S4 of the pass test).
"""
function m2_params(set::Symbol = :co2x1; gamma = nothing)
    SN0, ST0, SS, SIP0, SB = 0.034912, 0.035435, 0.034427, 0.034668, 0.034538
    if set === :co2x1
        VN, VT, VS, VIP, VB = 0.3261e17, 0.7777e17, 0.8897e17, 2.2020e17, 8.6490e17
        FN0, FT0 = 0.384, -0.723
        TS, T0, KN, KS, lam, gam, mu = 4.773, 2.650, 5.456, 5.447, 2.79e7, 0.39, 5.5e-8
    elseif set === :co2x2
        VN, VT, VS, VIP, VB = 0.3683e17, 0.5418e17, 0.6097e17, 1.4860e17, 9.9250e17
        FN0, FT0 = 0.486, -0.997
        TS, T0, KN, KS, lam, gam, mu = 7.919, 3.870, 1.762, 1.872, 1.62e7, 0.36, 22e-8
    else
        throw(ArgumentError("set must be :co2x1 or :co2x2"))
    end
    C = VN * SN0 + VT * ST0 + VS * SS + VIP * SIP0 + VB * SB
    gam = gamma === nothing ? gam : Float64(gamma)
    return M2Params(VN, VT, VS, VIP, VB, SS, SB, C, 0.12, 790.0, 0.035, TS, T0, KN * SV, KS * SV, lam, gam, mu,
                    FN0 * SV, FT0 * SV, 0.1311 * SV, 0.6961 * SV)
end

aq(p::M2Params) = p.lambda / (1 + p.lambda * p.alpha * p.mu)
overturning(p::M2Params, SN) = aq(p) * (p.alpha * (p.TS - p.T0) + p.beta * (SN - p.SS))
salinity_ip(p::M2Params, SN, ST) = (p.C - p.VN * SN - p.VT * ST - p.VS * p.SS - p.VB * p.SB) / p.VIP

"Right-hand side (dS_N/dt, dS_T/dt) in 1/s at hosing H."
function m2_rhs(p::M2Params, SN, ST, H)
    q = overturning(p, SN); FN = p.FN0 + p.cN * H; FT = p.FT0 + p.cT * H
    if q >= 0
        SIP = salinity_ip(p, SN, ST)
        dN = (q * (ST - SN) + p.KN * (ST - SN) - FN * p.S0) / p.VN
        dT = (q * (p.gamma * p.SS + (1 - p.gamma) * SIP - ST) + p.KS * (p.SS - ST) + p.KN * (SN - ST) - FT * p.S0) / p.VT
    else
        a = -q
        dN = (a * (p.SB - SN) + p.KN * (ST - SN) - FN * p.S0) / p.VN
        dT = (a * (SN - ST) + p.KS * (p.SS - ST) + p.KN * (SN - ST) - FT * p.S0) / p.VT
    end
    return dN, dT
end

"Analytic 2 x 2 Jacobian of m2_rhs (1/s)."
function m2_jacobian(p::M2Params, SN, ST)
    q = overturning(p, SN); b = aq(p) * p.beta
    if q >= 0
        SIP = salinity_ip(p, SN, ST); g = p.gamma
        J11 = (b * (ST - SN) - q - p.KN) / p.VN
        J12 = (q + p.KN) / p.VN
        J21 = (b * (g * p.SS + (1 - g) * SIP - ST) - q * (1 - g) * p.VN / p.VIP + p.KN) / p.VT
        J22 = (-q * (1 - g) * p.VT / p.VIP - q - p.KS - p.KN) / p.VT
    else
        a = -q
        J11 = (-b * (p.SB - SN) - a - p.KN) / p.VN
        J12 = p.KN / p.VN
        J21 = (-b * (SN - ST) + a + p.KN) / p.VT
        J22 = (-a - p.KS - p.KN) / p.VT
    end
    return [J11 J12; J21 J22]
end

"""
    equilibrium_from_q(p, q)

The equilibrium with overturning q (m^3/s): returns (H, S_N, S_T). For fixed q, S_N follows from the formula of q, and the two equations
are linear in S_T and H.
"""
function equilibrium_from_q(p::M2Params, q)
    SN = p.SS + (q / aq(p) - p.alpha * (p.TS - p.T0)) / p.beta
    if q >= 0
        # S_T = SN + (FN0 + cN H) S0 / (q + KN) = A0 + A1 H
        A0 = SN + p.FN0 * p.S0 / (q + p.KN); A1 = p.cN * p.S0 / (q + p.KN)
        rpos = (ST, H) -> q * (p.gamma * p.SS + (1 - p.gamma) * salinity_ip(p, SN, ST) - ST) + p.KS * (p.SS - ST) + p.KN * (SN - ST) - (p.FT0 + p.cT * H) * p.S0
        R0 = rpos(A0, 0.0); R1 = rpos(A0 + A1, 1.0) - R0     # affine in H along S_T = A0 + A1 H
        H = -R0 / R1
        return H, SN, A0 + A1 * H
    else
        a = -q
        # North: a (SB - SN) + KN (ST - SN) - (FN0 + cN H) S0 = 0  ->  ST = SN + [(FN0 + cN H) S0 - a (SB - SN)] / KN = A0 + A1 H
        A0 = SN + (p.FN0 * p.S0 - a * (p.SB - SN)) / p.KN; A1 = p.cN * p.S0 / p.KN
        rneg = (ST, H) -> a * (SN - ST) + p.KS * (p.SS - ST) + p.KN * (SN - ST) - (p.FT0 + p.cT * H) * p.S0
        R0 = rneg(A0, 0.0); R1 = rneg(A0 + A1, 1.0) - R0
        H = -R0 / R1
        return H, SN, A0 + A1 * H
    end
end

function _bisect(f, a, b; iters = 200)
    fa = f(a)
    for _ in 1:iters
        m = (a + b) / 2; fm = f(m)
        (fa * fm <= 0) ? (b = m) : (a = m; fa = fm)
    end
    return (a + b) / 2
end

"""
    branch_points(p; qmin = -40 Sv, qmax = 60 Sv, n = 200001)

Folds (zero of det J) and Hopf points (zero of trace J with det J > 0) along the equilibrium branches q > 0 and q < 0, located by sign
changes on a grid of q and refined by bisection. Returns a vector of named tuples (kind, branch, q, H, S_N, S_T).
"""
function branch_points(p::M2Params; qmin = -40 * SV, qmax = 60 * SV, n = 200001)
    out = NamedTuple[]
    for (lo, hi, br) in ((1e-9 * SV, qmax, :qpos), (qmin, -1e-9 * SV, :qneg))
        qs = range(lo, hi, length = n)
        detq(q) = (e = equilibrium_from_q(p, q); J = m2_jacobian(p, e[2], e[3]); J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1])
        trq(q) = (e = equilibrium_from_q(p, q); J = m2_jacobian(p, e[2], e[3]); J[1, 1] + J[2, 2])
        d = detq.(qs); t = trq.(qs)
        for i in 1:(n - 1)
            if d[i] * d[i + 1] < 0
                qf = _bisect(detq, qs[i], qs[i + 1]); e = equilibrium_from_q(p, qf)
                push!(out, (kind = :fold, branch = br, q = qf, H = e[1], SN = e[2], ST = e[3]))
            end
            if t[i] * t[i + 1] < 0
                qh = _bisect(trq, qs[i], qs[i + 1]); e = equilibrium_from_q(p, qh)
                detq(qh) > 0 && push!(out, (kind = :hopf, branch = br, q = qh, H = e[1], SN = e[2], ST = e[3]))
            end
        end
    end
    return out
end

"In-place right-hand side for the scaled salinities x = 100 (S - S0) and time in years; parameters (p, H)."
function scaled_rhs!(dx, x, ph, t)
    p, H = ph
    SN = p.S0 + x[1] / 100; ST = p.S0 + x[2] / 100
    dN, dT = m2_rhs(p, SN, ST, H)
    dx[1] = 100 * YEAR * dN; dx[2] = 100 * YEAR * dT
    return nothing
end

end # module
