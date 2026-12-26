"""Fixed points and eigenvalues of the uncoupled Stommel ocean of the model M1, and arithmetic for the sheet of 26 Nov 2026.
Usage: python3 -I uncoupled_ocean_sheet.py
Uncoupled ocean: the ocean equations of src/stommel_l84.jl (rhs_scaled) with the atmosphere at its mean, T_surf = theta0 and
S_surf = sigma0:
    dT/dt = -(T - theta0)/eps_a - T - mu |S - T| T,      dS/dt = sigma0 - S - mu |S - T| S,
eps_a = 0.34, mu = 7.5, theta0 = 1 (parameters_default). With q = T - S the fixed points solve one equation in q:
    q > 0:  T = (theta0/eps_a) / (1/eps_a + 1 + mu q),  S = sigma0 / (1 + mu q)  (on state and saddle)
    q < 0:  T = (theta0/eps_a) / (1/eps_a + 1 + mu |q|), S = sigma0 / (1 + mu |q|)  (off state)
The Jacobian is analytic in each region (|S - T| smooth away from q = 0).
"""
import math
import numpy as np

EPS_A, MU, THETA0 = 0.34, 7.5, 1.0
SIGMAS = [0.800, 0.850, 0.900, 0.920, 0.926]

def ts(q, s0):
    a = abs(q)
    return (THETA0 / EPS_A) / (1 / EPS_A + 1 + MU * a), s0 / (1 + MU * a)

def g(q, s0):
    T, S = ts(q, s0)
    return T - S - q

def roots(s0, lo, hi, n=200000):
    qs = np.linspace(lo, hi, n); v = [g(q, s0) for q in qs]; out = []
    for i in range(n - 1):
        if v[i] == 0 or v[i] * v[i + 1] < 0:
            a, b = qs[i], qs[i + 1]
            for _ in range(200):
                m = 0.5 * (a + b)
                if g(a, s0) * g(m, s0) <= 0: b = m
                else: a = m
            out.append(0.5 * (a + b))
    return out

def jac(T, S):
    if T > S:   # |S - T| = T - S
        return np.array([[-1 / EPS_A - 1 - MU * (2 * T - S), MU * T], [-MU * S, -1 - MU * (T - 2 * S)]])
    return np.array([[-1 / EPS_A - 1 - MU * (S - 2 * T), -MU * T], [MU * S, -1 - MU * (2 * S - T)]])

def rhs(T, S, s0):
    a = abs(S - T)
    return (-(T - THETA0) / EPS_A - T - MU * a * T, s0 - S - MU * a * S)

def fold():
    lo, hi = 0.92, 0.94
    for _ in range(100):
        m = 0.5 * (lo + hi)
        if len(roots(m, 1e-6, 2.0, 20000)) >= 2: lo = m
        else: hi = m
    return lo

if __name__ == "__main__":
    print("sigma0 | on state (T, S), q, eigenvalues | saddle (T, S), q, eigenvalues | off state (T, S), eigenvalues | |on - saddle| | max residual")
    rows = {}
    for s0 in SIGMAS:
        rp = sorted(roots(s0, 1e-9, 2.0)); rn = roots(s0, -2.0, -1e-9)
        assert len(rp) == 2 and len(rn) == 1, (s0, rp, rn)
        qs, qon = rp[0], rp[1]; qoff = rn[0]
        pts = {}
        for name, q in (("on", qon), ("saddle", qs), ("off", qoff)):
            T, S = ts(q, s0); ev = np.sort(np.linalg.eigvals(jac(T, S)).real)[::-1]
            res = max(abs(x) for x in rhs(T, S, s0))
            pts[name] = (T, S, q, ev, res)
        d = math.hypot(pts["on"][0] - pts["saddle"][0], pts["on"][1] - pts["saddle"][1])
        rows[s0] = (pts, d)
        print("%.3f | (%.4f, %.4f) q %.4f ev %+.3f %+.3f | (%.4f, %.4f) q %.4f ev %+.3f %+.3f | (%.4f, %.4f) ev %+.3f %+.3f | %.4f | %.1e" % (
            s0, pts["on"][0], pts["on"][1], pts["on"][2], *pts["on"][3], pts["saddle"][0], pts["saddle"][1], pts["saddle"][2],
            *pts["saddle"][3], pts["off"][0], pts["off"][1], *pts["off"][3], d, max(p[4] for p in pts.values())))
    print("\nfold of the uncoupled ocean (on state and saddle merge): sigma0 = %.5f" % fold())
    print("\nratio of the saddle unstable eigenvalue u to the magnitude of the slowest on-state eigenvalue:")
    for s0 in SIGMAS:
        pts, d = rows[s0]
        print("  %.3f  u = %.4f  on slowest = %.4f  ratio %.3f" % (s0, pts["saddle"][3][0], pts["on"][3][0], pts["saddle"][3][0] / abs(pts["on"][3][0])))


# ---------------------------------------------------------------------------------------------------------------------------
# Expected alpha per cell and record-length arithmetic (values already seen, typed from notes/reproduction_log_2026-11-24.txt,
# section 9b: kappa of the edge state at box scale 1 and lambda_1 of the saddle, both at eps_f = 3e-4, paper protocol).
# alpha = kappa / lambda_1 with lambda_1(eps_f) = lambda_1(3e-4) * 3e-4 / eps_f (lambda_1 of the attractors scales as 1/eps_f,
# Fig. S2 of Mehling et al. 2024; assumed for the saddle) and kappa either flat in eps_f (untested) or equal to u of the
# uncoupled saddle (prediction of the averaged ocean).
KAPPA = {0.800: 1.720, 0.850: 1.330, 0.900: 0.686, 0.920: 0.536, 0.926: 0.407}
LAMBDA1 = {0.800: 526.86, 0.850: 534.25, 0.900: 537.15, 0.920: 538.85, 0.926: 540.13}
EPSF = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
RECORDS = [("RAPID", 19), ("EN4 on disk", 20), ("GLORYS12", 33), ("ORAS5", 68)]

def expected_alpha():
    print("\nexpected alpha = kappa / lambda_1(eps_f); first with kappa-hat (flat in eps_f), then with u of the uncoupled saddle")
    print("  (* = alpha > 0.3, kappa no longer small against lambda_1; ! = kappa > lambda_1)")
    hdr = "  sigma0  " + "".join("%11.0e" % e for e in EPSF)
    for label, rate in (("kappa-hat", lambda s0: KAPPA[s0]),
                        ("u", lambda s0: sorted(np.linalg.eigvals(jac(*ts(sorted(roots(s0, 1e-9, 2.0))[0], s0))).real)[-1])):
        print("  " + label); print(hdr)
        for s0 in SIGMAS:
            r = rate(s0); line = "  %.3f   " % s0
            for e in EPSF:
                lam = LAMBDA1[s0] * 3e-4 / e; a = r / lam
                line += "%10.4f%s" % (a, "!" if r > lam else ("*" if a > 0.3 else " "))
            print(line)

def records():
    print("\nrecord-length arithmetic: one model time unit is a century (Mehling et al. 2024, p. 8); L = record length in time units")
    print("  e-folding times held by a record, L * rate, for kappa-hat at sigma0 0.80 .. 0.926 and for u (= on-state rate, uncoupled)")
    us = {s0: sorted(np.linalg.eigvals(jac(*ts(sorted(roots(s0, 1e-9, 2.0))[0], s0))).real)[-1] for s0 in SIGMAS}
    for name, yrs in RECORDS:
        L = yrs / 100
        print("  %-12s %3d years, L = %.2f: kappa-hat %s | u %s" % (name, yrs, L, " ".join("%.3f" % (L * KAPPA[s]) for s in SIGMAS),
              " ".join("%.3f" % (L * us[s]) for s in SIGMAS)))
    print("  e-folding times 1/rate in years: kappa-hat %s | u %s" % (" ".join("%.0f" % (100 / KAPPA[s]) for s in SIGMAS),
          " ".join("%.0f" % (100 / us[s]) for s in SIGMAS)))
    print("  relative sd of a decay rate r estimated from a continuous record of length L, sqrt(2 / (r L)) (large-L result for an")
    print("  Ornstein-Uhlenbeck process, recalled, optimistic for short records), at sigma0 = 0.90 (u = %.3f) and 0.926 (u = %.3f):" % (us[0.9], us[0.926]))
    for name, yrs in RECORDS:
        L = yrs / 100
        print("    %-12s %s" % (name, "  ".join("%.1f" % math.sqrt(2 / (us[s] * L)) for s in (0.9, 0.926))))
    print("  gain of common history per decimal digit of initial accuracy, ln(10) / lambda_1 at sigma0 = 0.9, in years:")
    print("    " + "  ".join("eps_f %.0e: %.3g" % (e, 100 * math.log(10) / (LAMBDA1[0.9] * 3e-4 / e)) for e in EPSF))

EDGE_MEAN = {0.800: (0.7412, 0.7249), 0.850: (0.7145, 0.6782), 0.900: (0.6762, 0.6098), 0.920: (0.6532, 0.5670),
             0.926: (0.6459, 0.5526)}   # coupled edge state, mean (T, S) after spin-up, modern/runs/edge_s0*_n2000.log (seen)

def distances():
    print("\ndistances in (T, S), Euclidean, dimensionless: |off - saddle| (uncoupled); coupled edge-state mean against the uncoupled")
    print("saddle and on state; kappa-hat / u")
    for s0 in SIGMAS:
        qs, qon = sorted(roots(s0, 1e-9, 2.0)); qoff = roots(s0, -2.0, -1e-9)[0]
        on, sa, off = ts(qon, s0), ts(qs, s0), ts(qoff, s0); e = EDGE_MEAN[s0]
        u = sorted(np.linalg.eigvals(jac(*sa)).real)[-1]
        print("  %.3f  |off - saddle| %.4f   |edge - saddle| %.4f (dT %+.4f, dS %+.4f)   |edge - on| %.4f   kappa-hat / u %.2f" % (
            s0, math.dist(off, sa), math.dist(e, sa), e[0] - sa[0], e[1] - sa[1], math.dist(e, on), KAPPA[s0] / u))

if __name__ == "__main__":
    distances(); expected_alpha(); records()


# ---------------------------------------------------------------------------------------------------------------------------
# Origin of the identity u = |slowest on-state rate|. With A = 1/eps_a + 1 + mu q and B = 1 + mu q the fixed points (q > 0 region)
# are the roots of the cubic P(q) = (theta0/eps_a) B - sigma0 A - q A B = -mu^2 (q - q_1)(q - q_2)(q - q_3). The Jacobian is
# diag(-A, -B) + mu (T, S)^T (-1, 1), so trace J = -1/eps_a - 2 - 3 mu q and det J = A B + mu (T B - S A) = -P'(q) at a fixed point;
# hence the eigenvalues at the root q_i are -mu (q_i - q_j) and -mu (q_i - q_k) over the two other roots. For the on state and the
# saddle this gives u = mu (q_on - q_saddle) = |slowest on-state eigenvalue|. Checked numerically here.
def identity_check():
    print("\neigenvalues at the fixed points against -mu (q_i - q_j) over the other roots of the cubic in q:")
    for s0 in SIGMAS:
        c = [-MU ** 2, -MU * (1 / EPS_A + 2), THETA0 * MU / EPS_A - s0 * MU - (1 / EPS_A + 1), THETA0 / EPS_A - s0 * (1 / EPS_A + 1)]
        rq = sorted(np.roots(c).real)
        qs, qon = sorted(roots(s0, 1e-9, 2.0)); worst = 0.0
        for qi in (qon, qs):
            others = [r for r in rq if abs(r - qi) > 1e-9]
            pred = sorted([-MU * (qi - r) for r in others]); ev = sorted(np.linalg.eigvals(jac(*ts(qi, s0))).real)
            worst = max(worst, max(abs(a - b) for a, b in zip(pred, ev)))
        print("  %.3f  roots of the cubic %s; largest difference of the eigenvalues %.1e; mu (q_on - q_saddle) = %.4f" % (
            s0, " ".join("%+.4f" % r for r in rq), worst, MU * (qon - qs)))

if __name__ == "__main__":
    identity_check()
