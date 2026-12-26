"""Verdict of the closed test of the mechanism (rule results/decision_rule_closed_mechanism_2026-11-27.txt).

usage: python3 -I closed_mechanism_verdict.py <repository root of the project> <output text file>
Reads modern/analysis/closed_mechanism_2026-11-27 (output of scripts/closed_mechanism.jl), the coupled references in
modern/analysis/review_controls_2026-11-27 and the escape and recovery rates in modern/runs.
"""
import math
import os
import re
import sys

import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
W = os.path.join(ROOT, "modern", "analysis", "closed_mechanism_2026-11-27")
REF = os.path.join(ROOT, "modern", "analysis", "review_controls_2026-11-27")
RUNS = os.path.join(ROOT, "modern", "runs")
TAGS = ["0800", "0830", "0850", "0870", "0890", "0900", "0910", "0920", "0923", "0926"]
THETA0, EPS_A, MU, EPS_F = 1.0, 0.34, 7.5, 3e-4
THETA1, SIGMA1, XBAR, DBAR = 0.01 / 0.513, 0.01 / 1.071, 1.0147, 1.7463
A, F0, F1 = 0.25, 8.0, 0.1
KT, KS = THETA1 / math.sqrt(EPS_F), SIGMA1 / math.sqrt(EPS_F)
TLO, THI = 0.46, 0.80
lines = []


def say(s=""):
    lines.append(s)


def finish():
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0)


# ---------------- A: uncoupled atmosphere ----------------
U = np.genfromtxt(os.path.join(W, "uncoupled_runs.csv"), delimiter=",", names=True)
nb = sum(1 for n in U.dtype.names if n.startswith("bx"))
bx = np.array([[r["bx%d" % b] for b in range(1, nb + 1)] for r in U])
Ts = np.unique(U["T"])
grid = {}
flags = []
for T in Ts:
    k = np.where(U["T"] == T)[0]
    allb = bx[k].ravel()
    m, se = allb.mean(), allb.std(ddof=1) / math.sqrt(len(allb))
    m_r = [bx[i].mean() for i in k]; se_r = [bx[i].std(ddof=1) / math.sqrt(nb) for i in k]
    if abs(m_r[0] - m_r[1]) > 4 * math.hypot(se_r[0], se_r[1]):
        flags.append(T)
    grid[round(T, 2)] = (m, se)
C = np.genfromtxt(os.path.join(W, "coupled_long.csv"), delimiter=",", names=True)
bal_u = np.abs(U["balance_resid"]).max()
bal_c = 0.0
for tag in TAGS:
    s0 = int(tag) / 1000; c = C[np.abs(C["sigma0"] - s0) < 1e-9]
    bal_c = max(bal_c, abs(c["D"].mean() - A * (F0 + F1 * c["T"].mean() - c["x"].mean())))

say("CLOSED TEST OF THE MECHANISM IN THE BOX MODEL: VERDICT (rule committed in 22ef729 before the runs)")
say("")
say("Acceptance (mean balance of the x equation, tolerance 1e-4): largest residual %.1e over the %d uncoupled runs, %.1e over"
    " the %d long coupled runs" % (bal_u, len(U), bal_c, len(TAGS)))
if bal_u > 1e-4 or bal_c > 1e-4:
    say("ACCEPTANCE FAILS: no verdict computed (rule A4)."); finish()
say("Two-run check (A4): %s" % ("no T flagged" if not flags else "flagged T = " + ", ".join("%.2f" % t for t in flags)))
m0, se0 = grid[0.0]
D0 = A * (F0 - m0)
say("D0 uncoupled atmosphere at T = 0 (F = F0): <x> = %.5f +- %.5f (xbar %.4f), <Delta> by balance %.5f (Deltabar %.4f)"
    % (m0, se0, XBAR, D0, DBAR))

Tg = np.array([t for t in sorted(grid) if TLO - 1e-9 <= t <= THI + 1e-9])
yg = np.array([grid[t][0] for t in Tg]); sg = np.array([grid[t][1] for t in Tg])


def polyform(y, deg):
    c = np.polyfit(Tg, y, deg, w=1 / sg)
    dc = np.polyder(c)
    return (lambda T: np.polyval(c, T)), (lambda T: np.polyval(dc, T)), c


def localform(y):
    """local weighted linear fit (rule A6 fallback), tabulated at steps of 1e-4 on [TLO - 0.02, THI + 0.02] (at least two grid values in the kernel) and
    interpolated; outside the table the end values are held (a root there is not evaluable by rule B2)"""
    def coeffs(T):
        T = np.atleast_1d(np.asarray(T, float))
        w = np.clip(1 - np.abs(Tg[None, :] - T[:, None]) / 0.035, 0, None) / sg[None, :] ** 2
        d = Tg[None, :] - T[:, None]
        S0, S1, S2 = w.sum(1), (w * d).sum(1), (w * d * d).sum(1)
        Y0, Y1 = (w * y[None, :]).sum(1), (w * d * y[None, :]).sum(1)
        det = S0 * S2 - S1 ** 2
        return (S2 * Y0 - S1 * Y1) / det, (S0 * Y1 - S1 * Y0) / det
    tt = np.arange(TLO - 0.02, THI + 0.02 + 1e-12, 1e-4)
    v, sl = coeffs(tt)
    assert np.all(np.isfinite(v)) and np.all(np.isfinite(sl))
    return (lambda T: np.interp(T, tt, v)), (lambda T: np.interp(T, tt, sl)), None


def chi2red(f, y):
    r = (y - f(Tg)) / sg
    return (r ** 2).sum() / (len(Tg) - 3), [(t, v) for t, v in zip(Tg, r) if abs(v) > 4]


fq = polyform(yg, 2)
c2q, outl = chi2red(fq[0], yg)
PRIMARY = "quadratic" if c2q <= 2 else "local linear"
c2l, _ = chi2red(polyform(yg, 1)[0], yg); c2c, _ = chi2red(polyform(yg, 3)[0], yg)
say("A6 fit of <x>(T) over T = %.2f to %.2f (%d values): reduced chi-square quadratic %.2f (linear %.2f, cubic %.2f);"
    " residuals beyond 4 se: %s -> primary form: %s"
    % (TLO, THI, len(Tg), c2q, c2l * (len(Tg) - 3) / (len(Tg) - 2), c2c * (len(Tg) - 3) / (len(Tg) - 4),
       "none" if not outl else ", ".join("%.2f (%.1f)" % o for o in outl), PRIMARY))
say("   quadratic coefficients of <x>: %s; slope d<x>/dT at T = 0.55, 0.65, 0.72: %s"
    % (", ".join("%.4f" % v for v in fq[2]), ", ".join("%.3f" % fq[1](t) for t in (0.55, 0.65, 0.72))))


def make_forcing(form):
    xf, dxf, _ = form
    th = lambda T: THETA0 + KT * (xf(T) - XBAR)
    ds = lambda T: KS * (A * (F0 + F1 * T - xf(T)) - DBAR)
    dth = lambda T: KT * dxf(T)
    dsg = lambda T: KS * A * (F1 - dxf(T))
    return th, ds, dth, dsg


def closed_roots(fc, s0, step=1e-5, psimax=None):
    """Fixed points of the closed ocean B1 with Psi > 0 and T in [TLO, THI] (rule B2), sorted by ascending Psi.
    The equations of B2 are solved by a scan in T: the T equation gives Psi(T) = (theta_u(T)/(eps_a T) - 1/eps_a - 1)/mu,
    S = T - Psi, and the S equation leaves h(T) = S B(Psi) - sigma_u(T). The fixed-point iteration in T named in B2 does
    not converge where |d theta_u/dT| / (eps_a A) > 1 (local fit near periodic windows); the scan solves the same
    equations without iteration. psimax is not used (kept for the call signature)."""
    th, ds, _, _ = fc
    def H(T):
        psi = (th(T) / (EPS_A * T) - 1 / EPS_A - 1) / MU
        return T - psi, psi, (T - psi) * (1 + MU * psi) - (s0 + ds(T))
    T = np.arange(TLO, THI + 1e-12, step)
    S, psi, h = H(T)
    ok = (psi[:-1] > 0) & (psi[1:] > 0) & np.isfinite(h[:-1]) & np.isfinite(h[1:])
    idx = np.where(ok & (np.sign(h[:-1]) != np.sign(h[1:])))[0]
    out = []
    for i in idx:
        a, b = T[i], T[i + 1]; ha = h[i]
        for _ in range(50):
            m = 0.5 * (a + b); hm = H(np.array([m]))[2][0]
            if np.sign(hm) == np.sign(ha):
                a, ha = m, hm
            else:
                b = m
        t = 0.5 * (a + b); Sx, px, _ = H(np.array([t]))
        out.append((float(t), float(Sx[0]), float(px[0])))
    return sorted(out, key=lambda r: r[2])


def jac_eigs(fc, T, S, full=True):
    _, _, dth, dsg = fc
    j = np.array([[-1 / EPS_A - 1 - MU * (2 * T - S), MU * T], [-MU * S, -1 - MU * (T - 2 * S)]])
    if full:
        j[0, 0] += float(np.atleast_1d(dth(T))[0]) / EPS_A; j[1, 0] += float(np.atleast_1d(dsg(T))[0])
    return np.linalg.eigvals(j).real.max()


def base_roots(theta, sigma):
    c = [-MU ** 2, -MU * (1 / EPS_A + 2), theta * MU / EPS_A - sigma * MU - (1 / EPS_A + 1), theta / EPS_A - sigma * (1 / EPS_A + 1)]
    r = sorted(v.real for v in np.roots(c) if abs(v.imag) < 1e-10 and v.real > 0)
    return [(theta / (EPS_A * (1 / EPS_A + 1 + MU * q)), sigma / (1 + MU * q), q) for q in r]


def summary(tag):
    d = {}
    for l in open(os.path.join(REF, "summary_%s.txt" % tag)):
        for kv in l.split():
            k, v = kv.split("=")
            d[k] = [float(x) for x in v.split(",")] if "," in v else float(v)
    return d


ref = {}
for tag in TAGS:
    s0 = int(tag) / 1000; D = summary(tag)
    kap = float(re.search(r"RESULT box=full1 kappa=([\d.]+)", open(os.path.join(RUNS, "kappa_s%s_n2000" % tag, "kappa2.log")).read()).group(1))
    L = np.array([[float(v) for v in l.split()] for l in open(os.path.join(RUNS, "lyapunov_on_s%s.txt" % tag)) if not l.startswith("#")])
    rmid = 0.5 * (abs(L[:, 2].mean()) + abs((L[:, 1] + L[:, 2]).mean()))
    c = C[np.abs(C["sigma0"] - s0) < 1e-9]
    se50 = math.sqrt(c["T"].var(ddof=1) + c["S"].var(ddof=1))
    b = base_roots(THETA0, s0)
    ref[tag] = dict(s0=s0, D=D, kap=kap, rmid=rmid, on=(D["on_T"], D["on_S"]), edge=(D["free_edge_T"], D["free_edge_S"]),
                    long=(c["T"].mean(), c["S"].mean()), long_x=c["x"].mean(), se50=se50, b_on=b[-1][:2], b_sa=b[0][:2])


def evaluate(fc):
    """predictions and criteria at all forcing values for one form of the forcing"""
    rows = {}
    for tag in TAGS:
        R = ref[tag]; s0 = R["s0"]; rts = closed_roots(fc, s0)
        on = rts[-1] if len(rts) >= 2 else None; sa = rts[0] if len(rts) >= 2 else None
        on_ok = on is not None and TLO <= on[0] <= THI; sa_ok = sa is not None and TLO <= sa[0] <= THI
        r = dict(nroots=len(rts), on=on, sa=sa, res=max([residual(fc, s0, x) for x in rts] or [0.0]))
        r["rec"] = -jac_eigs(fc, on[0], on[1]) if on_ok else float("nan")
        r["esc"] = jac_eigs(fc, sa[0], sa[1]) if sa_ok else float("nan")
        r["rec_fr"] = -jac_eigs(fc, on[0], on[1], False) if on_ok else float("nan")
        r["esc_fr"] = jac_eigs(fc, sa[0], sa[1], False) if sa_ok else float("nan")
        db_on = math.dist(R["on"], R["b_on"]); r["db_on"] = db_on
        r["dp_on"] = math.dist(R["on"], on[:2]) if on_ok else float("nan")
        r["dp_on_long"] = math.dist(R["long"], on[:2]) if on_ok else float("nan")
        r["db_on_long"] = math.dist(R["long"], R["b_on"])
        r["C1"] = on_ok and r["dp_on"] <= 0.5 * db_on
        r["C1long"] = on_ok and r["dp_on_long"] <= 0.5 * r["db_on_long"]
        r["C3"] = on_ok and 1 / 1.25 <= r["rec"] / R["rmid"] <= 1.25
        if tag != "0800":
            db_e = math.dist(R["edge"], R["b_sa"]); r["db_e"] = db_e
            r["dp_e"] = math.dist(R["edge"], sa[:2]) if sa_ok else float("nan")
            r["C2"] = sa_ok and r["dp_e"] <= 0.5 * db_e
            r["C4"] = sa_ok and 1 / 1.25 <= r["esc"] / R["kap"] <= 1.25
            # D6: common forcing of the predicted on state for both states
            if on_ok:
                th, ds, _, _ = fc
                tc = float(np.atleast_1d(th(on[0]))[0]); sc = s0 + float(np.atleast_1d(ds(on[0]))[0])
                bc = base_roots(tc, sc)
                r["dc_e"] = math.dist(R["edge"], bc[0][:2]) if len(bc) == 2 else float("nan")
            else:
                r["dc_e"] = float("nan")
            r["D6strong"] = sa_ok and ((not (r["dc_e"] <= 0.5 * db_e)) or (r["dc_e"] >= 2 * r["dp_e"]))
        rows[tag] = r
    return rows


# self-checks of the code (no judged value): baseline roots against the Julia root finder of the controls; frozen
# Jacobian at the baseline against the eigenvalue identity u = mu (Psi_on - Psi_sa); residual of the closed fixed points
nofb = ((lambda T: 0 * np.asarray(T) + THETA0), (lambda T: 0 * np.asarray(T)), (lambda T: 0 * np.asarray(T)), (lambda T: 0 * np.asarray(T)))
chk = []
for tag in TAGS:
    R = ref[tag]; D = R["D"]; b = base_roots(THETA0, R["s0"])
    chk.append(max(abs(b[0][0] - D["avg_saddle_T"]), abs(b[0][1] - D["avg_saddle_S"]), abs(b[-1][0] - D["avg_on_T"]), abs(b[-1][1] - D["avg_on_S"])))
    u = MU * (b[-1][2] - b[0][2])
    chk.append(abs(jac_eigs(nofb, b[0][0], b[0][1]) - u)); chk.append(abs(-jac_eigs(nofb, b[-1][0], b[-1][1]) - u))
    rb = closed_roots(nofb, R["s0"])
    chk.append(max(abs(rb[0][0] - b[0][0]), abs(rb[-1][0] - b[-1][0]), abs(rb[0][1] - b[0][1]), abs(rb[-1][1] - b[-1][1])))
say("Self-checks of the code (baseline roots, eigenvalue identity, closed root finder without feedback): largest deviation %.1e" % max(chk))
if max(chk) > 1e-5:
    say("SELF-CHECK FAILS: no verdict computed."); finish()


def residual(fc, s0, X):
    th, ds, _, _ = fc; T, S = X[0], X[1]; q = abs(T - S)
    th_, ds_ = float(np.atleast_1d(th(T))[0]), float(np.atleast_1d(ds(T))[0])
    return max(abs(-(T - th_) / EPS_A - T - MU * q * T), abs(s0 + ds_ - S - MU * q * S))


forms = {"quadratic": fq, "linear": polyform(yg, 1), "cubic": polyform(yg, 3), "local linear": localform(yg)}
P = evaluate(make_forcing(forms[PRIMARY]))

# D4 bootstrap of the primary form
rng = np.random.default_rng(20261127)
NBOOT = 1000
keys = ["dp_on", "dp_e", "rec", "esc", "C1", "C2", "C3", "C4"]
boot = {tag: {k: [] for k in keys} for tag in TAGS}
bootx = {tag: {"on": [], "edge": []} for tag in TAGS}
for _ in range(NBOOT):
    yb = yg + sg * rng.standard_normal(len(yg))
    form = polyform(yb, 2) if PRIMARY == "quadratic" else localform(yb)
    fc = make_forcing(form)
    for tag in TAGS:
        R = ref[tag]; s0 = R["s0"]; rts = closed_roots(fc, s0, step=1e-4, psimax=0.6)
        on = rts[-1] if len(rts) >= 2 else None; sa = rts[0] if len(rts) >= 2 else None
        B = boot[tag]
        on_ok = on is not None and TLO <= on[0] <= THI; sa_ok = sa is not None and TLO <= sa[0] <= THI
        dpo = math.dist(R["on"], on[:2]) if on_ok else float("nan"); rec = -jac_eigs(fc, on[0], on[1]) if on_ok else float("nan")
        B["dp_on"].append(dpo); B["rec"].append(rec)
        B["C1"].append(on_ok and dpo <= 0.5 * P[tag]["db_on"]); B["C3"].append(on_ok and 1 / 1.25 <= rec / R["rmid"] <= 1.25)
        bootx[tag]["on"].append(float(np.atleast_1d(form[0](R["on"][0]))[0]))
        if tag != "0800":
            dpe = math.dist(R["edge"], sa[:2]) if sa_ok else float("nan"); esc = jac_eigs(fc, sa[0], sa[1]) if sa_ok else float("nan")
            B["dp_e"].append(dpe); B["esc"].append(esc)
            B["C2"].append(sa_ok and dpe <= 0.5 * P[tag]["db_e"]); B["C4"].append(sa_ok and 1 / 1.25 <= esc / R["kap"] <= 1.25)
            bootx[tag]["edge"].append(float(np.atleast_1d(form[0](R["edge"][0]))[0]))


def ci(v):
    v = np.array(v, float); v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (float("nan"), float("nan"))


def pt(x):
    return "none" if x is None else "%.4f,%.4f" % (x[0], x[1])


def yn(b):
    return "yes" if b else "NO"


say("")
say("Primary prediction (%s form, full Jacobian B3). Distances in (T, S): coupled to prediction / coupled to baseline;"
    " rates: predicted (95%% bootstrap interval) against measured" % PRIMARY)
say("sigma0 | on: pred T,S | d_pred/d_base C1 | rec pred [CI] / r_mid C3 || edge: pred T,S | d_pred/d_base C2 | esc pred [CI] / kappa C4")
fails = []
for tag in TAGS:
    r, R, B = P[tag], ref[tag], boot[tag]
    on = r["on"]; sa = r["sa"]
    lo, hi = ci(B["rec"])
    s = "%s | %s | %.4f/%.4f %s | %.3f [%.3f,%.3f] / %.3f %s" % (
        tag, pt(on), r["dp_on"], r["db_on"], yn(r["C1"]), r["rec"], lo, hi, R["rmid"], yn(r["C3"]))
    for k in ("C1", "C3"):
        if not r[k]:
            lab = ""
            if k == "C1" and 0.5 * r["db_on"] < 2 * R["se50"]:
                lab = " (below the resolution of the reference)"
            fails.append("%s at %s%s" % (k, tag, lab))
    if tag != "0800":
        lo, hi = ci(B["esc"])
        s += " || %s | %.4f/%.4f %s | %.3f [%.3f,%.3f] / %.3f %s" % (
            pt(sa), r["dp_e"], r["db_e"], yn(r["C2"]), r["esc"], lo, hi, R["kap"], yn(r["C4"]))
        for k in ("C2", "C4"):
            if not r[k]:
                fails.append("%s at %s" % (k, tag))
    if r["nroots"] != 2:
        s += "  [%d positive roots]" % r["nroots"]
    say(s)
say("")
say("Largest residual of the closed vector field at the predicted fixed points: %.1e" % max(P[t]["res"] for t in TAGS))
okpos = all(P[t]["C1"] for t in TAGS) and all(P[t]["C2"] for t in TAGS[1:])
okrate = all(P[t]["C3"] for t in TAGS) and all(P[t]["C4"] for t in TAGS[1:])
strong = all(P[t]["D6strong"] for t in TAGS[1:])
say("VERDICT: the closed mechanism %s. Positions (C1, C2): %s. Rates (C3, C4): %s."
    % ("HOLDS" if okpos and okrate else "FAILS", "hold" if okpos else "fail", "hold" if okrate else "fail"))
say("Failing: " + ("none" if not fails else "; ".join(fails)))
say("Stronger phrase (forcing that differs between the states, D6 condition at all nine values): %s" % ("allowed" if strong and okpos else "not allowed"))
say("")
say("D1 the one free function <x>(T): primary fit at the coupled T (95%% interval) against the coupled mean; theta_u, sigma_u - sigma0 against coupled")
for tag in TAGS:
    R, D = ref[tag], ref[tag]["D"]; xf = forms[PRIMARY][0]
    xo = float(np.atleast_1d(xf(R["on"][0]))[0]); lo, hi = ci(bootx[tag]["on"])
    bo = D["on_D"] - A * (F0 + F1 * D["on_T"] - D["on_x"])
    s = "%s on T=%.4f <x> %.4f [%.4f,%.4f] vs %.4f (long run %.4f) | th %.4f vs %.4f, ds %.4f vs %.4f | bal %.1e" % (
        tag, R["on"][0], xo, lo, hi, D["on_x"], R["long_x"], THETA0 + KT * (xo - XBAR), THETA0 + KT * (D["on_x"] - XBAR),
        KS * (A * (F0 + F1 * R["on"][0] - xo) - DBAR), KS * (D["on_D"] - DBAR), bo)
    if tag != "0800":
        xe = float(np.atleast_1d(xf(R["edge"][0]))[0]); lo, hi = ci(bootx[tag]["edge"])
        be = D["free_edge_D"] - A * (F0 + F1 * D["free_edge_T"] - D["free_edge_x"])
        s += " || edge T=%.4f <x> %.4f [%.4f,%.4f] vs %.4f | th %.4f vs %.4f | bal %.1e" % (
            R["edge"][0], xe, lo, hi, D["free_edge_x"], THETA0 + KT * (xe - XBAR), THETA0 + KT * (D["free_edge_x"] - XBAR), be)
    say(s)
say("")
say("D2 frozen Jacobian (secondary) and ratio escape/recovery: rec_frozen/r_mid, esc_frozen/kappa; ratio full, frozen, measured kappa/r_mid")
for tag in TAGS[1:]:
    r, R = P[tag], ref[tag]
    say("%s rec_fr %.3f (%.2f) esc_fr %.3f (%.2f) | ratio full %.2f frozen %.2f measured %.2f" % (
        tag, r["rec_fr"], r["rec_fr"] / R["rmid"], r["esc_fr"], r["esc_fr"] / R["kap"], r["esc"] / r["rec"],
        r["esc_fr"] / r["rec_fr"], R["kap"] / R["rmid"]))
r8 = P["0800"]
say("0800 rec_fr %.3f (%.2f)" % (r8["rec_fr"], r8["rec_fr"] / ref["0800"]["rmid"]))
say("")
say("D3 reference noise: se_50 of the on position, 0.5 d_base, C1 against the long coupled run (500 time units)")
say(" ".join("%s:%.4f/%.4f/%s" % (t, ref[t]["se50"], 0.5 * P[t]["db_on"], yn(P[t]["C1long"])) for t in TAGS))
say("")
say("D4 share of bootstrap replicates in which each criterion holds (C1 C2 C3 C4)")
say(" ".join("%s:%.2f/%s/%.2f/%s" % (t, np.mean(boot[t]["C1"]), "-" if t == "0800" else "%.2f" % np.mean(boot[t]["C2"]),
                                    np.mean(boot[t]["C3"]), "-" if t == "0800" else "%.2f" % np.mean(boot[t]["C4"])) for t in TAGS))
say("")
say("D5 other fit forms: criteria failing (positions | rates)")
for name, form in forms.items():
    if name == PRIMARY:
        continue
    Q = evaluate(make_forcing(form))
    fp = [k + "@" + t for t in TAGS for k in ("C1", "C2") if k in Q[t] and not Q[t][k]]
    fr = [k + "@" + t for t in TAGS for k in ("C3", "C4") if k in Q[t] and not Q[t][k]]
    say("%-12s %s | %s" % (name, " ".join(fp) or "none", " ".join(fr) or "none"))
say("")
say("D6 common forcing of the predicted on state for both states: distance of its saddle to the coupled edge state, against the"
    " closed prediction and the baseline")
say(" ".join("%s:%.4f/%.4f/%.4f" % (t, P[t]["dc_e"], P[t]["dp_e"], P[t]["db_e"]) for t in TAGS[1:]))
say("")
say("Notes")
lab = [t for t in TAGS if not P[t]["C1"] and 0.5 * P[t]["db_on"] < 2 * ref[t]["se50"]]
say("Resolution label of C1 (formal): " + ("none" if not lab else ", ".join(
    "%s d_pred %.4f vs 2 se_50 %.4f" % (t, P[t]["dp_on"], 2 * ref[t]["se50"]) for t in lab))
    + "; where d_pred exceeds 2 se_50 the label does not explain the failure.")
w = 1 / sg ** 2; wmed = np.median(w)
say("Weights 1/se^2 of the grid values relative to their median (largest three): " + ", ".join(
    "T=%.2f %.0f" % (Tg[i], w[i] / wmed) for i in np.argsort(w)[::-1][:3]))
say("Kernel half-width 0.035: distance of the predicted on-state T to the nearest grid value with weight above 10 times the median: "
    + " ".join("%s:%.4f" % (t, min(abs(P[t]["on"][0] - Tg[i]) for i in range(len(Tg)) if w[i] > 10 * wmed)) for t in TAGS if P[t]["on"]))
say("Deviations from the rule (implementation only; no criterion, threshold, grid or fit choice changed): (a) the roots of B2 are"
    " found by a scan in T over [0.46, 0.80] that solves the same equations, because the fixed-point iteration in T named in B2"
    " does not converge where |d theta_u/dT|/(eps_a A) > 1; (b) with more than two roots the saddle is the smallest and the on"
    " state the largest Psi, as the rule's text says; (c) the table of the local fit covers [0.44, 0.82], where at least two"
    " grid values lie in the kernel.")
finish()
