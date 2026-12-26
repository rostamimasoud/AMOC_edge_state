"""Verdicts of the controls asked for by the review of 27 Nov 2026 (rules R1 to R5 of
results/decision_rule_review_controls_2026-11-27.txt) and the descriptive numbers that go with them.

usage: python3 -I review_controls_verdict.py <repository root of the project> <output text file>
Reads modern/analysis/review_controls_2026-11-27 (output of scripts/review_controls.jl) and modern/runs.
Writes the verdict text and modern/analysis/review_controls_2026-11-27/kappa_intervals.csv (R5).
"""
import math
import os
import re
import sys

import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
W = os.path.join(ROOT, "modern", "analysis", "review_controls_2026-11-27")
RUNS = os.path.join(ROOT, "modern", "runs")
TAGS = ["0800", "0830", "0850", "0870", "0890", "0900", "0910", "0920", "0923", "0926"]
THETA0, EPS_A, MU, EPS_F = 1.0, 0.34, 7.5, 3e-4
THETA1, SIGMA1, XBAR, DBAR = 0.01 / 0.513, 0.01 / 1.071, 1.0147, 1.7463
lines = []


def say(s=""):
    lines.append(s)


def summary(tag):
    d = {}
    for l in open(os.path.join(W, "summary_%s.txt" % tag)):
        for kv in l.split():
            k, v = kv.split("=")
            d[k] = [float(x) for x in v.split(",")] if "," in v else float(v)
    return d


def roots(theta, sigma):
    """positive roots of the cubic of the averaged ocean at forcing (theta, sigma), as (T, S, Psi), ascending Psi"""
    if not (np.isfinite(theta) and np.isfinite(sigma)):
        return []
    c = [-MU ** 2, -MU * (1 / EPS_A + 2), theta * MU / EPS_A - sigma * MU - (1 / EPS_A + 1), theta / EPS_A - sigma * (1 / EPS_A + 1)]
    r = sorted(v.real for v in np.roots(c) if abs(v.imag) < 1e-10 and v.real > 0)
    return [(theta / (EPS_A * (1 / EPS_A + 1 + MU * q)), sigma / (1 + MU * q), q) for q in r]


def lam_plus(T, S):
    s = np.sign(T - S); a = -1 / EPS_A - 1 - MU * s * (2 * T - S); b = MU * s * T; c = -MU * s * S; d = -1 - MU * s * (T - 2 * S)
    tr, det = a + d, a * d - b * c
    return tr / 2 + math.sqrt(max(tr ** 2 / 4 - det, 0))


def kappa_fit(t, n):
    m = (n >= 0.03) & (n <= 0.7)
    if m.sum() < 5:
        return float("nan")
    return -np.polyfit(t[m], np.log(n[m]), 1)[0]


def slope_between(t, y, hi, lo):
    """least-squares slope of -ln y over the first contiguous stretch where lo <= y/y0 <= hi"""
    keep = []
    for ti, yi in zip(t, y):
        if yi < lo:
            break
        if yi <= hi:
            keep.append((ti, yi))
    if len(keep) < 5:
        return float("nan"), len(keep)
    a = np.array(keep)
    return -np.polyfit(a[:, 0], np.log(a[:, 1]), 1)[0], len(keep)


def acf(x, nlag):
    x = x - x.mean(); n = len(x); f = np.fft.rfft(x, 2 * n); c = np.fft.irfft(f * np.conj(f))[:nlag]
    return c / c[0]


rng = np.random.default_rng(20261127)
rows = {}
for tag in TAGS:
    s0 = int(tag) / 1000; D = summary(tag)
    k = re.search(r"RESULT box=full1 kappa=([\d.]+) .*?block_lo=([\d.]+) block_hi=([\d.]+)",
                  open(os.path.join(RUNS, "kappa_s%s_n2000" % tag, "kappa2.log")).read())
    kap, klo, khi = (float(v) for v in k.groups())
    L = np.array([[float(v) for v in l.split()] for l in open(os.path.join(RUNS, "lyapunov_on_s%s.txt" % tag)) if not l.startswith("#")])
    r_lo, r_hi = abs(L[:, 2].mean()), abs((L[:, 1] + L[:, 2]).mean())
    rmid = 0.5 * (r_lo + r_hi)
    # block bootstrap over contiguous members (blocks of 8 members, about one window of 7.5 time units)
    nb = len(L) // 8; bl = [L[8 * i:8 * i + 8] for i in range(nb)]; bs3, bs23 = [], []
    for _ in range(2000):
        pick = np.concatenate([bl[j] for j in rng.integers(0, nb, nb)])
        bs3.append(abs(pick[:, 2].mean())); bs23.append(abs((pick[:, 1] + pick[:, 2]).mean()))
    rb = (np.percentile(bs3, 2.5), np.percentile(bs3, 97.5), np.percentile(bs23, 2.5), np.percentile(bs23, 97.5))
    # R5: thirds of the track
    C = np.genfromtxt(os.path.join(RUNS, "kappa_s%s_n2000" % tag, "escape_curve_m%s.csv" % tag), delimiter=",", names=True)
    thirds = [kappa_fit(C["t"], C["third%d" % i]) for i in (1, 2, 3)]
    ulo, uhi = min([klo] + thirds), max([khi] + thirds)
    # R1
    dT, dS = D["free_edge_T"] - D["track_T"], D["free_edge_S"] - D["track_S"]
    # R2: effective forcing of each state from its own exact atmospheric means
    th_on = THETA0 + THETA1 * (D["on_x"] - XBAR) / math.sqrt(EPS_F); sg_on = s0 + SIGMA1 * (D["on_D"] - DBAR) / math.sqrt(EPS_F)
    th_e = THETA0 + THETA1 * (D["free_edge_x"] - XBAR) / math.sqrt(EPS_F); sg_e = s0 + SIGMA1 * (D["free_edge_D"] - DBAR) / math.sqrt(EPS_F)
    base = roots(THETA0, s0); r_on = roots(th_on, sg_on); r_e = roots(th_e, sg_e)
    on_c, ed_c = (D["on_T"], D["on_S"]), (D["free_edge_T"], D["free_edge_S"])
    d_on0 = math.dist(on_c, base[-1][:2]); d_e0 = math.dist(ed_c, base[0][:2])
    d_on1 = math.dist(on_c, r_on[-1][:2]) if len(r_on) == 2 else float("nan")
    d_e1 = math.dist(ed_c, r_e[0][:2]) if len(r_e) == 2 else float("nan")
    rec_sh = MU * (r_on[-1][2] - r_on[0][2]) if len(r_on) == 2 else float("nan")
    esc_sh = MU * (r_e[-1][2] - r_e[0][2]) if len(r_e) == 2 else float("nan")
    # R3
    d = np.loadtxt(os.path.join(W, "kick_%s.csv" % tag)); tk = 0.01 * np.arange(1, len(d) + 1); d0 = d[4]
    kick, nk = slope_between(tk[4:], d[4:] / d0, 0.7, 0.2)
    psi = np.loadtxt(os.path.join(W, "psi_%s.csv" % tag)); a = acf(psi, 2000); ta = 0.0075 * np.arange(len(a))
    acr, na = slope_between(ta, a, 0.8, 0.2)
    rows[tag] = dict(s0=s0, kap=kap, klo=klo, khi=khi, thirds=thirds, ulo=ulo, uhi=uhi, r_lo=r_lo, r_hi=r_hi, rmid=rmid, rb=rb,
                     dT=dT, dS=dS, D=D, th_on=th_on, sg_on=sg_on, th_e=th_e, sg_e=sg_e, d_on0=d_on0, d_on1=d_on1, d_e0=d_e0,
                     d_e1=d_e1, rec_sh=rec_sh, esc_sh=esc_sh, kick=kick, nk=nk, acr=acr, na=na, u0=MU * (base[-1][2] - base[0][2]))

say("CONTROLS ASKED FOR BY THE REVIEW OF 27 NOV 2026: VERDICTS (rules committed in 3e59496 before the runs)")
say("")
say("R1 position of the edge state without bisection (free trajectories, 0.3 <= t <= 0.6, until within 0.05 of an attractor)")
say("tag  ntraj  track (T, S)        free (T, S)         dT       dS       sd free (T, S)    sd on (T, S)")
ok1 = True
for t, r in rows.items():
    D = r["D"]; ok = abs(r["dT"]) < 0.005 and abs(r["dS"]) < 0.005 and D["free_edge_ntraj"] >= 30; ok1 &= ok
    say("%s  %4d   (%.4f, %.4f)   (%.4f, %.4f)   %+.4f  %+.4f   (%.4f, %.4f)  (%.4f, %.4f) %s" % (
        t, D["free_edge_ntraj"], D["track_T"], D["track_S"], D["free_edge_T"], D["free_edge_S"], r["dT"], r["dS"],
        D["free_edge_sdT"], D["free_edge_sdS"], D["on_sdT"], D["on_sdS"], "" if ok else "<- outside"))
say("R1 %s" % ("HOLDS" if ok1 else "FAILS"))
say("")
say("Local eigenvalues: track mean of lambda+ (as in the paper), lambda+ at the track mean, mean of lambda+ on the free samples,")
say("lambda+ at the free mean; on state: slowest eigenvalue at the mean (as in the paper) and its mean along the attractor")
for t, r in rows.items():
    D = r["D"]
    say("%s  edge %.3f %.3f %.3f %.3f | on %.3f %.3f | kappa %.3f recovery %.3f-%.3f" % (
        t, D["track_lam"], lam_plus(D["track_T"], D["track_S"]), D["free_edge_lam"], lam_plus(D["free_edge_T"], D["free_edge_S"]),
        abs(D["on_lam_at_mean"]), abs(D["on_lam_mean"]), r["kap"], r["r_lo"], r["r_hi"]))
say("")
say("R2 own mean atmosphere (exploratory). theta/sigma effective for on state and edge state; distances of the coupled states")
say("to the fixed points of the unshifted (0) and shifted (1) averaged ocean; rates of the shifted ocean against measured")
ok2a = ok2b = True
for t, r in rows.items():
    D = r["D"]
    a_ok = (r["d_on1"] <= 0.5 * r["d_on0"]) and (r["d_e1"] <= 0.5 * r["d_e0"])
    b_ok = (1 / 1.25 <= r["rec_sh"] / r["rmid"] <= 1.25) and (1 / 1.25 <= r["esc_sh"] / r["kap"] <= 1.25)
    ok2a &= bool(a_ok); ok2b &= bool(b_ok)
    say("%s on <x>=%.4f <D>=%.4f th=%.4f sg=%.4f | edge <x>=%.4f <D>=%.4f th=%.4f sg=%.4f | d_on %.4f->%.4f d_edge %.4f->%.4f | rec %.3f vs %.3f esc %.3f vs %.3f (u0 %.3f)" % (
        t, D["on_x"], D["on_D"], r["th_on"], r["sg_on"], D["free_edge_x"], D["free_edge_D"], r["th_e"], r["sg_e"],
        r["d_on0"], r["d_on1"], r["d_e0"], r["d_e1"], r["rec_sh"], r["rmid"], r["esc_sh"], r["kap"], r["u0"]))
say("R2a %s; R2b %s" % ("HOLDS" if ok2a else "FAILS", "HOLDS" if ok2b else "FAILS"))
say("")
say("R3 direct recovery: kick (ensemble mean, n points in fit) and autocorrelation of Psi, against the recovery range")
ok3 = True
for t, r in rows.items():
    ok = all(1 / 1.25 <= v / r["rmid"] <= 1.25 for v in (r["kick"], r["acr"]) if not math.isnan(v)) and not math.isnan(r["kick"]) and not math.isnan(r["acr"])
    ok3 &= ok
    say("%s  kick %.3f (n=%d)  acf %.3f (n=%d)  range %.3f-%.3f midpoint %.3f  ratios %.2f %.2f %s" % (
        t, r["kick"], r["nk"], r["acr"], r["na"], r["r_lo"], r["r_hi"], r["rmid"], r["kick"] / r["rmid"], r["acr"] / r["rmid"], "" if ok else "<- outside"))
say("R3 %s" % ("HOLDS" if ok3 else "FAILS"))
say("")
f4 = os.path.join(W, "spectrum_unselected_0900.txt")
if os.path.exists(f4):
    say("R4 unselected finite-time spectrum of the edge state at 0.9 (descriptive): " + open(f4).read().strip())
    say("   selected (Extended Data Table 1): 537.2, 0.154, -0.587, -5.85, -1178.8; kappa-hat 0.686")
say("")
say("R5 escape rate: block-bootstrap interval, thirds of the track, union")
with open(os.path.join(W, "kappa_intervals.csv"), "w") as fh:
    fh.write("tag,kappa,lo,hi\n")
    for t, r in rows.items():
        fh.write("%s,%.4f,%.4f,%.4f\n" % (t, r["kap"], r["ulo"], r["uhi"]))
        say("%s  %.3f [%.3f, %.3f]  thirds %s  union [%.3f, %.3f]" % (t, r["kap"], r["klo"], r["khi"],
                                                                     " ".join("%.3f" % v for v in r["thirds"]), r["ulo"], r["uhi"]))
say("")
say("Recovery range with a block bootstrap over contiguous members (blocks of 8; 95 percent): |lambda3| and |lambda2+lambda3|")
for t, r in rows.items():
    say("%s  |l3| %.3f [%.3f, %.3f]   |l2+l3| %.3f [%.3f, %.3f]" % (t, r["r_lo"], r["rb"][0], r["rb"][1], r["r_hi"], r["rb"][2], r["rb"][3]))
say("")
# Fig. 2a trajectories: decided and undecided after 6 time units
tree = np.genfromtxt(os.path.join(ROOT, "modern", "analysis", "figure1_2026-11-26", "tree.csv"), delimiter=",", names=True)
D9 = rows["0900"]["D"]; last = {}
for row in tree:
    last[(int(row["id"]), int(row["sign"]))] = row
dec = {1: 0, 2: 0}; und = {1: 0, 2: 0}
for (i, sg_), row in last.items():
    T, S, lab = row["T"], row["S"], int(row["label"])
    near_ = math.dist((T, S), (D9["attr_on_T"], D9["attr_on_S"])) < 0.05 or math.dist((T, S), (D9["attr_off_T"], D9["attr_off_S"])) < 0.05
    (dec if near_ else und)[lab] = (dec if near_ else und).get(lab, 0) + 1
say("Fig. 2a trajectories: reached an attractor within 6 time units: on %d, off %d; undecided and assigned by distance: on %d, off %d" % (
    dec.get(1, 0), dec.get(2, 0), und.get(1, 0), und.get(2, 0)))
# invariant line and logistic law between two fixed points with Psi > 0 (random parameters)
worst = 0.0
for _ in range(2000):
    ea, mu, th = rng.uniform(0.05, 2.0), rng.uniform(1.0, 20.0), 1.0
    smin = th / (1 + ea); s_ = rng.uniform(smin, smin + 0.4)
    c = [-mu ** 2, -mu * (1 / ea + 2), th * mu / ea - s_ * mu - (1 / ea + 1), th / ea - s_ * (1 / ea + 1)]
    q = sorted(v.real for v in np.roots(c) if abs(v.imag) < 1e-10 and v.real > 0)
    if len(q) != 2:
        continue
    X = [np.array([th / (ea * (1 / ea + 1 + mu * v)), s_ / (1 + mu * v)]) for v in q]
    dvec = X[1] - X[0]
    for sfrac in (0.2, 0.5, 0.8):
        x = X[0] + sfrac * dvec; ps = x[0] - x[1]
        f = np.array([-(x[0] - th) / ea - x[0] - mu * ps * x[0], s_ - x[1] - mu * ps * x[1]])
        pred = mu * (q[1] - q[0]) * sfrac * (1 - sfrac) * dvec
        worst = max(worst, np.linalg.norm(f - pred) / np.linalg.norm(pred))
say("Invariant line between the saddle and the on state, flow along it mu (Psi_on - Psi_sa) s (1 - s): largest relative deviation over 2000 random parameter sets %.1e" % worst)
# pairs needed to estimate alpha to 20 percent from one window of nine sizes spaced by factors of 2
for al in (0.0008, 0.0033):
    sx = (math.log(2) ** 2) * sum((k - 4) ** 2 for k in range(9)); f_ = 0.5
    n = (1 - f_) / f_ / (sx * (0.2 * al) ** 2)
    say("alpha %.4f: share changes by %.2f percent over the window; pairs per size for a 20 percent estimate (f = 0.5): %.1e" % (
        al, 100 * (256 ** al - 1), n))
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
