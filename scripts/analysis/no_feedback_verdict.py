"""Control without feedback (F1 = 0), rule results/decision_rule_no_feedback_2026-11-27.txt.

usage: python3 -I no_feedback_verdict.py <project root> repro
       python3 -I no_feedback_verdict.py <project root> verdict <output text file> <viability log> <tag near 0.920> <tag near 0.923>
repro: the three reproduction checks of stored F1 = 0.1 numbers at sigma0 = 0.900 (gate before any F1 = 0 run).
verdict: classes of kappa-hat / r_mid with and without feedback, and the verdict of the rule.
"""
import math
import os
import re
import sys

import numpy as np

ROOT, MODE = sys.argv[1], sys.argv[2]
RUNS = os.path.join(ROOT, "modern", "runs")
NF0 = os.environ.get("NITER_F0", "2000")   # bisections of the F1 = 0 tracks (amendment 2: 2600)
A = os.path.join(ROOT, "modern", "analysis", "no_feedback_2026-11-27")
MU, EPS_A, EPS_F = 7.5, 0.34, 3e-4
KT, KS, XBAR, DBAR = (0.01 / 0.513) / math.sqrt(EPS_F), (0.01 / 1.071) / math.sqrt(EPS_F), 1.0147, 1.7463
lines = []


def say(s=""):
    lines.append(s); print(s)


def kappa_result(path):
    t = open(path).read()
    m = re.search(r"RESULT box=full1 kappa=([\d.]+) .*?block_lo=([\d.]+) block_hi=([\d.]+)", t)
    return None if m is None else tuple(float(v) for v in m.groups())


def spectrum(path):
    return np.array([[float(v) for v in l.split()] for l in open(path) if not l.startswith("#")])


if MODE == "repro":
    D = os.path.join(A, "repro")
    k = kappa_result(os.path.join(D, "kappa", "kappa2.log")); k0 = kappa_result(os.path.join(RUNS, "kappa_s0900_n2000", "kappa2.log"))
    ok_a = k is not None and abs(k[0] - k0[0]) < 5e-5
    L, L0 = spectrum(os.path.join(D, "lyapunov_on_s0900.txt")), spectrum(os.path.join(RUNS, "lyapunov_on_s0900.txt"))
    dl = np.abs(L - L0).max() if L.shape == L0.shape else float("inf")
    dm = max(abs(L[:, 1].mean() - L0[:, 1].mean()), abs(L[:, 2].mean() - L0[:, 2].mean())) if L.shape == L0.shape else float("inf")
    ok_b = dm < 1e-3
    e = np.fromfile(os.path.join(D, "edge_s0900_n10.f32"), dtype=np.float32).reshape(-1, 5)
    e0 = np.fromfile(os.path.join(RUNS, "edge_s0900_n2000.f32"), dtype=np.float32, count=5 * 1000).reshape(-1, 5)
    de = np.abs(e[:1000].astype(float) - e0.astype(float)).max() if len(e) >= 1000 else float("inf")
    ok_c = de <= 1e-10
    h, h0 = open(os.path.join(D, "lyapunov_on_s0900.txt")).readline(), open(os.path.join(RUNS, "lyapunov_on_s0900.txt")).readline()
    strip = lambda x: re.sub(r", \d+ s$", "", x.strip())
    if L.shape == L0.shape:
        d15 = max(np.abs(L[:, 0] - L0[:, 0]).max(), np.abs(L[:, 4] - L0[:, 4]).max())
        d234 = np.abs(L[:, 1:4].sum(1) - L0[:, 1:4].sum(1)).max()
    else:
        d15 = d234 = float("inf")
    ok_b2 = strip(h) == strip(h0) and d15 <= 3e-6 and d234 <= 3e-6
    say("REPRODUCTION (F1 argument = 0.1, sigma0 = 0.900)")
    say("(a) kappa box full1: %s against stored %.4f -> %s" % ("none" if k is None else "%.4f" % k[0], k0[0], "PASS" if ok_a else "FAIL"))
    say("(b) spectrum: largest difference of any exponent %.2e, of the member means of lambda_2, lambda_3 %.2e -> %s" % (dl, dm, "PASS" if ok_b else "FAIL"))
    say("(c) edge track: %d rows, largest difference over the first 1000 rows %.2e -> %s" % (len(e), de, "PASS" if ok_c else "FAIL"))
    say("(b') amendment: header equal %s, largest difference of lambda_1 and lambda_5 %.1e, of lambda_2 + lambda_3 + lambda_4 %.1e -> %s"
        % (strip(h) == strip(h0), d15, d234, "PASS" if ok_b2 else "FAIL"))
    say("REPRODUCTION as written %s; with the amendment (a), (b'), (c) %s" % ("PASSES" if ok_a and ok_b and ok_c else "FAILS",
        "PASS: the F1 = 0 runs may start" if ok_a and ok_b2 and ok_c else "FAIL: no F1 = 0 run starts"))
    sys.exit(0)

OUT, VLOG, TAG1, TAG2 = sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
rng = np.random.default_rng(20261127)


def kappa_fit(t, n):
    m = (n >= 0.03) & (n <= 0.7)
    return -np.polyfit(t[m], np.log(n[m]), 1)[0] if m.sum() >= 5 else float("nan")


def rates(tag, f0):
    """kappa-hat with the interval of rule R5, r_mid and r_hi with block-bootstrap intervals (blocks of 8 members)"""
    base = "s%s_f0" % tag if f0 else "s%s" % tag
    kd = os.path.join(RUNS, "kappa_%s_n%s" % (base, NF0 if f0 else "2000"))
    k = kappa_result(os.path.join(kd, "kappa2.log"))
    if k is None:
        return None
    C = np.genfromtxt(os.path.join(kd, "escape_curve_m%s.csv" % tag), delimiter=",", names=True)
    thirds = [kappa_fit(C["t"], C["third%d" % i]) for i in (1, 2, 3)]
    klo, khi = min([k[1]] + thirds), max([k[2]] + thirds)
    L = spectrum(os.path.join(RUNS, "lyapunov_on_%s.txt" % base))
    r_lo, r_hi = abs(L[:, 2].mean()), abs((L[:, 1] + L[:, 2]).mean()); rmid = 0.5 * (r_lo + r_hi)
    nb = len(L) // 8; bl = [L[8 * i:8 * i + 8] for i in range(nb)]; bm, bh = [], []
    for _ in range(2000):
        pick = np.concatenate([bl[j] for j in rng.integers(0, nb, nb)])
        a3, a23 = abs(pick[:, 2].mean()), abs((pick[:, 1] + pick[:, 2]).mean())
        bm.append(0.5 * (a3 + a23)); bh.append(a23)
    hdr = open(os.path.join(RUNS, "lyapunov_on_%s.txt" % base)).readline()
    on = tuple(float(v) for v in re.search(r"mean \(T, S\) = \(([\d.]+), ([\d.]+)\)", hdr).groups())
    return dict(k=k[0], klo=klo, khi=khi, thirds=thirds, rmid=rmid, r_hi=r_hi, r_lo=r_lo,
                rmid_ci=(np.percentile(bm, 2.5), np.percentile(bm, 97.5)), rhi_ci=(np.percentile(bh, 2.5), np.percentile(bh, 97.5)), on=on)


def ratio(r, which):
    den, ci = (r["rmid"], r["rmid_ci"]) if which == "mid" else (r["r_hi"], r["rhi_ci"])
    lo, hi = r["klo"] / ci[1], r["khi"] / ci[0]
    cls = "INSIDE" if lo >= 0.8 and hi <= 1.25 else "ABOVE" if lo > 1.25 else "BELOW" if hi < 0.8 else "STRADDLING"
    return r["k"] / den, lo, hi, cls


def u0_roots(theta, sigma):
    c = [-MU ** 2, -MU * (1 / EPS_A + 2), theta * MU / EPS_A - sigma * MU - (1 / EPS_A + 1), theta / EPS_A - sigma * (1 / EPS_A + 1)]
    r = sorted(v.real for v in np.roots(c) if abs(v.imag) < 1e-10 and v.real > 0)
    return [(theta / (EPS_A * (1 / EPS_A + 1 + MU * q)), sigma / (1 + MU * q), q) for q in r]


say("CONTROL WITHOUT FEEDBACK (F1 = 0): VERDICT (rule committed in 28bed3a before any F1 = 0 run)")
say("")
say("Viability pre-check (not judged):")
for l in open(VLOG):
    if l.startswith("viability"):
        say("  " + l.strip())
say("Values near the fold used: %s and %s; F1 = 0 tracks of %s bisections" % (TAG1, TAG2, NF0))
if NF0 != "2000":
    for tag in ["0900", TAG1, TAG2]:
        new, old = (os.path.join(RUNS, "edge_s%s_f0_n%s.f32" % (tag, n)) for n in (NF0, "2000"))
        if os.path.exists(new) and os.path.exists(old):
            a, b = np.fromfile(new, dtype=np.float32).reshape(-1, 5), np.fromfile(old, dtype=np.float32).reshape(-1, 5)
            m = min(len(a), len(b))
            say("Determinism check %s: first %d rows of the new track equal the void track: %s" % (tag, m, bool(np.array_equal(a[:m], b[:m]))))
say("")
res = {}
for tag in ["0900", TAG1, TAG2]:
    res[(tag, 0)] = None if tag == "none" else rates(tag, True)
for tag in ["0900", "0920", "0923", "0926"]:
    res[(tag, 1)] = rates(tag, False)
say("F1    sigma0 | kappa-hat [interval] | r_mid [interval] r_hi | R = kappa/r_mid [interval] class | R_up = kappa/r_hi [interval] class")
cls = {}
for (tag, fb), r in sorted(res.items(), key=lambda kv: (-kv[0][1], kv[0][0])):
    if r is None:
        lab = "NOT VIABLE" if tag == "none" else "VOID"
        say("%.1f   %s | %s" % (0.1 * fb, tag, "not viable (value and fallback)" if tag == "none" else "edge track void or missing"))
        cls[(tag, fb)] = (lab, lab); continue
    R = ratio(r, "mid"); Ru = ratio(r, "up"); cls[(tag, fb)] = (R[3], Ru[3])
    say("%.1f   %s | %.3f [%.3f, %.3f] | %.3f [%.3f, %.3f] %.3f | %.2f [%.2f, %.2f] %s | %.2f [%.2f, %.2f] %s" % (
        0.1 * fb, tag, r["k"], r["klo"], r["khi"], r["rmid"], r["rmid_ci"][0], r["rmid_ci"][1], r["r_hi"], *R, *Ru))
say("")
near0 = [cls[(TAG1, 0)][0], cls[(TAG2, 0)][0]]
fb_above = all(cls[(t, 1)][0] == "ABOVE" for t in ("0920", "0923", "0926"))
control = cls[("0900", 0)][0] == "INSIDE"
if near0[0] == "INSIDE" and near0[1] == "INSIDE" and fb_above:
    v = "the asymmetry near the fold NEEDS THE FEEDBACK"
elif near0[0] == "ABOVE" and near0[1] == "ABOVE":
    v = "the asymmetry near the fold DOES NOT NEED THE FEEDBACK"
else:
    v = "INCONCLUSIVE (F1 = 0 near the fold: %s, %s; F1 = 0.1 at 0.920, 0.923, 0.926: %s)" % (
        near0[0], near0[1], ", ".join(cls[(t, 1)][0] for t in ("0920", "0923", "0926")))
say("Control at 0.900 with F1 = 0: %s -> %s" % (cls[("0900", 0)][0], "usable" if control else "NOT USABLE: the verdict below is reported as not usable"))
say("VERDICT (primary, R): %s" % v)
say("Classes that differ between R and R_up: " + (", ".join("%s F1=%.1f %s/%s" % (t, 0.1 * f, c[0], c[1]) for (t, f), c in sorted(cls.items()) if c[0] != c[1]) or "none"))
say("Secondary (R_up) classes, F1 = 0 near the fold: %s, %s; F1 = 0.1 at 0.920, 0.923, 0.926: %s" % (
    cls[(TAG1, 0)][1], cls[(TAG2, 0)][1], ", ".join(cls[(t, 1)][1] for t in ("0920", "0923", "0926"))))
say("")
say("Descriptive, F1 = 0: kappa-hat and r_mid against u0 of the averaged ocean at the means of the uncoupled atmosphere"
    " (<x> = 1.0151 at F = F0); positions of the on state and of the edge track (t >= 2.25) against the averaged ocean")
th = 1 + KT * (1.0151 - XBAR); ds = KS * (0.25 * (8.0 - 1.0151) - DBAR)
for tag in ["0900", TAG1, TAG2]:
    r = res[(tag, 0)]
    if r is None:
        say("  %s: not available" % tag); continue
    s0 = int(tag) / 1000; rt = u0_roots(th, s0 + ds)
    if len(rt) != 2:
        say("  %s: not available" % tag); continue
    u0 = MU * (rt[1][2] - rt[0][2])
    e = np.fromfile(os.path.join(RUNS, "edge_s%s_f0_n%s.f32" % (tag, NF0)), dtype=np.float32).reshape(-1, 5)[30000:].astype(float)
    say("  %s: u0 %.3f, kappa-hat %.3f, r_mid %.3f | on (%.4f, %.4f) vs (%.4f, %.4f) | edge track (%.4f, %.4f) vs saddle (%.4f, %.4f)" % (
        tag, u0, r["k"], r["rmid"], r["on"][0], r["on"][1], rt[1][0], rt[1][1], e[:, 3].mean(), e[:, 4].mean(), rt[0][0], rt[0][1]))
say("")
say("Notes (added after the verdict; no class or verdict changes)")
say("Matching by distance to the fold: the rule assumed recovery without feedback near u0; measured r_mid/u0 with F1 = 0: "
    + ", ".join("%s %.2f" % (t, res[(t, 0)]["rmid"] / MU / (u0_roots(th, int(t) / 1000 + ds)[1][2] - u0_roots(th, int(t) / 1000 + ds)[0][2]))
                for t in ["0900", TAG1, TAG2] if res[(t, 0)] is not None)
    + ". By measured recovery, F1 = 0 at %s lies between F1 = 0.1 at 0.923 and 0.926, and F1 = 0 at %s lies nearer the fold"
      " than any F1 = 0.1 value, without a counterpart." % (TAG1, TAG2))
for tag in ["0900", TAG1, TAG2]:
    r = res[(tag, 0)]
    if r is None:
        continue
    e = np.fromfile(os.path.join(RUNS, "edge_s%s_f0_n%s.f32" % (tag, NF0)), dtype=np.float32).reshape(-1, 5)[30000:].astype(float)
    c = 0.5 * (e[:, 3:5].max(0) + e[:, 3:5].min(0)); h = 0.5 * (e[:, 3:5].max(0) - e[:, 3:5].min(0))
    sd = [float(v) for v in re.search(r"std \(T, S\) = \(([\d.]+), ([\d.]+)\)", open(os.path.join(RUNS, "lyapunov_on_s%s_f0.txt" % tag)).readline()).groups()]
    gT, gS = (abs(r["on"][0] - c[0]) - h[0]) / sd[0], (abs(r["on"][1] - c[1]) - h[1]) / sd[1]
    near = min(gT, gS) < 2 and max(gT, gS) < 3
    say("Escape box full1 at %s (bounding box of the track after spin-up): half-widths T %.4f, S %.4f; gap from the on-attractor mean"
        " to the box edge %.1f sd in T, %.1f sd in S%s" % (tag, h[0], h[1], gT, gS,
        " -> part of the on attractor lies inside the box; re-entries count in N(t)/N0, so kappa-hat is likely biased low; the class"
        " is kept, the ratio is not quoted" if near else ""))
say("Not computed: the selected edge spectrum (descriptive item of the rule), left out to keep the batch at about one hour.")
open(OUT, "w").write("\n".join(lines) + "\n")
