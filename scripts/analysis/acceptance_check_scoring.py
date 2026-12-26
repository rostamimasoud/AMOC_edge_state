"""Offline scoring of a stationarity check for the sampled uncertainty exponent (26 Nov 2026; design stage, no new runs).
Usage: python3 -I acceptance_check_scoring.py B2_DESIGN_DIR B1_DIAGNOSIS_DIR

Check: after the plateau cut of src/alpha_estimators.jl (first grid point after the maximum of f-hat from which every later
f-hat lies more than three binomial standard errors below it), scan blocks of 15 grid points from the top of the grid downward.
In a block the plain slopes of the 7 windows of 9 points (shifts 0..6) give the estimate (their mean) and the trend
T = mean(shifts 4..6) - mean(shifts 0..2). The first block with |T| <= tau |estimate| is accepted; if none is, the result is
"not resolvable". Scored per condition: share of curves accepted, median and largest relative error of the accepted estimates,
share of false accepts (relative error above 0.1 and above 0.3), median start of the accepted block.

B2: the sampled label curves of scripts/g2b_design.jl (10 replicates per condition, 1e5 pairs per eps); also the noiseless curves.
B1: the f(eps) curves of scripts/b1_fcurve.jl (4e6 or 1e6 pairs per eps) with simulated binomial noise of 1e5 pairs per eps
    (40 synthetic replicates per map, seed 26; band-to-band noise is not simulated, so B1 is scored with less noise than real).
"""
import sys, os, glob, math, random, statistics as st

W, S = 9, 6

def slope(x, y):
    xm = sum(x) / len(x); ym = sum(y) / len(y)
    return sum((a - xm) * (b - ym) for a, b in zip(x, y)) / sum((a - xm) ** 2 for a in x)

def plateau_start(f, n):
    imax = max(range(len(f)), key=lambda i: f[i]); fm = f[imax]
    se = math.sqrt(max(fm * (1 - fm), 1e-12) / n)
    for i in range(imax + 1, len(f)):
        if all(f[j] < fm - 3 * se for j in range(i, len(f))):
            return i
    return None

def scan(f, n, tau):
    """f[k] for eps = 2^-(k+1), k = 0..K-1. Returns (estimate, block start k+1) or (None, None)."""
    K = len(f); i0 = plateau_start(f, n)
    if i0 is None:
        return None, None
    lx = [math.log(2.0 ** -(k + 1)) for k in range(K)]
    for b in range(i0, K - (W + S - 1)):
        if any(f[k] <= 0 for k in range(b, b + W + S - 1)):
            return None, None
        sh = [slope(lx[b + j:b + j + W], [math.log(v) for v in f[b + j:b + j + W]]) for j in range(S + 1)]
        est = sum(sh) / len(sh); T = sum(sh[4:]) / 3 - sum(sh[:3]) / 3
        if est > 0 and abs(T) <= tau * abs(est):
            return est, b + 1
    return None, None

def summarize(label, alpha, results):
    acc = [(e, b) for e, b in results if e is not None]
    errs = [(e - alpha) / alpha for e, b in acc]
    share = len(acc) / len(results)
    if errs:
        return "%-26s a=%.4f acc %.2f | med|err| %5.1f%% max|err| %6.1f%% | false>10%% %.2f >30%% %.2f | start k %s" % (
            label, alpha, share, 100 * st.median(abs(x) for x in errs), 100 * max(abs(x) for x in errs),
            sum(abs(x) > 0.1 for x in errs) / len(results), sum(abs(x) > 0.3 for x in errs) / len(results),
            st.median(b for e, b in acc))
    return "%-26s a=%.4f acc 0.00 | not resolvable in every curve" % (label, alpha)

def b2(dirn, tau):
    groups = {}
    for fn in sorted(glob.glob(os.path.join(dirn, "d[0-9]*.txt"))):
        dep = os.path.basename(fn).startswith("d1_depth16")
        for line in open(fn):
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split("|"); h = parts[0].split()
            if int(h[8]) != 1:
                continue
            key = ("16" if dep else "8", int(h[0]), float(h[1]), float(h[2]), float(h[3]))
            fl = [float(x) for x in parts[5].split()[0].split(",")]
            fn_ = [float(x) for x in parts[6].split()[0].split(",")]
            groups.setdefault(key, []).append((fl, fn_))
    for key in sorted(groups):
        dep, s, a, g, alpha = key
        lab = [scan(fl, 1e5, tau) for fl, fn_ in groups[key]]
        nz = [scan(fn_, 1e5, tau) for fl, fn_ in groups[key]]
        print("  " + summarize("B2 d%s (%d,%.3f) g=%g" % (dep, s, a, g), alpha, lab) + "   [noiseless: " +
              summarize("", alpha, nz).split("|", 1)[1].strip() + "]")

def b1(dirn, tau, infl):
    rng = random.Random(26)
    curves = {}
    for fn in sorted(glob.glob(os.path.join(dirn, "fcurve_*.txt"))):
        tag = os.path.basename(fn)[7:-4]
        if tag == "d250":
            continue
        for line in open(fn):
            if line.startswith("#") or not line.strip():
                continue
            s, N, k, eps, n, nu, f = line.split()
            curves.setdefault((int(s), int(N)), []).append((int(k), float(f)))
    for (s, N), rows in sorted(curves.items()):
        rows.sort(); alpha = 1 - math.log(N) / math.log(s)
        f0 = [f for k, f in rows]
        res = []
        for _ in range(40):
            fs = [max(rng.gauss(f, infl * math.sqrt(f * (1 - f) / 1e5)), 1e-7) for f in f0]
            res.append(scan(fs, 1e5, tau))
        print("  " + summarize("B1 (%d,%d) K=%d" % (s, N, len(f0)), alpha, res))

if __name__ == "__main__":
    for tau in (0.1, 0.2):
        print("tau = %.1f" % tau)
        b2(sys.argv[1], tau)
        b1(sys.argv[2], tau, 1.0)
