"""Descriptive variant of test E1 (26 Nov 2026, written after E1 failed as defined): the averaged ocean solved at the mean surface terms of
the on attractor (theta_eff, sigma_eff of Eq. effective), for both the on state and the saddle. The edge-track means of x and Delta are not
used, because the bisections of edge tracking place the atmosphere at midpoints of two atmospheric states, off its attractor.
Usage: python3 -I effective_forcing_descriptive.py RUNS_DIR ON_MEANS_CSV
"""
import sys, os, re, math, numpy as np

EPS_A, MU, EPS_F = 0.34, 7.5, 3e-4
THETA1, SIGMA1, XBAR, DBAR = 0.0195, 0.00934, 1.0147, 1.7463
runs, onm = sys.argv[1], sys.argv[2]
ON = {}
for l in open(onm):
    if l.startswith("sigma0"): continue
    s, mx, mD, mT, mS, mq = [float(v) for v in l.split(",")]
    ON["%04d" % round(1000 * s)] = (s, mx, mD, mT, mS)

def roots(theta, sigma):
    c = [-MU ** 2, -MU * (1 / EPS_A + 2), theta * MU / EPS_A - sigma * MU - (1 / EPS_A + 1), theta / EPS_A - sigma * (1 / EPS_A + 1)]
    return sorted(v.real for v in np.roots(c) if abs(v.imag) < 1e-12 and v.real > 0)

def ts(q, theta, sigma):
    return (theta / EPS_A) / (1 / EPS_A + 1 + MU * q), sigma / (1 + MU * q)

def fold(theta):
    lo, hi = 0.85, 1.0
    for _ in range(80):
        m = 0.5 * (lo + hi)
        (lo, hi) = (m, hi) if len(roots(theta, m)) == 2 else (lo, m)
    return lo

print("tag   theta_eff sigma_eff fold(theta_eff) | on: coupled (T,S) eff (T,S) | rate: recovery range  slowest eff | edge: coupled (T,S)  saddle eff (T,S) | kappa-hat  u_eff | dist coupled  dist eff")
for tag in sorted(ON):
    s0, mx, mD, mT, mS = ON[tag]
    th = 1.0 + THETA1 * (mx - XBAR) / math.sqrt(EPS_F); sg = s0 + SIGMA1 * (mD - DBAR) / math.sqrt(EPS_F)
    r = roots(th, sg)
    f = os.path.join(runs, "lyapunov_on_s%s.txt" % tag); k = os.path.join(runs, "kappa_s%s_n2000" % tag, "kappa2.log")
    e = os.path.join(runs, "edge_s%s_n2000.f32" % tag)
    if len(r) != 2 or not (os.path.exists(f) and os.path.exists(k) and os.path.exists(e)):
        print("%s  theta %.4f sigma %.4f fold %.4f  roots %d, data %s" % (tag, th, sg, fold(th), len(r), os.path.exists(f) and os.path.exists(k))); continue
    L = np.array([[float(v) for v in l.split()] for l in open(f) if not l.startswith("#")]); rec = (abs(L[:, 2].mean()), abs((L[:, 1] + L[:, 2]).mean()))
    kap = float(re.search(r"RESULT box=full1 kappa=([\d.]+)", open(k).read()).group(1))
    E = np.fromfile(e, dtype=np.float32).reshape(-1, 5).astype(float)[30000:]; eT, eS = E[:, 3].mean(), E[:, 4].mean()
    on_e = ts(r[1], th, sg); sa_e = ts(r[0], th, sg); u = MU * (r[1] - r[0])
    print("%s  %.4f    %.4f    %.4f          | (%.4f, %.4f) (%.4f, %.4f) | %.3f to %.3f  %.3f | (%.4f, %.4f) (%.4f, %.4f) | %.3f  %.3f | %.4f  %.4f" % (
        tag, th, sg, fold(th), mT, mS, *on_e, *rec, u, eT, eS, *sa_e, kap, u, math.dist((mT, mS), (eT, eS)), math.dist(on_e, sa_e)))
