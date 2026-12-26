"""Verdicts C1, C2, E1 and E2 of results/edge_vs_recovery_confirmation_2026-11-26.txt (written before the fresh results existed).
Usage: python3 -I confirmation_verdict.py RUNS_DIR ON_MEANS_CSV
RUNS_DIR holds kappa_s<tag>_n2000/kappa2.log, lyapunov_on_s<tag>.txt and edge_s<tag>_n2000.f32; ON_MEANS_CSV comes from
scripts/on_attractor_means.jl. Prints one table for the five seen and the five fresh forcing values and the verdicts (fresh values only).
"""
import sys, os, re, math, numpy as np

EPS_A, MU, THETA0, EPS_F = 0.34, 7.5, 1.0, 3e-4
THETA1, SIGMA1, XBAR, DBAR, SCALE = 0.0195, 0.00934, 1.0147, 1.7463, 5000.0
SEEN = ["0800", "0850", "0900", "0920", "0926"]; FRESH = ["0830", "0870", "0890", "0910", "0923"]
runs, onmeans = sys.argv[1], sys.argv[2]
ON = {}
for line in open(onmeans):
    if line.startswith("sigma0"): continue
    s, mx, mD, mT, mS, mq = [float(v) for v in line.split(",")]
    ON["%04d" % round(1000 * s)] = (mx, mD, mT, mS)

def kappa(tag):
    f = os.path.join(runs, "kappa_s%s_n2000" % tag, "kappa2.log")
    if not os.path.exists(f): return None
    txt = open(f).read()
    if "VOID" in txt: return "void"
    m = re.search(r"RESULT box=full1 kappa=([\d.]+) .*?block_lo=([\d.]+) block_hi=([\d.]+)", txt)
    return tuple(float(v) for v in m.groups()) if m else None

def recovery(tag):
    f = os.path.join(runs, "lyapunov_on_s%s.txt" % tag)
    if not os.path.exists(f): return None
    L = np.array([[float(v) for v in l.split()] for l in open(f) if not l.startswith("#")])
    return abs(L[:, 2].mean()), abs((L[:, 1] + L[:, 2]).mean())

def jac(T, S):
    s = np.sign(T - S)
    return (-1 / EPS_A - 1 - MU * s * (2 * T - S), MU * s * T, -MU * s * S, -1 - MU * s * (T - 2 * S))

def eig(T, S):
    a, b, c, d = jac(T, S); tr = a + d; det = a * d - b * c; disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    return tr / 2 + disc, tr / 2 - disc

def edge(tag):
    f = os.path.join(runs, "edge_s%s_n2000.f32" % tag)
    if not os.path.exists(f): return None
    E = np.fromfile(f, dtype=np.float32).reshape(-1, 5).astype(float)[30000:]
    lmax, _ = eig(E[:, 3], E[:, 4])
    x = SCALE * E[:, 0]; D = SCALE ** 2 * (E[:, 1] ** 2 + E[:, 2] ** 2)
    return lmax.mean(), x.mean(), D.mean(), E[:, 3].mean(), E[:, 4].mean()

def averaged_roots(theta, sigma):
    """roots of the cubic of the averaged ocean with surface terms theta, sigma (q > 0 region)"""
    c = [-MU ** 2, -MU * (1 / EPS_A + 2), theta * MU / EPS_A - sigma * MU - (1 / EPS_A + 1), theta / EPS_A - sigma * (1 / EPS_A + 1)]
    r = sorted(v.real for v in np.roots(c) if abs(v.imag) < 1e-12 and v.real > 0)
    return r

def ts(q, theta, sigma):
    return (theta / EPS_A) / (1 / EPS_A + 1 + MU * q), sigma / (1 + MU * q)

rows = {}
print("tag    kappa-hat [block]        recovery range     R              lmax edge  kappa/lmax  lmin on  lmin/mid | E1: on rate eff  dist eff  dist coupled  u_eff(edge)")
for tag in SEEN + FRESH:
    s0 = int(tag) / 1000; k = kappa(tag); r = recovery(tag); e = edge(tag)
    if k is None or r is None or e is None or tag not in ON or k == "void":
        print("%s  incomplete (kappa %s, recovery %s, edge %s, on means %s)" % (tag, k is not None, r is not None, e is not None, tag in ON)); continue
    R = (k[0] / r[1], k[0] / r[0]); mx, mD, mT, mS = ON[tag]
    lmin_on = abs(eig(mT, mS)[0]); mid = 0.5 * (r[0] + r[1])   # slowest decay: the larger of the two negative eigenvalues
    th_on = THETA0 + THETA1 * (mx - XBAR) / math.sqrt(EPS_F); sg_on = s0 + SIGMA1 * (mD - DBAR) / math.sqrt(EPS_F)
    th_e = THETA0 + THETA1 * (e[1] - XBAR) / math.sqrt(EPS_F); sg_e = s0 + SIGMA1 * (e[2] - DBAR) / math.sqrt(EPS_F)
    ron = averaged_roots(th_on, sg_on); re_ = averaged_roots(th_e, sg_e)
    if len(ron) == 2 and len(re_) == 2:
        on_eff = ts(ron[1], th_on, sg_on); sa_eff = ts(re_[0], th_e, sg_e)
        rate_on_eff = MU * (ron[1] - ron[0]); u_e = MU * (re_[1] - re_[0])
        d_eff = math.dist(on_eff, sa_eff)
    else:
        rate_on_eff = u_e = d_eff = float("nan")
    d_coup = math.dist((mT, mS), (e[3], e[4]))
    rows[tag] = dict(k=k, r=r, R=R, kl=k[0] / e[0], lo=lmin_on / mid, rate_on_eff=rate_on_eff, d_eff=d_eff, d_coup=d_coup)
    print("%s  %.3f [%.3f, %.3f]   %.3f to %.3f     [%.2f, %.2f]   %.3f      %.2f        %.3f    %.2f     | %.3f           %.4f    %.4f        %.3f   (theta_on %.4f sigma_on %.4f; theta_e %.4f sigma_e %.4f)" % (
        tag, *k, *r, *R, e[0], k[0] / e[0], lmin_on, lmin_on / mid, rate_on_eff, d_eff, d_coup, u_e, th_on, sg_on, th_e, sg_e))

def ok(tags):
    return all(t in rows for t in tags)
print("\nVERDICTS (fresh values only)")
c1t = ["0830", "0870", "0890"]
if ok(c1t):
    c1 = all(0.80 <= rows[t]["R"][0] and rows[t]["R"][1] <= 1.25 for t in c1t)
    print("C1:", "HOLDS" if c1 else "FAILS", "; ".join("%s R [%.2f, %.2f]" % (t, *rows[t]["R"]) for t in c1t))
else:
    print("C1: incomplete")
if ok(["0923"]):
    print("C2:", "HOLDS" if rows["0923"]["R"][0] > 1.25 else "FAILS", "0923 R [%.2f, %.2f]; 0910 R [%.2f, %.2f] (reported)" % (
        *rows["0923"]["R"], *(rows["0910"]["R"] if "0910" in rows else (float("nan"),) * 2)))
else:
    print("C2: incomplete")
e1t = ["0920", "0926"]
if ok(e1t):
    res = []
    for t in e1t:
        r = rows[t]; a = 0.8 * r["r"][0] <= r["rate_on_eff"] <= 1.2 * r["r"][1]; b = abs(r["d_eff"] / r["d_coup"] - 1) <= 0.2
        res.append(a and b)
        print("E1 %s: on rate eff %.3f against [%.3f, %.3f] -> %s; distance eff %.4f against coupled %.4f -> %s" % (
            t, r["rate_on_eff"], 0.8 * r["r"][0], 1.2 * r["r"][1], a, r["d_eff"], r["d_coup"], b))
    print("E1:", "HOLDS" if all(res) else "FAILS")
else:
    print("E1: incomplete")
if ok(FRESH):
    e2 = all(0.80 <= rows[t]["kl"] <= 1.25 and 0.80 <= rows[t]["lo"] <= 1.25 for t in FRESH)
    print("E2:", "HOLDS" if e2 else "FAILS", "; ".join("%s kappa/lmax %.2f, lmin/mid %.2f" % (t, rows[t]["kl"], rows[t]["lo"]) for t in FRESH))
else:
    print("E2: incomplete")
