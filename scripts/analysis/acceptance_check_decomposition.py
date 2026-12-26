"""Decomposition of the errors of the stationarity check (acceptance_check_scoring.py, tau = 0.1) on the B2 design curves,
26 Nov 2026. For every accepted label block: the noiseless estimate at the same block start (systematic part) and the label
estimate minus it (noise part); per condition the level of f in the block, the absolute sd of the block estimate over the
replicates and of the noise part, and the mean signed relative error. B1 for comparison: the absolute sd of the block estimate
over simulated binomial replicates of 1e5 pairs at the first accepted block of the noiseless curve.
Usage: python3 -I acceptance_check_decomposition.py B2_DESIGN_DIR B1_DIAGNOSIS_DIR
"""
import sys, os, glob, math, random, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acceptance_check_scoring import scan, slope, W, S, plateau_start

def block_est(f, b1):
    b = b1 - 1
    lx = [math.log(2.0 ** -(k + 1)) for k in range(len(f))]
    sh = [slope(lx[b + j:b + j + W], [math.log(v) for v in f[b + j:b + j + W]]) for j in range(S + 1)]
    return sum(sh) / len(sh)

tau = 0.1
print("B2 (tau = 0.1): per condition: accepted share; mean f in the accepted blocks; signed rel. error mean; abs sd of the accepted")
print("    label estimate over replicates; systematic part (noiseless at the same block) mean rel. error; noise part (label - noiseless) abs sd")
groups = {}
for fn in sorted(glob.glob(os.path.join(sys.argv[1], "d[0-9]*.txt"))):
    dep = os.path.basename(fn).startswith("d1_depth16")
    for line in open(fn):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("|"); h = parts[0].split()
        if int(h[8]) != 1:
            continue
        key = ("16" if dep else "8", int(h[0]), float(h[1]), float(h[2]), float(h[3]))
        groups.setdefault(key, []).append(([float(x) for x in parts[5].split()[0].split(",")], [float(x) for x in parts[6].split()[0].split(",")]))
for key in sorted(groups, key=lambda k: k[4]):
    dep, s, a, g, alpha = key
    rows = []
    for fl, fz in groups[key]:
        e, b = scan(fl, 1e5, tau)
        if e is None:
            continue
        ez = block_est(fz, b)
        fl_mean = sum(fl[b - 1:b - 1 + W + S]) / (W + S)
        rows.append((e, ez, fl_mean))
    if not rows:
        print("  d%s (%2d,%.3f) g=%-4g a=%.4f  none accepted" % (dep, s, a, g, alpha)); continue
    e = [r[0] for r in rows]; ez = [r[1] for r in rows]
    print("  d%s (%2d,%.3f) g=%-4g a=%.4f acc %.1f | f %.3f | signed %+6.1f%% | abs sd %.4f | systematic %+6.1f%% | noise abs sd %.4f" % (
        dep, s, a, g, alpha, len(rows) / len(groups[key]), st.mean(r[2] for r in rows), 100 * (st.mean(e) - alpha) / alpha,
        st.stdev(e) if len(e) > 1 else float("nan"), 100 * (st.mean(ez) - alpha) / alpha,
        st.stdev([x - y for x, y in zip(e, ez)]) if len(e) > 1 else float("nan")))

print("\nB1 (binomial noise of 1e5 pairs, 40 replicates): block of the first accepted noiseless block; mean f there; abs sd of the block estimate")
rng = random.Random(27)
for fn in sorted(glob.glob(os.path.join(sys.argv[2], "fcurve_*.txt"))):
    if fn.endswith("d250.txt"):
        continue
    curves = {}
    for line in open(fn):
        if line.startswith("#") or not line.strip():
            continue
        s_, N, k, eps, n, nu, f = line.split()
        curves.setdefault((int(s_), int(N)), []).append((int(k), float(f)))
    for (s_, N), r in sorted(curves.items()):
        r.sort(); f0 = [f for k, f in r]; alpha = 1 - math.log(N) / math.log(s_)
        e0, b = scan(f0, 4e6, tau)
        if e0 is None:
            print("  (%3d,%3d) a=%.4f  no accepted block on the curve" % (s_, N, alpha)); continue
        ests = []
        for _ in range(40):
            fs = [max(rng.gauss(f, math.sqrt(f * (1 - f) / 1e5)), 1e-7) for f in f0]
            ests.append(block_est(fs, b))
        print("  (%3d,%3d) a=%.4f block %2d | f %.3f | abs sd %.4f | rel sd %5.1f%%" % (s_, N, alpha, b, sum(f0[b - 1:b - 1 + W + S]) / (W + S),
              st.stdev(ests), 100 * st.stdev(ests) / alpha))
