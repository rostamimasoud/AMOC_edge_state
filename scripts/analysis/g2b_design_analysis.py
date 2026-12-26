"""Analysis of the G2-B design runs (scripts/g2b_design.jl output) on the skew product, 26 Nov 2026.
Usage: python3 -I g2b_design_analysis.py FILE [FILE ...]
Per condition (s, a, g) and depth file: window start i0 (median, range); for the sampled labels and the six combinations
(P or L fit; 0 = shift 0 with its bootstrap, M = mean of shifts 0..6 with its bootstrap, U = that mean with the union of the
shift intervals) the bias, the sd of the relative error and the coverage; for the noiseless shares the bias of shift 0,
shift 6 and the mean of shifts 0..6 (plain and lin), which is the systematic error without label noise.
"""
import sys, math, statistics as st

def parse(fn):
    out = []
    for line in open(fn):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("|"); h = parts[0].split()
        d = dict(s=int(h[0]), a=float(h[1]), g=float(h[2]), alpha=float(h[3]), npairs=int(h[4]), r=int(h[5]), i0=int(h[7]),
                 ok=int(h[8]), file=fn.split("/")[-1])
        if d["ok"]:
            for name, seg in (("P", parts[1]), ("L", parts[2])):
                f = seg.split(); vec = lambda t: [float(x) for x in t.split(",")]
                d[name] = dict(shifts=vec(f[0]), los=vec(f[1]), his=vec(f[2]), mean=float(f[3]), mlo=float(f[4]), mhi=float(f[5]))
            d["nP"] = [float(x) for x in parts[3].split()[0].split(",")]
            d["nL"] = [float(x) for x in parts[4].split()[0].split(",")]
        out.append(d)
    return out

rows = [d for fn in sys.argv[1:] for d in parse(fn)]
groups = {}
for d in rows:
    groups.setdefault((d["file"].startswith("d1_depth16"), d["s"], d["a"], d["g"], d["npairs"]), []).append(d)
print("depth16 (s,a) g alpha | i0 med[min,max] fail | labels: P0 PM PU L0 LM LU as bias/sd/cov | noiseless P: shift0 shift6 mean; L: shift0 shift6 mean")
for key in sorted(groups):
    g = groups[key]; dep, s, a, gg, npairs = key; alpha = g[0]["alpha"]
    ok = [d for d in g if d["ok"]]
    i0s = [d["i0"] for d in g if d["i0"] > 0]
    line = "%-5s (%2d,%.3f) g=%-4g a=%.4f | i0 %d [%d,%d] fail %d |" % ("16" if dep else "8", s, a, gg, alpha,
            st.median(i0s), min(i0s), max(i0s), len(g) - len(ok))
    for kind in ("P", "L"):
        for mode in ("0", "M", "U"):
            errs, cov = [], []
            for d in g:
                if not d["ok"]:
                    cov.append(0); continue
                e = d[kind]
                pt, lo, hi = {"0": (e["shifts"][0], e["los"][0], e["his"][0]), "M": (e["mean"], e["mlo"], e["mhi"]),
                              "U": (e["mean"], min(e["los"]), max(e["his"]))}[mode]
                errs.append((pt - alpha) / alpha); cov.append(1 if lo <= alpha <= hi else 0)
            line += " %s%s %+.1f/%.1f/%.1f" % (kind, mode, 100 * st.mean(errs), 100 * (st.stdev(errs) if len(errs) > 1 else 0), sum(cov) / len(cov))
    line += " |"
    for kind in ("nP", "nL"):
        v = [d[kind] for d in ok]
        b0 = st.mean((x[0] - alpha) / alpha for x in v); b6 = st.mean((x[6] - alpha) / alpha for x in v)
        bm = st.mean((sum(x) / len(x) - alpha) / alpha for x in v)
        line += " %s %+.1f %+.1f %+.1f" % (kind, 100 * b0, 100 * b6, 100 * bm)
    print(line)

# Noiseless profile: from the mean over replicates of the noiseless share f(eps_k), the relative error of the plain slope of a
# window of 9 grid points starting at k = 1, 2, ... (where the asymptotic range begins, independent of any start rule).
def nfcurve(d, line):
    parts = line.split("|")
    return [float(x) for x in parts[6].split()[0].split(",")]
prof = {}
for fn in sys.argv[1:]:
    for line in open(fn):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("|"); h = parts[0].split()
        if int(h[8]) != 1:
            continue
        key = (fn.split("/")[-1].startswith("d1_depth16"), int(h[0]), float(h[1]), float(h[2]), float(h[3]))
        prof.setdefault(key, []).append([float(x) for x in parts[6].split()[0].split(",")])
print("\nnoiseless plain-slope error (percent) of the 9-point window starting at k (k: error)")
for key in sorted(prof):
    dep, s, a, g, alpha = key
    v = prof[key]; K = len(v[0])
    f = [st.mean(r[k] for r in v) for k in range(K)]
    out = []
    for k0 in range(0, K - 8, 2):
        x = [math.log(2.0 ** -(k + 1)) for k in range(k0, k0 + 9)]; y = [math.log(f[k]) for k in range(k0, k0 + 9)]
        xm = sum(x) / 9; ym = sum(y) / 9
        sl = sum((xi - xm) * (yi - ym) for xi, yi in zip(x, y)) / sum((xi - xm) ** 2 for xi in x)
        out.append("%d:%+.0f" % (k0 + 1, 100 * (sl - alpha) / alpha))
    print("%-5s (%2d,%.3f) g=%-4g  " % ("16" if dep else "8", s, a, g) + " ".join(out))
