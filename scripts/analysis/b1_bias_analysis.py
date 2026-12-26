"""Analysis of the f(eps) curves of the escape map (B1 bias diagnosis, 25 Nov 2026).
Usage: python3 -I b1_bias_analysis.py DIR   (reads DIR/fcurve_*.txt, prints tables)
For each map: exact alpha; local slopes over one log-period (ln s) of the size; and the slope of ln f against ln eps for
  W0  the window of the first calibration (eps = 2^-3 .. 2^-11),
  W1  the same number of points shifted below the saturation scale (first k with 2^-k < 1/s, then 8 more),
  W2  W1 shifted down by a further 8 octaves (where the grid reaches),
  M   the model f = A eps^alpha + B eps fitted on W0 (alpha by grid search, A and B by weighted linear least squares).
"""
import sys, glob, math, os
import numpy as np

def read(d):
    data = {}
    for fn in sorted(glob.glob(os.path.join(d, "fcurve_*.txt"))):
        tag = os.path.basename(fn)[7:-4]
        for line in open(fn):
            if line.startswith("#") or not line.strip():
                continue
            s, N, k, eps, n, nu, f = line.split()
            key = (int(s), int(N), tag)
            data.setdefault(key, []).append((int(k), float(eps), int(n), int(nu), float(f)))
    return data

def slope(x, y):
    x = np.asarray(x); y = np.asarray(y)
    xm = x.mean(); return float(((x - xm) * (y - y.mean())).sum() / ((x - xm) ** 2).sum())

def window(rows, ks):
    sel = [r for r in rows if r[0] in ks and r[3] > 0]
    if len(sel) < len(ks):
        return None
    return slope([math.log(r[1]) for r in sel], [math.log(r[4]) for r in sel])

def model_fit(rows, ks):
    sel = [r for r in rows if r[0] in ks and r[3] > 0]
    e = np.array([r[1] for r in sel]); f = np.array([r[4] for r in sel])
    best = None
    for a in np.linspace(0.001, 1.0, 4000):
        X = np.column_stack([e ** a, e]) / f[:, None]
        coef, res, *_ = np.linalg.lstsq(X, np.ones_like(f), rcond=None)
        r = float(((X @ coef - 1) ** 2).sum())
        if best is None or r < best[0]:
            best = (r, a, coef)
    return best[1], best[2]

def main(d):
    data = read(d)
    print("map        tag    alpha    W0(2^-3..-11)  W1 (k range)        W2 (k range)        model A e^a + B e on W0 (B/A)")
    for (s, N, tag), rows in sorted(data.items()):
        rows.sort()
        alpha = 1 - math.log(N) / math.log(s)
        w0 = window(rows, range(3, 12))
        k1 = next(k for k in range(1, 60) if 2.0 ** -k < 1 / s)
        w1 = window(rows, range(k1, k1 + 9)); w2 = window(rows, range(k1 + 8, k1 + 17))
        am, coef = model_fit(rows, range(3, 12))
        fmt = lambda v: "   n/a  " if v is None else "%+7.1f%%" % (100 * (v - alpha) / alpha)
        print("(%3d,%3d) %6s %8.4f  %s       %s (%2d..%2d)   %s (%2d..%2d)   %+7.1f%% (%.2f)"
              % (s, N, tag, alpha, fmt(w0), fmt(w1), k1, k1 + 8, fmt(w2), k1 + 8, k1 + 16,
                 100 * (am - alpha) / alpha, coef[1] / coef[0]))
    print("\nlocal slope over [eps, s*eps] (one log-period; for s not a power of 2 the floor(log2 s) octaves inside it), relative error, by the k of eps")
    for (s, N, tag), rows in sorted(data.items()):
        rows.sort(); alpha = 1 - math.log(N) / math.log(s)
        ks = [r[0] for r in rows]; out = []
        for r in rows:
            lo = math.log(r[1]); sel = [q for q in rows if lo <= math.log(q[1]) <= lo + math.log(s) + 1e-9 and q[3] > 20]
            if len(sel) >= 3 and sel[0][0] == r[0] - (len(sel) - 1) and len(sel) - 1 >= math.floor(math.log2(s) + 1e-9):
                out.append("%d:%+.0f" % (r[0], 100 * (slope([math.log(q[1]) for q in sel], [math.log(q[4]) for q in sel]) - alpha) / alpha))
        print("(%3d,%3d) %6s  " % (s, N, tag) + " ".join(out))
    print("\nf at selected k (k: f)")
    for (s, N, tag), rows in sorted(data.items()):
        rows.sort()
        print("(%3d,%3d) %6s  " % (s, N, tag) + " ".join("%d:%.4g" % (r[0], r[4]) for r in rows if r[0] in (1, 2, 3, 4, 5, 7, 9, 11, 14, 17, 20, 23, 26)))

if __name__ == "__main__":
    main(sys.argv[1])
