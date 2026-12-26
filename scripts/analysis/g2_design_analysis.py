"""Analysis of the G2 design runs (scripts/g2_alpha_design.jl output), 25 Nov 2026.
Usage: python3 -I g2_design_analysis.py FILE [FILE ...]
Per map, number of pairs and fit kind: window start i0 (median, range, relative to ceil(log2 s)); then for the number of
shifts S' = 0, 3, 6 and two point estimates (shift 0, mean over shifts 0..S'):
  bias (mean relative error), sd of the relative error, coverage of the union interval of shifts 0..S', median relative width.
"""
import sys, math, statistics as st

rows = []
for fn in sys.argv[1:]:
    for line in open(fn):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        s, N, alpha, npairs, r, K, i0, ok = int(p[0]), int(p[1]), float(p[2]), int(p[3]), int(p[4]), int(p[5]), int(p[6]), int(p[7])
        if not ok:
            rows.append(dict(s=s, N=N, alpha=alpha, npairs=npairs, r=r, i0=i0, ok=0, kind="plain"))
            rows.append(dict(s=s, N=N, alpha=alpha, npairs=npairs, r=r, i0=i0, ok=0, kind="lin"))
            continue
        f = lambda t: [float(x) for x in t.split(",")]
        rows.append(dict(s=s, N=N, alpha=alpha, npairs=npairs, r=r, i0=i0, ok=1, kind=p[8], pts=f(p[9]), los=f(p[10]), his=f(p[11])))

groups = {}
for d in rows:
    groups.setdefault((d["s"], d["N"], d["npairs"], d["kind"]), []).append(d)

print("map       npairs kind  alpha    i0-ceil(log2 s) med[min,max] fail | S'=0: bias sd cov width | S'=3 shift0: bias cov width; mean-of-shifts: bias sd | S'=6 shift0: cov width; mean: bias sd cov")
for key in sorted(groups, key=lambda k: (k[2], -k[0] + 0 * k[1], k[1], k[3])):
    g = groups[key]; s, N, npairs, kind = key; alpha = g[0]["alpha"]
    c = math.ceil(math.log2(s))
    okg = [d for d in g if d["ok"]]
    nf = len(g) - len(okg)
    di = [d["i0"] - c for d in g if d["i0"] > 0]
    out = "(%3d,%3d) %6d %-5s %.4f  %+d [%+d,%+d] %2d |" % (s, N, npairs, kind, alpha, st.median(di) if di else 99, min(di) if di else 99, max(di) if di else 99, nf)
    def stats(S, mean_pt):
        errs, cov, wid = [], [], []
        for d in g:
            if not d["ok"]:
                cov.append(0); continue
            pts = d["pts"][:S + 1]; lo = min(d["los"][:S + 1]); hi = max(d["his"][:S + 1])
            pt = sum(pts) / len(pts) if mean_pt else pts[0]
            if any(math.isnan(x) for x in d["los"][:S + 1] + d["his"][:S + 1]) or math.isnan(pt):
                cov.append(0); continue
            errs.append((pt - alpha) / alpha); cov.append(1 if lo <= alpha <= hi else 0); wid.append((hi - lo) / alpha)
        b = st.mean(errs) if errs else float("nan"); sd = st.pstdev(errs) if len(errs) > 1 else float("nan")
        return b, sd, sum(cov) / len(cov), (st.median(wid) if wid else float("nan"))
    b0, sd0, c0, w0 = stats(0, False)
    b3, sd3, c3, w3 = stats(3, False); m3, msd3, mc3, _ = stats(3, True)
    b6, sd6, c6, w6 = stats(6, False); m6, msd6, mc6, _ = stats(6, True)
    out += " %+6.1f%% %4.1f%% %.2f %.2f | %+6.1f%% %.2f %.2f; %+6.1f%% %4.1f%% | %.2f %.2f; %+6.1f%% %4.1f%% %.2f" % (
        100 * b0, 100 * sd0, c0, w0, 100 * b3, c3, w3, 100 * m3, 100 * msd3, c6, w6, 100 * m6, 100 * msd6, mc6)
    print(out)
