"""Shift 6 alone against the mean over shifts 0..6 (design runs of G2, scripts/g2_alpha_design.jl output), 25 Nov 2026.
Checks whether the mean over shifts removes the bias by averaging or only by moving the window to smaller eps.
Usage: python3 -I g2_shift_confound.py FILE [FILE ...]   prints per map, pairs and fit: bias of shift 0, shift 3, shift 6, mean 0..6.
"""
import sys, statistics as st
g = {}
for fn in sys.argv[1:]:
    for line in open(fn):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if p[7] != "1":
            continue
        a = float(p[2]); pts = [float(x) for x in p[9].split(",")]
        g.setdefault((int(p[0]), int(p[1]), int(p[3]), p[8]), []).append([(x - a) / a for x in pts] + [(sum(pts) / len(pts) - a) / a])
print("map        pairs  fit    bias shift0  shift3  shift6  mean0..6   sd shift6  sd mean")
for k in sorted(g, key=lambda k: (k[2], k[0], k[1], k[3]), reverse=True):
    v = g[k]
    b = [st.mean(r[i] for r in v) for i in (0, 3, 6, 7)]
    print("(%3d,%3d) %6d %-5s %+7.1f%% %+7.1f%% %+7.1f%% %+7.1f%%   %6.1f%%   %6.1f%%" % (k[0], k[1], k[2], k[3], *[100 * x for x in b],
          100 * st.pstdev([r[6] for r in v]), 100 * st.pstdev([r[7] for r in v])))
