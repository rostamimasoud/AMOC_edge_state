"""Hold-out maps of gate G2-A (25 Nov 2026): escape maps (s, N) with 3 <= s <= 160, 2 <= N < s, s - N even, s not a power
of 2 (its log-period is a whole number of octaves), not in the design set; stratified in alpha = 1 - ln N / ln s over five
bins, 16 maps per bin drawn without replacement with weight 1/(s n_s), n_s the number of maps of that s in the bin (log-uniform in s;
Efraimidis-Spirakis keys u^(1/weight)), with
random.Random(20261125). Prints one line per map: s N alpha bin.
Usage: python3 -I g2_holdout_maps.py
"""
import math, random

design = {(4, 2), (6, 4), (10, 2), (10, 4), (10, 6), (10, 8), (20, 18), (50, 48), (100, 98), (300, 298)}
bins = [(0.004, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 0.8)]
pool = {b: [] for b in bins}
for s in range(3, 161):
    if s & (s - 1) == 0:
        continue
    for N in range(2, s):
        if (s - N) % 2 or (s, N) in design:
            continue
        a = 1 - math.log(N) / math.log(s)
        for b in bins:
            if b[0] <= a < b[1]:
                pool[b].append((s, N, a))
rng = random.Random(20261125)
for b in bins:
    ns = {}
    for m in pool[b]:
        ns[m[0]] = ns.get(m[0], 0) + 1
    keyed = sorted(pool[b], key=lambda m: rng.random() ** (m[0] * ns[m[0]]), reverse=True)
    pick = sorted(keyed[:16])
    for s, N, a in pick:
        print("%d %d %.6f [%g,%g) pool %d" % (s, N, a, b[0], b[1], len(pool[b])))
