"""Verdict of gate G2-A (code/results/decision_rule_g2_benchmarks_2026-11-25.txt, section 5), written before the verdict runs.
Usage: python3 -I g2_verdict_analysis.py FILE [FILE ...]   (outputs of scripts/g2_alpha_coverage.jl)
Prints: per combination, arm and alpha bin the pooled coverage C, b90 (90th percentile over maps of |bias|), the median
relative width, the verdict; then whether G2-A is met per combination and arm; then the per-map table.
"""
import sys, math

BINS = [(0.004, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 0.8)]
COMBOS = [("P0", 0, "0"), ("PM", 0, "M"), ("PU", 0, "U"), ("L0", 1, "0"), ("LM", 1, "M"), ("LU", 1, "U")]

def quantile(v, q):
    v = sorted(v)
    if not v:
        return float("nan")
    h = (len(v) - 1) * q; lo = math.floor(h); hi = math.ceil(h)
    return v[lo] + (v[hi] - v[lo]) * (h - lo)

def median(v):
    return quantile(v, 0.5)

def pick(fields, mode):
    pt0, lo0, hi0, mean, mlo, mhi, ulo, uhi = fields
    return {"0": (pt0, lo0, hi0), "M": (mean, mlo, mhi), "U": (mean, ulo, uhi)}[mode]

reps = {}   # (s, N, npairs) -> list of (alpha, ok, [plain fields], [lin fields])
for fn in sys.argv[1:]:
    for line in open(fn):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("|")
        h = parts[0].split()
        s, N, alpha, npairs, r, i0, ok = int(h[0]), int(h[1]), float(h[2]), int(h[3]), int(h[4]), int(h[5]), int(h[6])
        kinds = [[float(x) for x in p.split()] for p in parts[1:]] if ok else []
        reps.setdefault((s, N, npairs), []).append((alpha, ok and len(kinds) == 2, kinds))

def permap(key, combo):
    name, ki, mode = combo
    errs, cov, wid, nbad = [], [], [], 0
    for alpha, ok, kinds in reps[key]:
        if not ok:
            cov.append(0); nbad += 1; continue
        pt, lo, hi = pick(kinds[ki], mode)
        if math.isfinite(pt):
            errs.append((pt - alpha) / alpha)
        if math.isfinite(lo) and math.isfinite(hi):
            cov.append(1 if lo <= alpha <= hi else 0); wid.append((hi - lo) / alpha)
        else:
            cov.append(0); nbad += 1
    bias = sum(errs) / len(errs) if errs else float("nan")
    sd = (sum((e - bias) ** 2 for e in errs) / (len(errs) - 1)) ** 0.5 if len(errs) > 1 else float("nan")
    return dict(cov=cov, bias=bias, sd=sd, width=median(wid) if wid else float("nan"), nbad=nbad, alpha=reps[key][0][0])

arms = sorted({k[2] for k in reps}, reverse=True)
print("PRIMARY: pooled coverage C, b90 = 90th percentile of |bias| over the maps of the bin, median relative width, verdict")
met = {}
for arm in arms:
    for combo in COMBOS:
        line = "arm %-6d %s " % (arm, combo[0]); allok = True
        for b in BINS:
            keys = [k for k in reps if k[2] == arm and b[0] <= reps[k][0][0] < b[1]]
            if not keys:
                line += "| [%g,%g) none " % b; allok = False; continue
            pm = [permap(k, combo) for k in keys]
            C = sum(sum(p["cov"]) for p in pm) / sum(len(p["cov"]) for p in pm)
            absb = [abs(p["bias"]) for p in pm if math.isfinite(p["bias"])]
            b90 = quantile(absb, 0.9) if len(absb) == len(pm) else float("inf")
            w = median([p["width"] for p in pm if math.isfinite(p["width"])])
            v = "PASS" if (0.85 <= C <= 0.95 and b90 < 0.10) else ("CONS" if (C > 0.95 and b90 < 0.10) else "FAIL")
            allok &= v == "PASS"
            line += "| [%g,%g) n=%d C=%.3f b90=%.3f w=%.2f %s " % (b[0], b[1], len(keys), C, b90, w, v)
        met[(arm, combo[0])] = allok
        print(line)
print("\nG2-A met (all bins PASS; CONSERVATIVE bins need the author's word):")
for (arm, name), v in sorted(met.items()):
    print("  arm %d %s: %s" % (arm, name, "MET" if v else "not met"))
print("\nSECONDARY per map: coverage / bias / sd / width per combination (P0 PM PU L0 LM LU), failed replicates")
for key in sorted(reps, key=lambda k: (-k[2], reps[k][0][0])):
    out = "(%3d,%3d) %6d a=%.4f" % (key[0], key[1], key[2], reps[key][0][0])
    for combo in COMBOS:
        p = permap(key, combo)
        out += " | %s %.2f %+.3f %.3f %.2f" % (combo[0], sum(p["cov"]) / len(p["cov"]), p["bias"], p["sd"], p["width"])
    out += " | bad %d" % permap(key, COMBOS[0])["nbad"]
    print(out)
for arm in arms:
    for combo in COMBOS:
        keys = [k for k in reps if k[2] == arm]
        share = sum(1 for k in keys if sum(permap(k, combo)["cov"]) / len(reps[k]) >= 0.85) / len(keys)
        print("arm %d %s: share of maps with coverage >= 0.85: %.2f" % (arm, combo[0], share))
