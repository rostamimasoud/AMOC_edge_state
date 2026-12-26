"""Per-bin summary of the combination PU of gate G2-A (bias range over maps, median and largest sd of the relative error,
median relative width), from the per-map table printed by g2_verdict_analysis.py.
Usage: python3 -I g2_pu_summary.py VERDICT_OUTPUT
"""
import re, sys, statistics as st
rows = [l for l in open(sys.argv[1]) if l.startswith("(")]
bins = [(0.004, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 0.8)]
for arm in ("100000", "10000"):
    for b in bins:
        pu = []
        for l in rows:
            parts = l.split("|")
            m = re.match(r"\(\s*(\d+),\s*(\d+)\)\s+(\d+)\s+a=([\d.]+)", parts[0])
            if not m or m.group(3) != arm or not (b[0] <= float(m.group(4)) < b[1]):
                continue
            for p in parts[1:7]:
                f = p.split()
                if f[0] == "PU":
                    pu.append((float(f[1]), float(f[2]), float(f[3]), float(f[4])))
        print("arm %-6s [%g,%g) PU: bias %+.3f .. %+.3f, sd median %.3f max %.3f, width median %.2f"
              % (arm, b[0], b[1], min(x[1] for x in pu), max(x[1] for x in pu), st.median(x[2] for x in pu),
                 max(x[2] for x in pu), st.median(x[3] for x in pu)))
