"""Figure 3: limits of the sampled uncertainty exponent, from stored results only.
Usage: python3 -I exponent_figure.py ANALYSIS_DIR OUT_PDF
a  escape map B1: local exponent of the share of uncertain pairs, relative to the exact alpha, against the perturbation size
b  gate G2-A on 80 hold-out escape maps: pooled coverage and b90 of the bias per bin of alpha, window at shift 0 (P0) against the shift mean
   with the union interval (PU), 1e5 pairs per size
c  skew product B2: error of the noiseless window slope against the start of the window, for the three slow weights g (map s = 3, a = 1.1)
d  model M1: expected alpha = kappa / lambda_1 over the grid of forcing and timescale ratio (kappa-hat held flat in eps_f)
"""
import os, re, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
style.setup()
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

A, out = sys.argv[1], sys.argv[2]
fig = plt.figure(figsize=(style.WIDE, 70 * style.MM))
gs = fig.add_gridspec(1, 4, wspace=0.66, left=0.085, right=0.905, top=0.9, bottom=0.23)
axa, axb, axc, axd = [fig.add_subplot(gs[0, i]) for i in range(4)]

# a: local exponent over one log-period of the map (least squares over the octaves inside [eps, s eps])
cols = {(4, 2): "#1b1b1b", (10, 8): "#616161", (50, 48): "#999999"}
for fn in ("fcurve_a.txt", "fcurve_b.txt", "fcurve_d2000.txt"):
    rows = {}
    for line in open(os.path.join(A, "b1_bias_2026-11-25", fn)):
        if line.startswith("#"): continue
        s, N, k, eps, n, nu, f = line.split()
        rows.setdefault((int(s), int(N)), []).append((int(k), float(eps), float(f)))
    for key, r in rows.items():
        if key not in cols: continue
        r.sort(); e = np.array([x[1] for x in r]); f = np.array([x[2] for x in r])
        alpha = 1 - math.log(key[1]) / math.log(key[0]); w = max(2, int(round(math.log2(key[0]))))
        loc = [np.polyfit(np.log(e[i:i + w + 1]), np.log(f[i:i + w + 1]), 1)[0] for i in range(len(e) - w)]
        em = [math.sqrt(e[i] * e[i + w]) for i in range(len(e) - w)]
        lab_a = "%.1g" % alpha
        axa.plot(em, np.array(loc) / alpha, "-", color=cols[key], lw=1.3)
        axa.text(0.05, {0.5: 0.24, 0.1: 0.14, 0.01: 0.04}[float(lab_a)], r"$\alpha$ = " + lab_a, transform=axa.transAxes, fontsize=6.5, color=cols[key], ha="left")
axa.axhline(1, color="0.5", lw=0.5); axa.set_xscale("log"); axa.set_xlim(2e-7, 0.5); axa.set_ylim(-0.5, 1.6)
style.pow10_labels(axa, "x", [-6, -4, -2])
axa.set_xlabel(r"Perturbation size $\varepsilon$", labelpad=8); axa.set_ylabel(r"Local slope / $\alpha$")
style.panel_label(axa, "a", x=-0.42)

# b: G2-A pooled coverage and b90 per bin, P0 against PU, 1e5 pairs
txt = open(os.path.join(A, "g2_b1_2026-11-25", "verdict_output.txt")).read()
bins = ["[0.004,0.01)", "[0.01,0.03)", "[0.03,0.1)", "[0.1,0.3)", "[0.3,0.8)"]
def parse(combo):
    line = [l for l in txt.splitlines() if l.startswith("arm 100000 %s " % combo)][0]
    return [tuple(float(v) for v in re.search(re.escape(b) + r" n=\d+ C=([\d.]+) b90=([\d.]+)", line).groups()) for b in bins]
x = np.arange(len(bins))
axb.axhspan(85, 95, color="#eef1f5", lw=0)
for combo, c, dx, lab, ytxt in (("P0", "#9a9a9a", -0.12, "one window", 0.10), ("PU", "#1b1b1b", 0.12, "mean over shifts", 0.22)):
    v = parse(combo)
    axb.plot(x + dx, [100 * w[0] for w in v], "o", ms=5, color=c, mec="white", mew=0.5, zorder=4)
    pass
axb.set_xticks(x); axb.set_xticklabels(["0.004", "\n0.01", "0.03", "\n0.1", "0.3"], fontsize=6.5)   # staggered, horizontal
axb.set_xlabel(r"Lower end of the $\alpha$ bin"); axb.set_ylabel("Coverage of 90% intervals (%)")
axb.set_ylim(0, 115); axb.set_yticks([0, 25, 50, 75, 100])
axb.text(2.0, 108, "mean over shifts", fontsize=6.5, color="#1b1b1b", ha="center", va="center")
axb.text(0.25, 77, "one window", fontsize=6.5, color="#6b6b6b", ha="left", va="center")
style.panel_label(axb, "b", x=-0.3)

# c: B2 noiseless window profiles at s = 3, a = 1.1
gcol = {0.0: "#1b1b1b", 1.0: "#616161", 10.0: "#999999"}
prof = {}
for fn in ("d2.txt",):
    for line in open(os.path.join(A, "g2b_design_2026-11-26", fn)):
        if line.startswith("#"): continue
        p = line.split("|"); h = p[0].split()
        if int(h[8]) != 1 or abs(float(h[1]) - 1.1) > 1e-9: continue
        prof.setdefault(float(h[2]), []).append([float(v) for v in p[6].split()[0].split(",")])
alpha = math.log(1.1) / math.log(3)
for g, curves in sorted(prof.items()):
    f = np.mean(np.array(curves), axis=0); K = len(f); starts, errs = [], []
    for k0 in range(0, K - 8):
        xx = np.log(2.0 ** -(np.arange(k0, k0 + 9) + 1)); yy = np.log(f[k0:k0 + 9])
        sl = np.polyfit(xx, yy, 1)[0]; starts.append(2.0 ** -(k0 + 1)); errs.append(100 * (sl - alpha) / alpha)
    axc.plot(starts, errs, "-", color=gcol[g], lw=1.3)
    axc.text(0.05, {0.0: 0.94, 1.0: 0.86, 10.0: 0.78}[g], "g = %g" % g, transform=axc.transAxes, fontsize=6.5, color={10.0: "#6a6a6a"}.get(g, gcol[g]), ha="left", va="center")
axc.axhspan(-10, 10, color="#eef1f5", lw=0); axc.axhline(0, color="0.5", lw=0.6)
axc.set_xscale("log"); axc.set_yscale("symlog", linthresh=10)
axc.set_ylim(-60, 1e4); axc.set_yticks([-50, -10, 0, 10, 100, 1000, 10000]); axc.set_yticklabels(["\u221250", "\u221210", "0", "10", "100", "1,000", "10,000"])
lo_, hi_ = axc.get_xlim(); ex_ = list(range(math.ceil(math.log10(lo_)), math.floor(math.log10(hi_)) + 1))
style.pow10_labels(axc, "x", ex_[::2] if len(ex_) > 4 else ex_)
axc.set_xlabel(r"Largest size of the window", labelpad=8); axc.set_ylabel("Error of the window slope (%)")
style.panel_label(axc, "c", x=-0.32)

# d: expected alpha over the grid (kappa-hat flat in eps_f)
KAPPA = [1.720, 1.330, 0.686, 0.536, 0.407]; LAM = [526.86, 534.25, 537.15, 538.85, 540.13]
sig = [0.800, 0.850, 0.900, 0.920, 0.926]; EPS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
G = np.array([[k / (l * 3e-4 / e) for e in EPS] for k, l in zip(KAPPA, LAM)])
ramp = ["#000000", "#383838", "#6a6a6a", "#9a9a9a", "#c2c2c2"]; dash = ["-", (0, (3.2, 1.4)), "-", (0, (3.2, 1.4)), "-"]
AMAX = 0.1   # alpha = kappa/lambda_1 needs lambda_1 >> kappa; the lines stop where lambda_1 = 10 kappa
for i, s in enumerate(sig):
    e_max = AMAX * 3e-4 * LAM[i] / KAPPA[i]; ee = np.geomspace(3e-4, e_max, 60)
    axd.plot(ee, KAPPA[i] * ee / (LAM[i] * 3e-4), color=ramp[i], ls=dash[i], lw=1.4, label="%.3f" % s)
axd.legend(title=r"$\sigma_0$", fontsize=6.5, title_fontsize=6.5, frameon=False, loc="lower right", handlelength=1.4, borderaxespad=0.2, labelspacing=0.25)
axd.axvline(3e-4, color="#1b1b1b", lw=0.8, ls=(0, (2, 1.5)))
axd.axhline(AMAX, color="0.55", lw=0.5, zorder=0)                       # the cap of the lines
axd.text(3.4e-4, 0.148, "model", fontsize=6.5, ha="left", va="top")
axd.set_xscale("log"); axd.set_yscale("log"); axd.set_xlim(2e-4, 0.06); axd.set_ylim(5e-4, 0.15)
style.pow10_labels(axd, "x", [-3, -2]); style.pow10_labels(axd, "y", [-3, -2, -1])
axd.set_xlabel(r"Timescale ratio $\varepsilon_f$", labelpad=8); axd.set_ylabel(r"Expected exponent $\alpha$", labelpad=15)
ax2 = axd.twinx(); ax2.set_yscale("log"); ax2.set_ylim(axd.get_ylim())
fall = lambda a: 100 * (1 - 10 ** (-a))
ticks_pct = [0.2, 1, 5, 20]
ax2.set_yticks([-np.log10(1 - p / 100) for p in ticks_pct]); ax2.set_yticklabels(["0.2", "1", "5", "20"]); ax2.minorticks_off()
ax2.spines["right"].set_visible(True); ax2.set_ylabel("Fall of the undecided share\nper tenfold precision (%)", fontsize=7)
style.panel_label(axd, "d", x=-0.4)
style.report_overlaps(fig, "limits")
fig.savefig(out)
print("wrote", out)
