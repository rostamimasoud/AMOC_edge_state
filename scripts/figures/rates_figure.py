"""Rates figure: escape of the edge state and recovery of the on state against the freshwater forcing.
Usage: python3 -I rates_figure.py RUNS_DIR OUT_PDF
a  cubic of the averaged ocean at sigma0 = 0.9 with its two roots on the branch Psi > 0; u is mu times their difference
b  escape rate of the edge state, recovery range of the on state and u of the averaged ocean against sigma0
c  measured rates against the eigenvalue of the ocean Jacobian at the positions of the coupled states, with the 1:1 line
d  ratio of escape rate to recovery rate; e  distance between on state and edge state; f  e-folding times and the records
Panels b, d, e, f use a forcing axis in two segments: 0.79 to 0.915 and 0.915 to 0.928, the second stretched fivefold.
Fresh forcing values (tested against rules fixed before their results existed) are marked by triangles on the forcing axis.
Records resolve a decay rate r with relative standard error sqrt(2 / (r L)) (Eq. cramerrao); the error is below one for
e-folding times 1/r below L / 2, the shaded region of panel f.
"""
import os, re, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
style.setup()
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.transforms import offset_copy, blended_transform_factory
DXP = 0.8 / 25.4 * 72          # offset of bars (left) and diamonds (right) from the forcing value: 0.8 mm, the same in b and f
TICK = dict(marker="_", ms=2.0 / 25.4 * 72, mew=1.5, color=style.C_ON, zorder=8)   # recovery midpoint, 2 mm wide, over the diamonds


def shifted(ax, sign):
    return offset_copy(ax.transData, fig=ax.figure, x=sign * DXP, units="points")


def capped(ax, x, lo, hi, color, tr=None, lw=0.8):
    tr = ax.transData if tr is None else tr
    ax.plot([x, x], [lo, hi], color=color, lw=lw, transform=tr, zorder=6)
    ax.plot([x, x], [lo, hi], "_", ms=3.2, mew=lw, color=color, transform=tr, zorder=6)


def recovery(ax, x, r, lw, tr=None):
    tr = ax.transData if tr is None else tr
    ax.plot([x, x], r, color=style.C_ON, lw=lw, solid_capstyle="butt", zorder=3, transform=tr)
    ax.plot([x], [math.sqrt(r[0] * r[1])], transform=tr, **TICK)

EPS_A, MU, THETA0 = 0.34, 7.5, 1.0
runs, out = sys.argv[1], sys.argv[2]
SEEN = ["0800", "0850", "0900", "0920", "0926"]; FRESH = ["0830", "0870", "0890", "0910", "0923"]
ON, EDGE, AVG = style.C_ON, style.C_EDGE, style.C_AVG
X1, XB, X2 = (0.79, 0.915), 0.915, (0.915, 0.928)


def ts(q, s0):
    return (THETA0 / EPS_A) / (1 / EPS_A + 1 + MU * abs(q)), s0 / (1 + MU * abs(q))


def roots_pos(s0):
    c = [-MU ** 2, -MU * (1 / EPS_A + 2), THETA0 * MU / EPS_A - s0 * MU - (1 / EPS_A + 1), THETA0 / EPS_A - s0 * (1 / EPS_A + 1)]
    return sorted(v.real for v in np.roots(c) if abs(v.imag) < 1e-12)


def eig(T, S):
    s = np.sign(T - S); a = -1 / EPS_A - 1 - MU * s * (2 * T - S); b = MU * s * T; c = -MU * s * S; d = -1 - MU * s * (T - 2 * S)
    tr = a + d; det = a * d - b * c; disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    return tr / 2 + disc, tr / 2 - disc


def load(tag):
    f = os.path.join(runs, "kappa_s%s_n2000" % tag, "kappa2.log"); g = os.path.join(runs, "lyapunov_on_s%s.txt" % tag)
    h = os.path.join(runs, "edge_s%s_n2000.f32" % tag)
    if not (os.path.exists(f) and os.path.exists(g) and os.path.exists(h)):
        return None
    m = re.search(r"RESULT box=full1 kappa=([\d.]+) .*?block_lo=([\d.]+) block_hi=([\d.]+)", open(f).read())
    if not m:
        return None
    k = [float(v) for v in m.groups()]
    ovr = os.path.join(runs, "..", "analysis", "review_controls_2026-11-27", "kappa_intervals.csv")
    if os.path.exists(ovr):   # union of the block-bootstrap interval and the range of the three thirds of the track
        for l in open(ovr):
            if l.startswith(tag + ","):
                k[1], k[2] = float(l.split(",")[2]), float(l.split(",")[3])
    head = open(g).readline(); L = np.array([[float(v) for v in l.split()] for l in open(g) if not l.startswith("#")])
    Ton, Son = [float(v) for v in re.search(r"mean \(T, S\) = \(([\d.]+), ([\d.]+)\)", head).groups()]
    E = np.fromfile(h, dtype=np.float32).reshape(-1, 5).astype(float)[30000:]
    return dict(s=int(tag) / 1000, k=k, r=(abs(L[:, 2].mean()), abs((L[:, 1] + L[:, 2]).mean())), lmax=eig(E[:, 3], E[:, 4])[0].mean(),
                lmin_on=abs(eig(Ton, Son)[0]), d=math.dist((Ton, Son), (E[:, 3].mean(), E[:, 4].mean())), fresh=tag in FRESH)


data = sorted([v for v in (load(t) for t in SEEN + FRESH) if v is not None], key=lambda v: v["s"])
sg = np.linspace(0.7470, 0.92632, 900)
u, dist = [], []
for s0 in sg:
    r = [v for v in roots_pos(s0) if v > 0]
    if len(r) == 2:
        u.append(MU * (r[1] - r[0])); dist.append(math.dist(ts(r[1], s0), ts(r[0], s0)))
    else:
        u.append(np.nan); dist.append(np.nan)
u, dist = np.array(u), np.array(dist)

fig = plt.figure(figsize=(style.WIDE, 128 * style.MM))
G = fig.add_gridspec(2, 3, width_ratios=[0.78, 1.5, 1.0], height_ratios=[1.0, 0.92], wspace=0.34, hspace=0.5,
                     left=0.076, right=0.902, top=0.945, bottom=0.085)


def broken(slot):
    sub = slot.subgridspec(1, 2, width_ratios=[X1[1] - X1[0], 5 * (X2[1] - X2[0])], wspace=0.06)
    a1, a2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    a1.set_xlim(*X1); a2.set_xlim(*X2)
    a2.spines["left"].set_visible(False); a2.yaxis.set_visible(False)
    a1.set_xticks([0.80, 0.85, 0.90]); a2.set_xticks([0.92, 0.926]); a2.set_xticklabels(["0.92", "0.926"], fontsize=6.5)
    for ax, xs in ((a1, (1.0,)), (a2, (0.0,))):
        for x in xs:
            ax.plot([x - 0.015, x + 0.015], [-0.02, 0.02], transform=ax.transAxes, color="k", lw=0.6, clip_on=False)
    return a1, a2


def fresh_marks(pair):
    for v in data:
        if v["fresh"]:
            ax = pair[0] if v["s"] < XB else pair[1]
            ax.plot(v["s"], 0.0, "^", ms=4.0, color="0.25", mec="none", transform=ax.get_xaxis_transform(), clip_on=False, zorder=6)


def inside(ax, s):
    lo, hi = ax.get_xlim()
    return lo - 1e-9 <= s <= hi + 1e-9


def both(pair, fn):
    for ax in pair:
        fn(ax)


def label_x(pair, text="Freshwater forcing $\\sigma$"):
    pair[0].set_xlabel(text, x=0.75)                       # subscript 0 set by hand at 5.5 pt (mathtext gives 4.9 pt)
    pair[0].annotate("0", (1, 0), xycoords=pair[0].xaxis.label, xytext=(-0.1, 0.2), textcoords="offset points",
                     fontsize=5.5, ha="left", va="bottom")


def letter(ax, l, x, row):
    """panel letters at one height per row: top row 2 mm below the trim edge, bottom row 4 mm above its axes"""
    p = ax.get_position(); FHm = fig.get_figheight() * 25.4
    y = 1 - 2.0 / FHm if row == 0 else p.y1 + 4.0 / FHm
    fig.text(p.x0 + x * p.width, y, l, fontsize=9, fontweight="bold", va="top", ha="left")


def regimes(pair, y=1.02):
    pair[0].text(0.64, y, "away from the fold", transform=pair[0].transAxes, ha="center", va="bottom", fontsize=6.5, color="0.4")
    pair[1].text(0.5, y, "near the fold", transform=pair[1].transAxes, ha="center", va="bottom", fontsize=6.5, color="0.4")


# a: the cubic and its two roots on the branch Psi > 0
axa = fig.add_subplot(G[0, 0])
s0 = 0.9; q = np.linspace(0.0, 0.235, 500)
P = (THETA0 / EPS_A) * (1 + MU * q) - s0 * (1 / EPS_A + 1 + MU * q) - q * (1 / EPS_A + 1 + MU * q) * (1 + MU * q)
r3, rs, ro = roots_pos(s0)
axa.axhline(0, color="0.6", lw=0.6)
axa.plot(q, P, color=EDGE, lw=1.4)
axa.plot([rs], [0], "o", ms=6, mfc="white", mec=EDGE, mew=1.2, zorder=5)
axa.plot([ro], [0], "o", ms=6, color=ON, zorder=5)
axa.annotate("", xy=(rs, -0.075), xytext=(ro, -0.075), arrowprops=dict(arrowstyle="<->", lw=0.9, color=EDGE, shrinkA=0, shrinkB=0))
axa.text((rs + ro) / 2, -0.085, "u / \u03bc", ha="center", va="top", fontsize=7, style="italic")
axa.text(rs - 0.006, 0.012, "saddle", ha="right", va="bottom", fontsize=7, color=EDGE)
axa.text(ro + 0.006, 0.012, "on state", ha="left", va="bottom", fontsize=7, color=ON)
axa.set_xlim(0.0, 0.235); axa.set_ylim(-0.15, 0.15); axa.set_yticks([-0.1, 0, 0.1]); axa.set_xticks([0, 0.1, 0.2])
axa.set_xlabel("Overturning $\\Psi = T - S$"); axa.set_ylabel("Cubic $P(\\Psi)$")
letter(axa, "a", -0.36, 0)

# b: rates against the forcing
b1, b2 = broken(G[0, 1])
for ax in (b1, b2):
    ax.axvspan(0.79, 0.816, color="0.93", lw=0); ax.axvline(0.9273, color="0.45", lw=0.8, ls=(0, (3, 2)))
    ax.plot(sg, u, color=AVG, lw=1.5, zorder=2)
    for v in [w for w in data if inside(ax, w["s"])]:
        recovery(ax, v["s"], v["r"], 3.2, shifted(ax, -1))
        ax.plot(v["s"], v["k"][0], "D", ms=4.2, color=EDGE, mec="white", mew=0.5, zorder=5, transform=shifted(ax, 1), clip_on=False)
        capped(ax, v["s"], v["k"][1], v["k"][2], EDGE, shifted(ax, 1))
    ax.set_yscale("log"); ax.set_ylim(0.06, 2.4)
b1.set_yticks([0.1, 0.2, 0.5, 1, 2]); b1.set_yticklabels(["0.1", "0.2", "0.5", "1", "2"]); b1.minorticks_off(); b2.minorticks_off()
b2.set_yticks([0.1, 0.2, 0.5, 1, 2])
b1.set_ylabel("Rate (per century)")
b1.text(0.7905, 1.0, "off state\ntransient", fontsize=6, color="0.35", ha="left", va="bottom", transform=blended_transform_factory(b1.transData, b1.transAxes))
b2.text(0.9268, 1.75, "crisis", fontsize=6.5, color="0.35", ha="right", va="center")
b1.text(0.86, 2.35, "escape rate of\nthe edge state", fontsize=7, color=EDGE, ha="left", va="top")
b1.text(0.893, 0.47, "recovery rate\nof the on state", fontsize=7, color=ON, ha="right", va="top")
b2.text(0.9158, 0.092, "$u$, mean\natmosphere", fontsize=7, color=AVG, ha="left", va="center")
fresh_marks((b1, b2)); label_x((b1, b2)); regimes((b1, b2))
letter(b1, "b", -0.19, 0)

# c: measured rates against the local eigenvalues (the rule)
axc = fig.add_subplot(G[0, 2])
xx = np.array([0.15, 2.6])
axc.fill_between(xx, xx / 1.25, xx * 1.25, color="#eef1f5", lw=0)
axc.plot(xx, xx, color="0.45", lw=0.9)
for v in data:
    recovery(axc, v["lmin_on"], v["r"], 2.6)
    capped(axc, v["lmax"], v["k"][1], v["k"][2], EDGE)
    axc.plot(v["lmax"], v["k"][0], "D", ms=5, color=EDGE, mec="white", mew=0.5, zorder=5)
axc.set_xscale("log"); axc.set_yscale("log"); axc.set_xlim(0.2, 2.2); axc.set_ylim(0.2, 2.2)
for f_ in (axc.set_xticks, axc.set_yticks):
    f_([0.2, 0.5, 1, 2])
axc.set_xticklabels(["0.2", "0.5", "1", "2"]); axc.set_yticklabels(["0.2", "0.5", "1", "2"]); axc.minorticks_off()
axc.set_xlabel("Eigenvalue of the ocean at the state\n(per century)"); axc.set_ylabel("Measured rate (per century)")
axc.text(0.23, 1.6, "edge state:\nescape rate", fontsize=7, color=EDGE, va="top")
axc.text(1.95, 0.27, "on state:\nrecovery rate", fontsize=7, color=ON, ha="right", va="bottom")
axc.text(0.27, 0.43, "1:1", fontsize=6.5, color="0.4", ha="center", va="center")
axc.set_aspect("equal")
letter(axc, "c", -0.34, 0)

# d: ratio
d1, d2 = broken(G[1, 0:1].subgridspec(1, 1)[0]) if False else broken(G[1, 0])
for ax in (d1, d2):
    ax.axhspan(0.8, 1.25, color="#eef1f5", lw=0); ax.axhline(1, color="0.6", lw=0.6)
    for v in [w for w in data if inside(ax, w["s"])]:
        R = (v["k"][0] / v["r"][1], v["k"][0] / v["r"][0])
        ax.plot([v["s"]] * 2, R, color=EDGE, lw=1.8, solid_capstyle="butt")
        ax.plot(v["s"], np.mean(R), "o", ms=5, color=EDGE, mec="white", mew=0.5, zorder=5)
        print("ratio s0=%.3f: %.2f to %.2f, midpoint %.2f" % (v["s"], R[0], R[1], np.mean(R)))
    ax.set_ylim(0.6, 2.0)
d1.set_ylabel("Escape rate / recovery rate"); fresh_marks((d1, d2)); label_x((d1, d2)); d2.set_xticklabels(["", "0.926"], fontsize=6.5)
letter(d1, "d", -0.42, 1)

# e: distance
e1, e2 = broken(G[1, 1])
for ax in (e1, e2):
    ax.plot(sg, dist, color=AVG, lw=1.5)
    for v in [w for w in data if inside(ax, w["s"])]:
        ax.plot(v["s"], v["d"], "s", ms=5, color=EDGE, mec="white", mew=0.5, zorder=5)
    ax.set_ylim(0, 0.52)
e1.set_ylabel("Distance between on state\nand edge state"); fresh_marks((e1, e2)); label_x((e1, e2))
e1.text(0.80, 0.06, "mean atmosphere", color=AVG, fontsize=7)
e1.text(0.853, 0.40, "coupled model", color=EDGE, fontsize=7)
letter(e1, "e", -0.3, 1)

# f: e-folding times and the records
f1, f2 = broken(G[1, 2])
REC = style.RECORDS
for ax in (f1, f2):
    ax.axhspan(8, REC[-1][1] / 2, color="#eef1f5", lw=0)
    for name, yrs in REC:
        ax.axhline(yrs / 2, zorder=1, **style.REC_LINE)
    for v in [w for w in data if inside(ax, w["s"])]:
        recovery(ax, v["s"], [100 / v["r"][1], 100 / v["r"][0]], 3.0, shifted(ax, -1))
        ax.plot(v["s"], 100 / v["k"][0], "D", ms=5, color=EDGE, mec="white", mew=0.5, zorder=5, transform=shifted(ax, 1), clip_on=False)
    ax.set_yscale("log"); ax.set_ylim(8, 700); ax.minorticks_off()
f1.set_yticks([10, 20, 50, 100, 200, 500]); f1.set_yticklabels(["10", "20", "50", "100", "200", "500"])
f2.set_yticks([10, 20, 50, 100, 200, 500])
for name, yrs in REC:          # labels outside the right end of the frame
    f2.text(1.06, yrs / 2, style.rec_label(name), va="center", ha="left", clip_on=False,
            transform=blended_transform_factory(f2.transAxes, f2.transData), **style.REC_TEXT)
f1.set_ylabel("E-folding time (years)"); fresh_marks((f1, f2)); label_x((f1, f2)); f2.set_xticklabels(["", "0.926"], fontsize=6.5)
letter(f1, "f", -0.36, 1)
style.report_overlaps(fig, "rates")
fig.savefig(out)
print("wrote", out, "with", [("%.3f" % v["s"]) for v in data])
