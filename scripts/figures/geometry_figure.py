"""Geometry figure: the coupled model at sigma0 = 0.9.
Usage: python3 -I geometry_figure.py DATA_DIR RENDER_DIR RUNS_DIR OUT_SVG
a  trajectories that leave the edge state, with time as height, above the final-state map (Blender render of geometry_scene.py,
   labels in vector); inset: share of the 200 trajectories still within 0.05 of the mean of the edge track, with the slope of the
   escape rate measured by edge tracking (RUNS_DIR/kappa_s0900_n2000/kappa2.log)
b  final-state map of the coupled model behind the flow of the ocean with the mean atmosphere: stable manifold of the saddle,
   fixed points (circles, the saddle open) and time means of the coupled on state, off state and edge state (crosses)
c  final-state map in a window of width 0.03 around the boundary, with a tenfold enlargement in the inset
The SVG keeps labels as text (editable in Inkscape); the PDF is exported from it with Inkscape.
"""
import os, sys, json, re, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
style.setup()
import matplotlib
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from PIL import Image

D, RD, RUNS, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
MM = style.MM; FS = 7.0
EPS_A, MU, THETA0, S0 = 0.34, 7.5, 1.0, 0.9
ON, OFF, EDGE = style.C_ON, style.C_OFF, style.C_EDGE
C_BON, C_BOFF = "#5d86c2", "#f6c9cf"          # basins: grey 129 against 215
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]
ld = lambda n: np.loadtxt(os.path.join(D, n), delimiter=",")
on, off, E = ld("attractor_on.csv"), ld("attractor_off.csv"), ld("edge_track.csv")


def axes_of(name):
    w = open(os.path.join(D, name + "_axes.txt")).read().split()
    return float(w[1]), float(w[2]), float(w[4]), float(w[5])


def load_map(name):
    return np.vstack([np.atleast_2d(np.loadtxt(f, delimiter=",")) for f in sorted(glob.glob(os.path.join(D, name + "_rows*.csv")))]), axes_of(name)


Mw, ew = load_map("map_wide"); Mz, ez = load_map("map_zoom1"); Mz2, ez2 = load_map("map_zoom2")
cmap = ListedColormap([C_BON, C_BOFF])

# panel a image and anchors
im = Image.open(os.path.join(RD, "geometry_a.png")).convert("RGBA"); W, H = im.size
al = np.array(im)[:, :, 3]; ys, xs = np.where(al > 30)
A_ = json.load(open(os.path.join(RD, "geometry_a_anchors.json")))
axs_ = np.array([v[0] * W for v in A_.values()]); ays_ = np.array([(1 - v[1]) * H for v in A_.values()])
x0 = int(max(min(xs.min(), axs_.min() - 0.04 * W) - 0.01 * W, 0)); x1 = int(min(max(xs.max(), axs_.max() + 0.04 * W) + 0.01 * W, W))
y0 = int(max(min(ys.min(), ays_.min() - 0.04 * H) - 0.01 * H, 0)); y1 = int(min(max(ys.max(), ays_.max() + 0.04 * H) + 0.01 * H, H))
crop = np.array(im.crop((x0, y0, x1, y1))).astype(float) / 255
img = crop[:, :, :3] * crop[:, :, 3:] + (1 - crop[:, :, 3:])
anc = {k: (v[0] * W - x0, (1 - v[1]) * H - y0) for k, v in json.load(open(os.path.join(RD, "geometry_a_anchors.json"))).items()}

FW = style.WIDE; FH = 124 * MM
fig = plt.figure(figsize=(FW, FH))
wa = 104 * MM; ha = wa * img.shape[0] / img.shape[1]
axa = fig.add_axes([0.0, (FH - ha - 2 * MM) / FH, wa / FW, ha / FH])
axa.imshow(img, interpolation="lanczos"); axa.set_xlim(0, img.shape[1]); axa.set_ylim(img.shape[0], 0); axa.axis("off")
s_px = img.shape[1] / (wa / MM)                                    # pixels per mm in panel a


def la(key, text, dx=0.0, dy=0.0, ha="center", va="center", color="#333333", fs=FS, halo=False, **kw):
    x, y = anc[key]
    axa.text(x + dx * s_px, y - dy * s_px, text, ha=ha, va=va, fontsize=fs, color=color, path_effects=HALO if halo else None, **kw)


for k in ("T0.55", "T0.65", "T0.75"):
    la(k, k[1:], dy=-1.6, va="top")
for k in ("S0.4", "S0.6", "S0.8"):
    la(k, k[1:], dx=1.0, ha="left")
for t_ in range(5):
    la("t%d" % t_, str(t_), dx=-1.0, ha="right")
la("T_label", "Temperature difference $T$", dx=-7.0, dy=-4.5, va="top")
la("S0.4", "Salinity difference $S$", dx=12.0, dy=1.0, ha="left", va="center")
la("t2", "Time (centuries)", dx=-5.2, ha="center", va="center", rotation=90)
la("on_top", "on state", dy=1.5, va="bottom", color=ON)
la("off_top", "off state", dy=1.5, va="bottom", color=OFF)
la("edge", "edge state", dx=9.0, dy=-6.0, ha="left", color=EDGE, halo=True)
fig.text(2.0 * MM / FW, 1 - 1.0 * MM / FH, "a", fontsize=9, fontweight="bold", va="top")

xb_d = 16 * MM
# panel d: share near the edge state against time
tree = np.genfromtxt(os.path.join(D, "tree.csv"), delimiter=",", names=True)
em = E[:, 3:5].mean(0)
tg = np.arange(0.0, 4.0001, 0.03)
near = np.zeros(len(tg)); keys = sorted(set(zip(tree["id"].astype(int), tree["sign"].astype(int))))
for i, sgn in keys:
    m = (tree["id"] == i) & (tree["sign"] == sgn); tt = tree["t"][m]; P = np.column_stack([tree["T"][m], tree["S"][m]])
    k = np.clip(np.searchsorted(tt, tg), 0, len(tt) - 1)
    near += (tg <= tt[-1] + 1e-9) & (np.linalg.norm(P[k] - em, axis=1) < 0.05)
share = near / len(keys)
kap = float(re.search(r"RESULT box=full1 kappa=([\d.]+)", open(os.path.join(RUNS, "kappa_s0900_n2000", "kappa2.log")).read()).group(1))
axi = fig.add_axes([xb_d / FW, 9 * MM / FH, 80 * MM / FW, 17 * MM / FH])     # d in the band under a
axi.plot(tg, share, color=EDGE, lw=1.3)
t2 = 2.0; s2 = share[np.argmin(abs(tg - t2))]
tl = np.linspace(1.4, 4.0, 10); axi.plot(tl, s2 * np.exp(-kap * (tl - t2)), color="0.5", lw=1.0, ls=(0, (3, 1.5)))
axi.set_yscale("log"); axi.set_ylim(0.08, 1.3); axi.set_xlim(0, 4); axi.set_xticks([0, 2, 4]); axi.set_yticks([0.1, 0.2, 0.5, 1]); axi.set_yticklabels(["0.1", "0.2", "0.5", "1"])
axi.minorticks_off(); axi.tick_params(labelsize=7, length=2.5)
axi.set_xlabel("Time (centuries)", fontsize=7, labelpad=1); axi.set_ylabel("Share near\nedge state", fontsize=7, labelpad=4)
fig.text(2.0 * MM / FW, (9 + 17 + 3) * MM / FH, "d", fontsize=9, fontweight="bold", va="top")

# b: final-state map behind the flow of the ocean with the mean atmosphere
xb, wb = 113 * MM, 64 * MM
axb = fig.add_axes([xb / FW, (FH - 4 * MM - 46 * MM) / FH, wb / FW, 46 * MM / FH])
T0, T1, Sa, Sb = ew
axb.imshow(Mw, origin="lower", extent=[T0, T1, Sa, Sb], aspect="auto", cmap=cmap, interpolation="nearest")
Tg, Sg = np.meshgrid(np.linspace(T0, T1, 160), np.linspace(Sa, Sb, 160))
aq = np.abs(Tg - Sg); dT = -(Tg - THETA0) / EPS_A - Tg - MU * aq * Tg; dS = S0 - Sg - MU * aq * Sg
axb.streamplot(Tg, Sg, dT, dS, color="0.35", density=0.75, linewidth=0.5, arrowsize=0.6)
def ts(q): return (THETA0 / EPS_A) / (1 / EPS_A + 1 + MU * abs(q)), S0 / (1 + MU * abs(q))
c3 = [-MU ** 2, -MU * (1 / EPS_A + 2), THETA0 * MU / EPS_A - S0 * MU - (1 / EPS_A + 1), THETA0 / EPS_A - S0 * (1 / EPS_A + 1)]
qs, qon = sorted(v.real for v in np.roots(c3) if abs(v.imag) < 1e-12 and v.real > 0)
qoff = [v.real for v in np.roots([MU ** 2, MU * (1 / EPS_A + 2), THETA0 * MU / EPS_A - S0 * MU + 1 / EPS_A + 1,
                                   THETA0 / EPS_A - S0 * (1 / EPS_A + 1)]) if abs(v.imag) < 1e-12 and v.real > 0]
Ts, Ss = ts(qs)
J = np.array([[-1 / EPS_A - 1 - MU * (2 * Ts - Ss), MU * Ts], [-MU * Ss, -1 - MU * (Ts - 2 * Ss)]])
w, V = np.linalg.eig(J); vs = V[:, np.argmin(w.real)].real
def rhs(p):
    T, S = p; aa = abs(T - S)
    return np.array([-(T - THETA0) / EPS_A - T - MU * aa * T, S0 - S - MU * aa * S])
for sgn in (-1, 1):
    p = np.array([Ts, Ss]) + sgn * 1e-4 * vs; path = [p.copy()]
    for _ in range(4000):
        p = p - 2e-3 * rhs(p); path.append(p.copy())
        if not (T0 - 0.02 < p[0] < T1 + 0.02 and Sa - 0.02 < p[1] < Sb + 0.02): break
    path = np.array(path); axb.plot(path[:, 0], path[:, 1], color="k", lw=1.3, zorder=4)
axb.plot(*ts(qon), "o", ms=7, color=ON, mec="white", mew=0.8, zorder=5)
axb.plot(Ts, Ss, "o", ms=7, mfc="white", mec="k", mew=1.1, zorder=5)
for qq in qoff:
    axb.plot(*ts(-qq), "o", ms=7, color=OFF, mec="white", mew=0.8, zorder=5)
for A in (on, off, E):
    axb.plot(A[:, 3].mean(), A[:, 4].mean(), "+", ms=8, color="k", mew=1.4, zorder=6)
axb.add_patch(Rectangle((ez[0], ez[2]), ez[1] - ez[0], ez[3] - ez[2], fill=False, ec="k", lw=0.9, zorder=6))
axb.set_xlim(T0, T1); axb.set_ylim(Sa, Sb)
axb.set_xticks([0.55, 0.65, 0.75]); axb.set_yticks([0.4, 0.6, 0.8])
axb.set_xlabel("Temperature difference $T$", labelpad=1); axb.set_ylabel("Salinity difference $S$", labelpad=1)
kw = dict(fontsize=FS, path_effects=HALO)
axb.annotate("on state", (on[:, 3].mean(), on[:, 4].mean()), (0.592, 0.37), color=ON, ha="left", arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"), **kw)
axb.annotate("off state", (off[:, 3].mean(), off[:, 4].mean()), (0.66, 0.775), color=OFF, ha="right", va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"), **kw)
axb.annotate("saddle", (Ts, Ss), (0.60, 0.62), color="k", ha="right", arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"), **kw)
axb.annotate("edge state", (E[:, 3].mean(), E[:, 4].mean()), (0.735, 0.50), color=EDGE, ha="center", arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"), **kw)
for t_ in axb.texts:                                                     # leaders: black, 0.5 pt, white casing
    if getattr(t_, "arrow_patch", None) is not None:
        t_.arrow_patch.set_color("k"); t_.arrow_patch.set_linewidth(0.5)
        t_.arrow_patch.set_path_effects([pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])
fig.text(xb / FW - 9 * MM / FW, 1 - 1.0 * MM / FH, "b", fontsize=9, fontweight="bold", va="top")

# c: zoom with tenfold enlargement
axc = fig.add_axes([xb / FW, 12 * MM / FH, wb * 0.62 / FW, 48 * MM / FH])
axc.imshow(Mz, origin="lower", extent=list(ez), aspect="auto", cmap=cmap, interpolation="nearest")
axc.set_xticks([0.66, 0.67, 0.68]); axc.set_yticks([0.59, 0.60, 0.61, 0.62]); axc.set_yticklabels(["0.59", "0.60", "0.61", "0.62"])
axc.set_xlabel("$T$", labelpad=1); axc.set_ylabel("$S$", labelpad=1)
ins = fig.add_axes([xb / FW + wb * 0.66 / FW, 12 * MM / FH, wb * 0.34 / FW, 48 * MM / FH * 0.5])
ins.imshow(Mz2, origin="lower", extent=list(ez2), aspect="auto", cmap=cmap, interpolation="nearest")
ins.set_xticks([]); ins.set_yticks([])
for sp in ins.spines.values():
    sp.set_visible(True); sp.set_linewidth(0.9)
axc.add_patch(Rectangle((ez2[0], ez2[2]), ez2[1] - ez2[0], ez2[3] - ez2[2], fill=False, ec="k", lw=0.9))
ins.text(0.5, 1.06, "×10", transform=ins.transAxes, fontsize=6.5, ha="center", va="bottom",
         bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none"))
from matplotlib.patches import ConnectionPatch
for (xa_, ya_), (xb_, yb_) in (((ez2[1], ez2[3]), (0, 1)), ((ez2[1], ez2[2]), (0, 0))):
    fig.add_artist(ConnectionPatch((xa_, ya_), (xb_, yb_), coordsA="data", coordsB="axes fraction", axesA=axc, axesB=ins, lw=0.6, color="k"))
fig.text(xb / FW - 11.5 * MM / FW, (12 + 48 + 3) * MM / FH, "c", fontsize=9, fontweight="bold", va="top")
style.report_overlaps(fig, "geometry")
fig.savefig(OUT)
print("wrote", OUT, "kappa %.3f, share at t = 1, 2, 3: %.2f %.2f %.2f" % (kap, *[share[np.argmin(abs(tg - x))] for x in (1, 2, 3)]))
