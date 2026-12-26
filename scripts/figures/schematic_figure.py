"""Figure 1: schematic of the model and the hypothesis, assembled from the rendered panels with vector labels.
Usage: python3 -I schematic_figure.py PANEL_DIR DATA_JSON OUT_SVG
PANEL_DIR holds panel_m.png, panel_a.png, panel_b.png, panel_c.png and their *_anchors.json from schematic_scene.py; DATA_JSON is
the output of schematic_data.py. Panels: a the model (render m), b the ocean with the mean atmosphere (render a), c the ocean with
the chaotic atmosphere (render b), d near the fold (render c), e time scales. The SVG keeps all labels as text, so it can be edited
in Inkscape; the PDF is exported from it with Inkscape (see build_schematic.sh).
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
style.setup()
import matplotlib
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from PIL import Image

PD, DATA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MM = style.MM
D = json.load(open(DATA))
ON, OFF, EDGE, GREY = style.C_ON, style.C_OFF, style.C_EDGE, "#5e5e5e"
FS = 7.0
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]
P = D["profile"]; s_ = np.array(P["s"]); psi_path = np.array(P["T"]) - np.array(P["S"])
PSI = {"on": psi_path[0], "sa": float(np.interp(0.0, s_, psi_path)), "off": psi_path[-1]}


def load(p, thr=30, margin=0.02, pad_anchor=0.05):
    im = Image.open(os.path.join(PD, "panel_%s.png" % p)).convert("RGBA")
    W, H = im.size
    a = np.array(im)[:, :, 3]
    ys, xs = np.where(a > thr)
    anc = json.load(open(os.path.join(PD, "panel_%s_anchors.json" % p)))
    ax_ = np.array([v[0] * W for v in anc.values()]); ay_ = np.array([(1 - v[1]) * H for v in anc.values()])
    x0 = int(max(min(xs.min(), ax_.min() - pad_anchor * W) - margin * W, 0)); x1 = int(min(max(xs.max(), ax_.max() + pad_anchor * W) + margin * W, W))
    y0 = int(max(min(ys.min(), ay_.min() - pad_anchor * H) - margin * H, 0)); y1 = int(min(max(ys.max(), ay_.max() + pad_anchor * H) + margin * H, H))
    crop = np.array(im.crop((x0, y0, x1, y1))).astype(float) / 255
    img = crop[:, :, :3] * crop[:, :, 3:] + (1 - crop[:, :, 3:])
    return img, {k: (v[0] * W - x0, (1 - v[1]) * H - y0) for k, v in anc.items()}


im_m, pm = load("m"); im_a, pa = load("a"); im_b, pb = load("b"); im_c, pc = load("c", pad_anchor=0.02)
FW = 180 * MM
w1, w2 = 58 * MM, 59 * MM
h1 = max(w1 * im_m.shape[0] / im_m.shape[1], w2 * im_a.shape[0] / im_a.shape[1], w2 * im_b.shape[0] / im_b.shape[1])
wc = 136 * MM; hc = wc * im_c.shape[0] / im_c.shape[1]
FH = 5 * MM + h1 + 2 * MM + hc - 5 * MM          # the render of d has empty space below its lowest label
fig = plt.figure(figsize=(FW, FH))


def place(img, left, top, width):
    h, w = img.shape[:2]; height = width * h / w
    ax = fig.add_axes([left / FW, (FH - top - height) / FH, width / FW, height / FH])
    ax.imshow(img, interpolation="lanczos"); ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    return ax


axm = place(im_m, 0.0, 5 * MM, w1)
axa = place(im_a, w1 + 1 * MM, 5 * MM, w2)
axb = place(im_b, w1 + w2 + 3 * MM, 5 * MM, w2 - 4 * MM)                 # 2 mm more margin at the right trim edge
h_bc = max(w2 * im_a.shape[0] / im_a.shape[1], (w2 - 4 * MM) * im_b.shape[0] / im_b.shape[1])
top_c = 5 * MM + h1 + 2 * MM
axc = place(im_c, 0.0, top_c, wc)


def head(letter, x, y):              # panel letters only; the headings are in the legend
    fig.text(x / FW, 1 - y / FH, letter, fontsize=9, fontweight="bold", va="top", ha="left")


top_e = 5 * MM + h_bc + 10 * MM      # e moves up into the band under b and c
head("a", 2.0 * MM, 0.8 * MM)
head("b", w1 + 1 * MM, 0.8 * MM)
head("c", w1 + w2 + 3 * MM, 0.8 * MM)
head("d", 2.0 * MM, top_c - 1.0 * MM)
head("e", 125 * MM, top_e - 3.0 * MM)


def lab(ax, pts, key, text, dx=0.0, dy=0.0, ha="center", va="center", color="#222222", leader=False, fs=FS, rot=0):
    x, y = pts[key]
    s = ax.get_xlim()[1] / (ax.get_position().width * FW / MM)
    tx, ty = x + dx * s, y - dy * s
    if leader:
        ax.annotate(text, (x, y), (tx, ty), ha=ha, va=va, fontsize=fs, color=color, path_effects=HALO,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="#666666", shrinkA=0.5, shrinkB=1.5))
    else:
        ax.text(tx, ty, text, ha=ha, va=va, fontsize=fs, color=color, path_effects=HALO, rotation=rot)


# a: the model (axisymmetric: core = high latitudes around the pole, ring = low latitudes)
pm["loop"] = (0.5 * (pm["flow"][0] + 0.5 * (pm["low"][0] + pm["high"][0])), 0.5 * (pm["flow"][1] + pm["low"][1]))
lab(axm, pm, "low", "low latitudes:\nwarm, salty", dy=-1.5, va="top", fs=6.5)
lab(axm, pm, "high", "high latitudes:\ncold, fresh", dx=11.0, dy=-3.0, ha="left", va="top", fs=6.5, leader=True)
lab(axm, pm, "loop", "overturning\n\u221d |T \u2212 S|", dx=0.8, dy=2.0, fs=6.5)
lab(axm, pm, "atm", "westerly jet x with eddies y, z\n(chaotic atmosphere)", dy=0.8, va="bottom", fs=6.5, color="#444444")
lab(axm, pm, "heat", "heat", dx=-4.2, ha="right", color="#a8691c", fs=6.5)
lab(axm, pm, "fresh", "freshwater\n$\\sigma_0$ + eddies", dx=1.5, dy=8.5, ha="left", color="#1f6e66", fs=6.5)
# b and c: axes and states
for ax, pts in ((axa, pa), (axb, pb)):
    for k, nm in (("xt_on", "on"), ("xt_sa", "sa"), ("xt_off", "off")):
        lab(ax, pts, k, ("%.2f" % PSI[nm]).replace("-", "−"), dy=-0.8, va="top", fs=6.5, color="#333333")
    lab(ax, pts, "x_title", "Overturning $\\Psi$ along the path", dy=-4.2, va="top", fs=6.5, color="#333333")
    lab(ax, pts, "v_mid", "Potential", dx=-1.6, rot=90, fs=6.5, color="#333333")
lab(axa, pa, "on", "on state", dy=-5.6, color=ON)
lab(axa, pa, "saddle", "saddle", dy=2.6, color=EDGE)
lab(axa, pa, "off", "off state", dx=3.0, dy=10.0, color=OFF)
lab(axa, pa, "on", "recovery", dy=-8.3, color=ON, fs=6.5)
lab(axa, pa, "esc_r", "escape", dx=2.0, dy=1.0, ha="left", color=EDGE, fs=6.5)
lab(axb, pb, "on", "on attractor", dy=-5.6, color=ON)
lab(axb, pb, "edge", "edge state", dx=-3.0, dy=5.0, color=EDGE, leader=True)
lab(axb, pb, "off", "off attractor", dx=3.0, dy=10.0, color=OFF)
# d: near the fold
for k in ("T0.56", "T0.60", "T0.64", "T0.68"):
    lab(axc, pc, k, k[1:], dy=-0.6, ha="left", va="top", fs=6.5, color="#333333")
for k in ("P0.05", "P0.10", "P0.15", "P0.20"):
    lab(axc, pc, k, k[1:], dx=-0.6, ha="right", fs=6.5, color="#333333")
for k in ("s0.90", "s0.92"):
    lab(axc, pc, k, k[1:], dx=-0.4, ha="right", fs=6.5, color="#333333")
lab(axc, pc, "T_title", "Temperature difference $T$", dx=6.0, dy=-2.5, ha="left", va="top", fs=6.5, color="#333333")
lab(axc, pc, "P_title", "Overturning $\\Psi = T - S$", dx=-4.0, dy=-2.5, ha="right", va="top", fs=6.5, color="#333333")
lab(axc, pc, "s_title", "Forcing $\\sigma_0$", dx=-1.0, dy=1.2, ha="right", va="bottom", fs=6.5, color="#333333")
lab(axc, pc, "fold", "fold", dx=4.0, dy=2.6, ha="left", color="#333333")
lab(axc, pc, "avg_on0", "on state", dx=-3.5, dy=8.5, ha="right", color=ON, leader=True)
lab(axc, pc, "avg_sa0", "saddle", dx=-5.0, dy=5.0, ha="right", color=EDGE, leader=True)
lab(axc, pc, "c_on926", "coupled on attractor", dx=-14.0, dy=6.5, ha="left", color=ON, leader=True)
lab(axc, pc, "c_e926", "coupled edge state", dx=8.0, dy=7.0, ha="left", color=EDGE, leader=True)


# colour bar of the local rate: the exact ramp of the floor (written by schematic_scene.py), as an inset of d
RP = json.load(open(os.path.join(PD, "floor_ramp.json"))); LIM = RP["lim"]
CB_X, CB_TOP, CB_H = 130.0 * MM, top_c + 46.0 * MM, 20.0 * MM
cax = fig.add_axes([CB_X / FW, (FH - CB_TOP - CB_H) / FH, 2.0 * MM / FW, CB_H / FH])
cax.imshow(np.array(RP["srgb"])[::-1, None, :], aspect="auto", extent=[0, 1, -LIM, LIM], interpolation="nearest")
cax.set_xticks([]); cax.yaxis.tick_right(); cax.set_yticks([-1, 0, 1]); cax.set_yticklabels(["\u22121", "0", "1"])
cax.tick_params(labelsize=FS - 0.5, length=2, pad=1)
cax.text(0.5, 1.04, "escape", transform=cax.transAxes, fontsize=FS - 0.5, ha="center", va="bottom", color=EDGE)
cax.text(0.5, -0.04, "recovery", transform=cax.transAxes, fontsize=FS - 0.5, ha="center", va="top", color=ON)
cax.text(-1.6, 0.5, "Local rate $\\lambda_+$\n(per century)", transform=cax.transAxes, fontsize=FS - 0.5, ha="center", va="center", rotation=90)
for sp in cax.spines.values():
    sp.set_linewidth(0.4)

# e: time scales against the record lengths
tsd = D["timescales"]
axe = fig.add_axes([128 * MM / FW, (FH - top_e - 40 * MM) / FH, 47 * MM / FW, 40 * MM / FH])
axe.set_xscale("log"); axe.set_xlim(5, 1000); axe.set_ylim(0, 3.7)
axe.barh(1.75, tsd["escape_years"][1] - tsd["escape_years"][0], left=tsd["escape_years"][0], height=0.42, color=EDGE)
axe.barh(0.45, tsd["recovery_years"][1] - tsd["recovery_years"][0], left=tsd["recovery_years"][0], height=0.42, color=ON)
axe.text(105, 2.05, "escape", va="bottom", fontsize=FS - 0.5, color=EDGE)
axe.text(105, 0.75, "recovery", va="bottom", fontsize=FS - 0.5, color=ON)
for name, yrs in style.RECORDS:     # the same lengths as tsd["records"]; lines over the bars, as in Figure 3f
    assert abs(tsd["records"][name] - yrs) < 1e-9
    axe.axvline(yrs / 2, zorder=4, **style.REC_LINE)
    axe.text(yrs / 2 * 0.96, 3.65, style.rec_label(name), ha="right", va="top", rotation=90, **style.REC_TEXT)
axe.set_yticks([]); axe.set_xlabel("E-folding time (years)", fontsize=FS - 0.5, labelpad=1)
axe.set_xticks([10, 100, 1000]); axe.set_xticklabels(["10", "100", "1,000"]); axe.minorticks_off()
axe.tick_params(axis="x", labelsize=FS, length=3, width=0.6)
for s in ("left", "right", "top"):
    axe.spines[s].set_visible(False)
axe.spines["bottom"].set_linewidth(0.6)
style.report_overlaps(fig, "schematic")
fig.savefig(OUT)
print("wrote", OUT, "size %.0f x %.0f mm" % (FW / MM, FH / MM))
