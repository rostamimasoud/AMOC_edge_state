"""Common style of the figures (sans-serif 5 to 7 pt, widths 88 or 180 mm, RGB, vector output)."""
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

MM = 1 / 25.4
WIDE, SINGLE = 180 * MM, 88 * MM
# colours: blue on state, vermilion off state, dark grey edge state (colour-blind safe; on and off differ by 75 grey levels)
C_ON, C_OFF, C_EDGE, C_AVG, C_LOCAL = "#1b4f93", "#e5706a", "#2b2b2b", "#7a7a7a", "#e8a33d"
# lines of half the record lengths (years), one style and one label form in every figure
RECORDS = (("RAPID", 19), ("GLORYS12", 33), ("ORAS5", 68), ("SST", 150))
REC_LINE = dict(color="0.45", lw=0.8, ls=(0, (2, 1.5)))
REC_TEXT = dict(fontsize=6.5, color="0.3")
rec_label = lambda name: "\u00bd " + name

def setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 6.5, "legend.frameon": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45, "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8, "lines.linewidth": 1.3, "lines.markersize": 5.0, "lines.markeredgewidth": 0.9,
        "errorbar.capsize": 0, "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True,
        "figure.dpi": 300, "savefig.dpi": 600, "savefig.format": "pdf", "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic",
        "mathtext.bf": "Nimbus Sans:bold", "mathtext.sf": "Nimbus Sans", "mathtext.fallback": "stixsans",
    })

def pow10_labels(ax, axis, exps, fs=7.0, fe=6.0, pad=1.5):
    """tick labels 10^n with the exponent at fe pt (mathtext would set it at 0.7 fs, below the 5 pt minimum in print)"""
    from matplotlib.transforms import offset_copy, blended_transform_factory
    vals = [10.0 ** e for e in exps]
    if axis == "x":
        ax.set_xticks(vals); ax.set_xticklabels([""] * len(vals)); ax.xaxis.set_minor_formatter(plt.NullFormatter())
        tr = offset_copy(ax.get_xaxis_transform(), fig=ax.figure, y=-(3.0 + pad), units="points")
        for v, e in zip(vals, exps):
            t = ax.text(v, 0, "10", transform=tr, fontsize=fs, ha="right", va="top")
            ax.annotate(("%d" % e).replace("-", "\u2212"), (1, 1), xycoords=t, xytext=(0.3, -0.6), textcoords="offset points",
                        fontsize=fe, ha="left", va="center")      # centre of the exponent at the top of "10": a superscript
    else:
        ax.set_yticks(vals); ax.set_yticklabels([""] * len(vals)); ax.yaxis.set_minor_formatter(plt.NullFormatter())
        side = 1 if ax.yaxis.get_ticks_position() == "right" else 0
        tr = offset_copy(ax.get_yaxis_transform(), fig=ax.figure, x=(3.0 + pad + 6.5) * (1 if side else -1), units="points")
        for v, e in zip(vals, exps):
            t = ax.text(side, v, "10", transform=tr, fontsize=fs, ha="right", va="center")
            ax.annotate(("%d" % e).replace("-", "\u2212"), (1, 1), xycoords=t, xytext=(0.3, -0.6), textcoords="offset points",
                        fontsize=fe, ha="left", va="center")


def panel_label(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def report_overlaps(fig, name="figure", pad=0.5):
    """Print texts that overlap other texts, markers or line vertices (display coordinates, after a full draw).
    Texts on rendered images are checked against each other only; the content of an image is not seen."""
    import itertools
    import matplotlib.text as mtext
    import matplotlib.lines as mlines
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    drawn = set(); orig = mtext.Text.draw
    def rec(self, renderer, *a, **k):
        drawn.add(id(self)); return orig(self, renderer, *a, **k)
    mtext.Text.draw = rec
    try:
        canvas = FigureCanvasAgg(fig); canvas.draw(); r = canvas.get_renderer()
    finally:
        mtext.Text.draw = orig
    texts = [t for t in fig.findobj(mtext.Text) if id(t) in drawn and t.get_visible() and t.get_text().strip() and t.get_alpha() != 0]
    boxes = [mtext.Text.get_window_extent(t, r).expanded(1.0, 1.0) for t in texts]   # text only, without annotation leaders
    shrink = lambda b: b.padded(-pad)
    found = 0
    for (i, a), (j, b) in itertools.combinations(enumerate(boxes), 2):
        if shrink(a).overlaps(shrink(b)):
            found += 1
            print("  OVERLAP text/text in %s: %r <-> %r" % (name, texts[i].get_text()[:40], texts[j].get_text()[:40]))
    for ln in fig.findobj(mlines.Line2D):
        if not ln.get_visible() or ln.axes is None:
            continue
        xy = ln.get_xydata()
        if len(xy) == 0:
            continue
        try:
            pts = ln.get_transform().transform(xy)
        except Exception:
            continue
        if len(pts) > 1 and ln.get_linestyle() not in ("None", "", " "):
            seg = [pts[0]]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                n = int(max(abs(p1 - p0).max() / 2.0, 1))
                seg.extend(p0 + (p1 - p0) * k / n for k in range(1, n + 1))
            pts = np.array(seg)
        clip = ln.axes.bbox
        inside_ax = (pts[:, 0] >= clip.x0) & (pts[:, 0] <= clip.x1) & (pts[:, 1] >= clip.y0) & (pts[:, 1] <= clip.y1)
        pts = pts[inside_ax] if ln.get_clip_on() else pts
        for t, b in zip(texts, boxes):
            bb = shrink(b)
            hit = (pts[:, 0] > bb.x0) & (pts[:, 0] < bb.x1) & (pts[:, 1] > bb.y0) & (pts[:, 1] < bb.y1)
            if hit.any():
                found += 1
                print("  OVERLAP text/line in %s: %r over a line or marker (%s, %d points)" % (name, t.get_text()[:40], ln.get_label()[:20], int(hit.sum())))
    print("%s: %d overlaps" % (name, found))
    return found
