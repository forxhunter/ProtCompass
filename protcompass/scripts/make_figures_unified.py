"""The four data figures in one style: Figure 2, Figure 3, Figure 4 and the residue-ranking figure.

Same data and values as the scripts of the earlier figure layout (make_figure2_symmetric.py, make_figures_paper.py,
paper/scripts/plot_residue_rankings.py). What is unified:
  - one canvas width (6.6 in) for every figure, cropped only vertically, so text has the same printed size in all four;
  - one set of font sizes (row labels 6, encoder names 5.6, numeric ticks 6, axis labels 6.5, legends 5.8, panel
    letters 10 bold) and one font family;
  - one colour style, taken from Figure 1: muted slate teal (probe scores), terracotta (downstream scores, repair
    detections), indigo blue / terracotta / purple (declared class as name colour; blue / terracotta also for the
    measured input group) and cool greys; the colours differ by role and share one saturation and lightness range;
  - one layout grammar: full box on heat maps, bottom spine only on dot plots, frameless legends below the panels,
    hatched cells for missing values.
No text is drawn inside a figure other than axis labels, tick labels, legends and panel letters.

  python scripts/make_figures_unified.py     # from protcompass/; writes Figure2, Figure3, Figure4 and
                                             # residue_rankings (.png and .pdf) to <repository>/figures/
"""
import os as _os  # release: repository root, override with the PROTCOMPASS_ROOT environment variable
PROTCOMPASS_ROOT = _os.environ.get("PROTCOMPASS_ROOT") or _os.path.abspath(
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../.."))
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import make_panels_original_style as P    # noqa: E402  (palettes, audit(), DISP, declared())
import make_figure2_symmetric as S        # noqa: E402  (Figure 2 matrix from the symmetric rerun)

ROOT = Path(PROTCOMPASS_ROOT) / "protcompass"
MS = ROOT / "paper"                       # holds generated/contact_task.tex and generated/masif_task.tex
OUT = Path(PROTCOMPASS_ROOT) / "figures"  # overwritten on each run

# Composition-and-length reference scores (last row of the full downstream table); checked against scores2_wide.csv.
REF_TABLE = {"ec_classification": 0.086, "go_mf": 0.227, "go_bp": 0.274, "subcellular_localization": 0.470,
             "remote_homology": 0.071, "solubility": 0.588, "membrane_soluble": 0.779, "stability": 0.090,
             "fluorescence": 0.362, "ppi_affinity": 0.091}
# Follow-up outcome of the seven pairs that pass the repair rule (chain-disjoint PPI folds; mutation-feature controls).
RETAINED, CHAIN, FLOOR = "retained", "chain", "floor"
FOLLOW = {("stability", "amino-acid composition"): RETAINED,
          ("solubility", "amino-acid composition"): RETAINED,
          ("fluorescence", "amino-acid composition"): FLOOR,
          ("fluorescence", "burial and packing"): FLOOR,
          ("ppi_affinity", "secondary structure content"): CHAIN,
          ("ppi_affinity", "contact order"): CHAIN,
          ("ppi_affinity", "size"): CHAIN}
FOLLOW_MARK = {RETAINED: r"$\checkmark$", CHAIN: r"$\dagger$", FLOOR: r"$\ddagger$"}
GROUP_ORDER = [[("stability", "amino-acid composition"), ("solubility", "amino-acid composition")],
               [("fluorescence", "amino-acid composition"), ("fluorescence", "burial and packing")],
               [("ppi_affinity", "secondary structure content"), ("ppi_affinity", "contact order"),
                ("ppi_affinity", "size")]]

# ---- shared style --------------------------------------------------------------------------------------------------
W = 6.6                                   # canvas width in inches, identical for every figure
FS_ROW, FS_ENC, FS_NUM, FS_AX, FS_LEG, FS_LETTER = 6.0, 5.6, 6.0, 6.5, 6.5, 10   # subscripts at 6.5 pt are 4.55 pt
# Palette taken from Figure 1 (2026-11-30). Classes use the colours of its encoder boxes: indigo for sequence-based,
# teal for structure-based, lavender purple for multimodal. Each data figure takes the colour of the Figure 1 panel it
# reports: teal for structural probing (Figure 2), terracotta for downstream tasks (Figure 3), purple for the erasure
# and restoration analysis (Figure 4). Greys carry everything that is not a result.
INK, MUTED, GRID = "#2a2e3a", "#6b6f7b", "#e4e6ea"
TEAL = LinearSegmentedColormap.from_list("probe_teal", ["#f6faf9", "#d5e8e5", "#9ec7c1", "#5c938d", "#2b5753"], N=256)
ROSE = LinearSegmentedColormap.from_list("terracotta", ["#fdf7f3", "#f4dcd0", "#e0aa99", "#bb6a5e", "#7b3b33"], N=256)
GROUP_COLOR = {"seq": "#4a5c9e", "struct": "#4f8a84", "multi": "#8a6fb8"}
PURPLE, PURPLE_DARK, PURPLE_MID, PURPLE_TINT = "#7f65b0", "#4b3a73", "#c6b9e2", "#efebf7"
DETECT, SIGN_ONLY, BELOW = PURPLE, "#cdbfe6", "#8c8f96"
ABOVE_MDE = "#b9a9dc"                     # Figure 4A: above the MDE without passing the erasure rule
DETERMINED_COLOR = {True: "#7a7e8b", False: "#d9dbe0"}   # row strip of Figure 2: determined by coordinates / not
MEASURED = {False: GROUP_COLOR["seq"], True: GROUP_COLOR["struct"]}   # sequence-only / coordinate-reading
MEASURED_LABEL = {False: "Sequence-only", True: "Coordinate-reading"}
DECLARED_LABEL = {"seq": "Sequence-based", "struct": "Structure-based", "multi": "Multimodal"}
CELL = 0.143                              # heat-map cell width in inches, shared by Figures 2 and 3
ROW = 0.165                               # row height in inches, shared by all figures
HEAT_RIGHT = 6.0                          # right edge of every heat map; the colour bar starts at 6.08
TASK_NAME = {"ec_classification": "EC", "go_mf": "GO-MF", "go_bp": "GO-BP",
             "subcellular_localization": "Localization", "remote_homology": "Homology", "solubility": "Solubility",
             "membrane_soluble": "Membrane", "stability": "Stability", "fluorescence": "Fluorescence",
             "ppi_affinity": "PPI affinity"}
TASKS = list(TASK_NAME)

for _f in Path("/usr/share/fonts/truetype/lato").glob("Lato-*.ttf"):   # Lato where installed, else DejaVu Sans
    font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({"font.size": FS_NUM, "font.family": "sans-serif", "font.sans-serif": ["Lato", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Lato", "mathtext.it": "Lato:italic",
                     "mathtext.bf": "Lato:bold", "mathtext.fallback": "stixsans",
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "hatch.linewidth": 0.5, "hatch.color": "#9a9da6",
                     "legend.fontsize": FS_LEG, "legend.frameon": False})


def canvas(height):
    return plt.figure(figsize=(W, height))


def axes_in(fig, left, bottom, width, height, **kw):
    """Axes placed in inches from the lower-left corner of the canvas."""
    _, H = fig.get_size_inches()
    return fig.add_axes([left / W, bottom / H, width / W, height / H], **kw)


def letter(fig, ax, s, x_in=0.04):
    """Panel letter at a fixed distance from the left canvas edge, level with the top of the panel."""
    _, H = fig.get_size_inches()
    fig.text(x_in / W, ax.get_position().y1 + 0.04 / H, s, fontsize=FS_LETTER, fontweight="bold", ha="left",
             va="bottom")


def legend_in(fig, handles, x_in, y_in, ncol=1, title=None, **kw):
    """Frameless legend whose upper-left corner is at (x_in, y_in) inches."""
    _, H = fig.get_size_inches()
    opts = dict(loc="upper left", bbox_to_anchor=(x_in / W, y_in / H), ncol=ncol, title=title,
                title_fontsize=FS_LEG, handletextpad=0.5, columnspacing=1.4, labelspacing=0.35, borderaxespad=0,
                borderpad=0, alignment="left")
    opts.update(kw)
    return fig.legend(handles=handles, **opts)


def dot_axes(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0, labelsize=FS_ROW)
    ax.tick_params(axis="x", labelsize=FS_NUM, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def heat_axes(ax):
    ax.tick_params(axis="y", labelsize=FS_ROW, length=0)
    ax.tick_params(axis="x", labelsize=FS_ENC, length=1.5, color=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)


def encoder_ticks(ax, encoders):
    ax.set_xticks(range(len(encoders)))
    ax.set_xticklabels([P.DISP.get(e, e) for e in encoders], rotation=60, ha="right", rotation_mode="anchor",
                       fontsize=FS_ENC)
    for t, e in zip(ax.get_xticklabels(), encoders):
        t.set_color(GROUP_COLOR[P.declared(e)])


def hatch_missing(ax, values):
    """Missing cells are hatched; values is laid out as drawn (rows on y, columns on x)."""
    for (j, i) in zip(*np.where(~np.isfinite(values))):
        ax.add_patch(mpatches.Rectangle((i - 0.5, j - 0.5), 1, 1, facecolor="white", edgecolor="#9a9da6",
                                        hatch="//////", linewidth=0))


def colorbar(fig, im, ax, label, ticks):
    pos = ax.get_position()
    cax = fig.add_axes([(HEAT_RIGHT + 0.08) / W, pos.y0, 0.075 / W, pos.height])
    cb = fig.colorbar(im, cax=cax, ticks=ticks)
    cb.ax.tick_params(labelsize=FS_NUM, length=2)
    cb.set_label(label, fontsize=FS_AX)
    cb.outline.set_linewidth(0.6)


H_DECLARED = [Line2D([], [], ls="", marker=r"$\mathrm{Aa}$", ms=7.5, mec=GROUP_COLOR[k], mfc=GROUP_COLOR[k], mew=0.1,
                     label=DECLARED_LABEL[k]) for k in ("seq", "struct", "multi")]
H_MISSING = mpatches.Patch(facecolor="white", edgecolor="#9a9da6", hatch="//////", linewidth=0.5,
                           label="Not evaluated")


def save(fig, stem):
    """Crop vertically to the drawn content; the width stays W so every figure prints at the same scale."""
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    assert tb.x0 >= -0.005 and tb.x1 <= W + 0.005, f"{stem}: content leaves the canvas ({tb.x0:.2f}, {tb.x1:.2f})"
    box = Bbox([[0, tb.y0 - 0.03], [W, tb.y1 + 0.03]])
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=600, bbox_inches=box)
    plt.close(fig)
    print(f"wrote {stem}.png / .pdf  ({W:.1f} x {box.height:.2f} in)")


# ---- Figure 2 ------------------------------------------------------------------------------------------------------
IIP_DETERMINED = ["I1", "I2", "I3", "I6", "I7", "I8"]     # every label of the group is determined by the coordinates
IIP_OPEN = ["I4", "I5", "I9"]                              # accessibility, B-factor and fold architecture are not


def heat_block(fig, n_ref, n_enc, bottom, n_rows):
    """Reference columns on the left, encoder columns on the right; the same geometry in Figures 2 and 3."""
    left = HEAT_RIGHT - CELL * n_enc
    w_ref, gap = CELL * n_ref, 0.9 * CELL
    ax0 = axes_in(fig, left - gap - w_ref, bottom, w_ref, ROW * n_rows)
    ax = axes_in(fig, left, bottom, CELL * n_enc, ROW * n_rows)
    return ax0, ax


def reference_ticks(ax, labels):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", rotation_mode="anchor", color=MUTED, style="italic",
                       fontsize=FS_ENC)


def group_strip(fig, ax, uses, n_seq):
    """Measured input group as a colour strip above the encoder columns, split where the heat map is split."""
    pos = ax.get_position()
    _, H = fig.get_size_inches()
    axs = fig.add_axes([pos.x0, pos.y1 + 0.035 / H, pos.width, 0.05 / H])
    axs.imshow(uses.values.astype(int)[None, :], cmap=ListedColormap([MEASURED[False], MEASURED[True]]),
               aspect="auto", vmin=0, vmax=1, interpolation="nearest")
    axs.axvline(n_seq - 0.5, color="white", linewidth=2.5)
    axs.set_xticks([]); axs.set_yticks([])
    for s in axs.spines.values():
        s.set_visible(False)


def colorbar_at(fig, im, ax, label, ticks):
    pos = ax.get_position()
    cax = fig.add_axes([(HEAT_RIGHT + 0.1) / W, pos.y0, 0.07 / W, pos.height])
    cb = fig.colorbar(im, cax=cax, ticks=ticks)
    cb.ax.tick_params(labelsize=FS_NUM, length=1.5, color=MUTED)
    cb.set_label(label, fontsize=FS_AX)
    cb.outline.set_visible(False)


def legend_row(fig, groups, y_in, x0=1.0, gap=0.3):
    """Titled legends side by side, one per encoded quantity, starting at x0 inches."""
    fig.canvas.draw()
    x = x0
    for title, handles in groups:
        lg = legend_in(fig, handles, x, y_in, title=title)
        x += lg.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi + gap


H_MEASURED = [Line2D([], [], color=MEASURED[k], lw=3, solid_capstyle="butt", label=MEASURED_LABEL[k])
              for k in (False, True)]


def fig2():
    fam, _ = S.matrix()
    uses = P.audit()
    encs = [s for s in fam.index if not s.startswith("ref_") and s in uses.index]
    assert len(encs) == 34, len(encs)
    # columns grouped by measured input, as in Figure 3; inside a group, by mean probe score
    seq = sorted([e for e in encs if not uses[e]], key=lambda e: -fam.loc[e].mean())
    crd = sorted([e for e in encs if uses[e]], key=lambda e: -fam.loc[e].mean())
    order = seq + crd
    iips = IIP_DETERMINED + IIP_OPEN
    rows = [{"I5": "B-factor"}.get(i, P.IIP_SHORT[i].replace("\n", " ").replace("/ ", "/")) for i in iips]

    fig = canvas(3.3)
    ax0, ax = heat_block(fig, 2, len(order), 1.3, len(iips))
    floors = np.vstack([fam.loc[S.SEQ_FLOORS, iips].max().values, fam.loc[S.ALL_FLOORS, iips].max().values]).T
    ax0.imshow(floors, cmap=TEAL, aspect="auto", vmin=0.05, vmax=0.95, interpolation="nearest")
    reference_ticks(ax0, ["Best sequence floor", "Best of ten floors"])
    ax0.set_yticks([])
    heat_axes(ax0)

    vals = fam.loc[order, iips].values.T
    im = ax.imshow(vals, cmap=TEAL, aspect="auto", vmin=0.05, vmax=0.95, interpolation="nearest")
    hatch_missing(ax, vals)
    encoder_ticks(ax, order)
    ax.set_yticks([])
    heat_axes(ax)
    ax.axvline(len(seq) - 0.5, color="white", linewidth=2.5)
    for a in (ax0, ax):
        a.axhline(len(IIP_DETERMINED) - 0.5, color="white", linewidth=2.5)
    group_strip(fig, ax, uses[order], len(seq))

    # row strip: determined by the input coordinates or not; the row labels sit on it
    pos = ax0.get_position()
    _, H = fig.get_size_inches()
    axr = fig.add_axes([pos.x0 - 0.1 / W, pos.y0, 0.045 / W, pos.height])
    det = np.array([i in IIP_DETERMINED for i in iips])
    axr.imshow(det.astype(int)[:, None], cmap=ListedColormap([DETERMINED_COLOR[False], DETERMINED_COLOR[True]]),
               aspect="auto", vmin=0, vmax=1, interpolation="nearest")
    axr.axhline(len(IIP_DETERMINED) - 0.5, color="white", linewidth=2.5)
    axr.set_xticks([]); axr.set_yticks(range(len(iips))); axr.set_yticklabels(rows)
    heat_axes(axr)
    colorbar_at(fig, im, ax, "Probe score", [0.2, 0.4, 0.6, 0.8])
    h_det = [mpatches.Patch(color=DETERMINED_COLOR[True], label="Determined by coordinates"),
             mpatches.Patch(color=DETERMINED_COLOR[False], label="Not determined")]
    legend_row(fig, [("Input", H_MEASURED), ("Class", H_DECLARED), ("Label", h_det + [H_MISSING])], 0.5)
    save(fig, "Figure2")


# ---- Figure 3 ------------------------------------------------------------------------------------------------------
def fig3():
    wall = pd.read_csv(ROOT / "extract" / "scores2_wide.csv", index_col=0)
    variants = pd.read_csv(ROOT / "extract" / "ref_variants" / "scores2_wide.csv", index_col=0)
    ref = wall.loc["ref_composition", TASKS]
    dip = variants.loc["ref_comp_dipeptide", TASKS]
    assert np.allclose(variants.loc["ref_composition", TASKS].values, ref.values, atol=5e-4)
    w = wall.drop(index="ref_composition")[TASKS]
    assert len(w) == 34, len(w)
    for t in TASKS:
        assert round(float(ref[t]), 3) == REF_TABLE[t], (t, ref[t])
    uses = P.audit().reindex(w.index).fillna(True).astype(bool)
    rank = w.rank(ascending=False).mean(axis=1)
    idx = list(rank[~uses].sort_values().index) + list(rank[uses].sort_values().index)
    w = w.loc[idx]
    lo, hi = w.min(), w.max()
    norm = (w - lo) / (hi - lo)                                  # encoder colours scaled within task
    refs = pd.concat([ref, dip], axis=1)
    refs_norm = refs.sub(lo, axis=0).div(hi - lo, axis=0).clip(0, 1)   # a reference above every encoder is darkest
    near = (ref - w.median()).abs() <= 0.02

    fig = canvas(3.3)
    ax0, ax = heat_block(fig, 2, len(w), 1.3, len(TASKS))
    ax0.imshow(refs_norm.values, cmap=ROSE, aspect="auto", vmin=0, vmax=1, interpolation="nearest")
    rows = [i for i, t in enumerate(TASKS) if near[t]]
    ax0.scatter([0] * len(rows), rows, s=7, color=INK, edgecolor="white", linewidth=0.4, zorder=3)
    ax0.set_yticks(range(len(TASKS))); ax0.set_yticklabels([TASK_NAME[t] for t in TASKS])
    reference_ticks(ax0, ["Composition + length", "+ Dipeptides"])
    heat_axes(ax0)

    n_seq = int((~uses.loc[idx]).sum())
    im = ax.imshow(norm.values.T, cmap=ROSE, aspect="auto", vmin=0, vmax=1, interpolation="nearest")
    hatch_missing(ax, w.values.T)
    ax.axvline(n_seq - 0.5, color="white", linewidth=2.5)
    ax.set_yticks([])
    encoder_ticks(ax, idx)
    heat_axes(ax)
    group_strip(fig, ax, uses.loc[idx], n_seq)
    colorbar_at(fig, im, ax, "Score, scaled within task", [0, 0.2, 0.4, 0.6, 0.8, 1.0])

    h_near = Line2D([], [], ls="", marker="o", ms=3, mfc=INK, mec="white", mew=0.4,
                    label="Within 0.02 of encoder median")
    legend_row(fig, [("Input", H_MEASURED), ("Class", H_DECLARED),
                     ("Reference", [h_near] + ([H_MISSING] if np.isnan(w.values).any() else []))], 0.5)
    save(fig, "Figure3")
    print("fig3 check: reference within 0.02 of the encoder median on", [t for t in TASKS if near[t]])
    print("fig3 check: encoders above the dipeptide reference",
          {t: int((w[t] > dip[t]).sum()) for t in ("ec_classification", "stability", "fluorescence", "ppi_affinity")})


# ---- Figure 4 ------------------------------------------------------------------------------------------------------
def _screen(ax):
    """Panel A: the erasure effect against the sham per task and property, with the MDE and the reachable range."""
    from exclusion_bounds import load, mde, reachable_at_property_rank
    v2 = load("erasure_v2*.csv"); ctrl = load("erasure_control*.csv")
    cond = v2[(v2.arm == "conditional") & v2.erasure_ok.fillna(False)]
    reach, _ = reachable_at_property_rank(ctrl, cond)
    rows = [dict(task=t, concept=c, n=len(g), eff=g.effect.mean(), sd=g.effect.std())
            for (t, c), g in cond.groupby(["task", "concept"])]
    d = pd.DataFrame(rows); d["mde"] = [mde(r.sd, r.n) for r in d.itertuples()]
    # every task with a finite MDE is drawn; a task whose positive control lost nothing (EC) has no reachable bar
    keep = [t for t in d.task.unique() if t in reach.index and np.isfinite(d[d.task == t].mde.max())]
    keep = sorted(keep, key=lambda x: -reach[x])
    assert len(keep) == 10, keep
    V = pd.read_csv(ROOT / "erasure" / "named_pair_verdicts_full.csv")
    ruled = set(zip(V[V.named_by_effect_rule].task, V[V.named_by_effect_rule].concept))
    assert len(ruled) == 8, ruled                                # the eight pairs of the sham-referenced rule
    labels = []
    for i, t in enumerate(keep):
        g = d[d.task == t]; bound, r = g.mde.max(), reach[t]
        if r > 0:
            ax.barh(i, r, height=0.62, color=PURPLE_TINT, zorder=1)
        ax.barh(i, bound, height=0.62, color=PURPLE_MID, zorder=2)
        ax.plot([bound, bound], [i - 0.31, i + 0.31], color=PURPLE_DARK, lw=0.9, zorder=3, solid_capstyle="butt")
        for row in g.itertuples():
            if (t, row.concept) in ruled:
                assert row.eff > bound, (t, row.concept)         # a ruled pair is always above the MDE here
                ax.scatter(row.eff, i, s=17, facecolor=PURPLE_DARK, edgecolor=PURPLE_DARK, linewidth=1.0, zorder=6, clip_on=False)
            elif row.eff > bound:
                ax.scatter(row.eff, i, s=14, facecolor=ABOVE_MDE, edgecolor="white", linewidth=0.5, zorder=5,
                           clip_on=False)
            else:
                ax.scatter(row.eff, i, s=13, facecolor="white", edgecolor=BELOW, linewidth=0.8, zorder=4,
                           clip_on=False)
        labels.append(f"{TASK_NAME[t]} (n={int(g.n.max())})")
    ax.set_yticks(range(len(keep))); ax.set_yticklabels(labels)
    ax.set_ylim(-0.7, len(keep) - 0.3); ax.invert_yaxis()
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel(r"Sham-referenced erasure effect ($\Delta_{\rm sham}$)", fontsize=FS_AX)
    dot_axes(ax)
    return [mpatches.Patch(facecolor=PURPLE_MID, edgecolor=PURPLE_DARK, linewidth=0.6,
                           label="Minimum detectable effect (MDE)"),
            mpatches.Patch(color=PURPLE_TINT, label="Reachable range"),
            Line2D([], [], marker="o", ls="", ms=4, mfc=PURPLE_DARK, mec=PURPLE_DARK, mew=1.0, label="Passes erasure rule"),
            Line2D([], [], marker="o", ls="", ms=4, mfc=ABOVE_MDE, mec=ABOVE_MDE, label="Above MDE"),
            Line2D([], [], marker="o", ls="", ms=3.6, mfc="white", mec=BELOW, mew=0.8, label="Below MDE")]


# repair-rule outcome: colour and fill both change, so the three states survive greyscale printing
RULE_STYLE = {"pass": (DETECT, dict(mfc=DETECT, mec=DETECT, mew=0.8, fillstyle="full")),
              "sign": (DETECT, dict(mfc=DETECT, mec=DETECT, mew=0.8, fillstyle="left", markerfacecoloralt="white")),
              "fail": (BELOW, dict(mfc="#cdd0d6", mec=BELOW, mew=0.8, fillstyle="full"))}


def _attribution(ax):
    """Panel B: effect against each null and the repair contrast; follow-up outcome on a right-hand axis."""
    V = pd.read_csv(ROOT / "erasure" / "named_pair_verdicts_full.csv")
    C = pd.read_csv(ROOT / "erasure" / "named_pair_cells_full.csv")
    comp = V.concept == "amino-acid composition"
    V = V[(V.named_by_effect_rule) | (V.passes_R_rule) | (comp & V.passes_R_sign)].copy()
    passed = set(zip(V[V.passes_R_rule].task, V[V.passes_R_rule].concept))
    assert passed == set(FOLLOW), passed                      # exactly the seven candidates
    first = [p for grp in GROUP_ORDER for p in grp]
    rest = V[[(t, c) not in passed for t, c in zip(V.task, V.concept)]].sort_values("R_null", ascending=False)
    V = V.set_index(["task", "concept"]).loc[first + list(zip(rest.task, rest.concept))].reset_index()

    short = {"amino-acid composition": "composition", "burial and packing": "burial/packing",
             "secondary structure content": "sec. structure", "global shape": "global shape",
             "contact order": "contact order", "size": "size"}
    task = dict(TASK_NAME, ppi_affinity="PPI")
    ax.axhspan(-0.5, len(GROUP_ORDER[0]) - 0.5, color=PURPLE_TINT, zorder=0, lw=0)   # locates the retained pairs; encodes no value
    for b in np.cumsum([len(g) for g in GROUP_ORDER]):
        ax.axhline(b - 0.5, color="#b9bcc4", lw=0.5, ls=(0, (2, 2)), zorder=1)
    labels, marks = [], []
    for i, r in V.iterrows():
        g = C[(C.task == r.task) & (C.concept == r.concept)]
        se = g.R_null.std() / np.sqrt(len(g)) if len(g) > 1 else 0.0
        ax.scatter(r.eff_sham, i, s=16, facecolor="white", edgecolor=BELOW, linewidth=0.8, zorder=3)
        ax.scatter(r.eff_null, i, s=14, marker="D", color="#cdd0d6", edgecolor=BELOW, linewidth=0.5, zorder=3)
        col, style = RULE_STYLE["pass" if r.passes_R_rule else ("sign" if r.passes_R_sign else "fail")]
        ax.errorbar(r.R_null, i, xerr=1.96 * se, fmt="o", ms=4.2, ecolor=col, elinewidth=0.8, capsize=1.5,
                    zorder=4, **style)
        labels.append(f"{task[r.task]} / {short.get(r.concept, r.concept)}"
                      f"{' +' if r.passes_R_rule and not r.named_by_effect_rule else ''} ({int(r.pos_null)}/{int(r.n)})")
        marks.append(FOLLOW_MARK.get(FOLLOW.get((r.task, r.concept)), ""))
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    ax.set_yticks(range(len(V))); ax.set_yticklabels(labels)
    ax.set_ylim(-0.7, len(V) - 0.3); ax.invert_yaxis()
    ax.set_xticks([-0.05, 0.0, 0.05, 0.10])
    ax.set_xlabel("Change in score", fontsize=FS_AX)
    dot_axes(ax)
    axr = ax.secondary_yaxis("right")                             # follow-up outcome as right-hand tick labels
    axr.set_yticks(range(len(V))); axr.set_yticklabels(marks, fontsize=7.5)
    axr.tick_params(axis="y", length=0, pad=3)
    axr.spines["right"].set_visible(False)

    h_rule = [Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=BELOW, label=r"$\Delta_{\rm sham}$"),
              Line2D([], [], marker="D", ls="", ms=3.5, color="#cdd0d6", mec=BELOW, label=r"$\Delta_{\rm var}$"),
              Line2D([], [], marker="o", ls="", ms=4.2, label=r"$R_{\rm var}$: passes", **RULE_STYLE["pass"][1]),
              Line2D([], [], marker="o", ls="", ms=4.2, label=r"$R_{\rm var}$: sign only", **RULE_STYLE["sign"][1]),
              Line2D([], [], marker="o", ls="", ms=4.2, label=r"$R_{\rm var}$: fails", **RULE_STYLE["fail"][1])]
    follow = [(FOLLOW_MARK[RETAINED], "Retained"),
              (FOLLOW_MARK[CHAIN], "Fails chain-disjoint folds"),
              (FOLLOW_MARK[FLOOR], "Below 0.02 threshold"),
              (r"$+$", "Restoration rule only")]
    h_follow = [Line2D([], [], ls="", marker=m, ms=5.5, mec=INK, mfc=INK, mew=0.2, label=l) for m, l in follow]
    return h_rule, h_follow


def fig4():
    fig = canvas(3.7)
    bottom, height = 1.45, ROW * 11
    axA = axes_in(fig, 1.0, bottom, 1.7, height)
    axB = axes_in(fig, 4.72, bottom, 1.62, height)
    hA = _screen(axA)
    h_rule, h_follow = _attribution(axB)
    letter(fig, axA, "A"); letter(fig, axB, "B", x_in=2.86)
    y = bottom - 0.47
    legend_in(fig, hA, 0.25, y)
    legend_in(fig, h_rule, 2.95, y, title="Initial screen")
    legend_in(fig, h_follow, 4.6, y, title="Follow-up controls")
    save(fig, "Figure4")


# ---- residue-level rankings ----------------------------------------------------------------------------------------
def _read_table(name):
    rows = {}
    for line in (MS / "generated" / name).read_text().splitlines():
        cells = [s.strip().replace("$", "") for s in line.split("&")]
        if len(cells) == 5 and cells[1] in ("yes", "no"):
            rows[cells[0]] = (cells[1], float(cells[2]), int(cells[3]), float(cells[4].replace("\\", "").strip()))
    return rows


def fig_residue():
    contact, interface = _read_table("contact_task.tex"), _read_table("masif_task.tex")
    names = sorted(contact.keys() & interface.keys(), key=lambda k: contact[k][3])
    assert len(names) == 13
    for k in names:
        assert contact[k][3] == interface[k][3]
    height = ROW * len(names)
    fig = canvas(3.2)
    lefts, width, bottom = (1.0, 3.9), 2.55, 0.95
    for left, data, what, s in zip(lefts, (contact, interface), ("contact", "interface"), "AB"):
        ax = axes_in(fig, left, bottom, width, height)
        for i, k in enumerate(names):
            coord, _, rank, pooled = data[k]
            color = MEASURED[coord == "yes"]
            ax.plot([pooled, rank], [i, i], color=color, lw=1.1, zorder=2)
            ax.scatter(pooled, i, s=16, marker="o", edgecolor=color, facecolor="white", linewidth=0.8, zorder=3)
            ax.scatter(rank, i, s=14, marker="D", color=color, zorder=4)
        ax.set_xlim(0.2, 34.8); ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 34])
        ax.set_xlabel(f"{what.capitalize()} prediction rank", fontsize=FS_AX)
        ax.set_ylim(len(names) - 0.4, -0.7)
        ax.set_yticks(range(len(names)))
        if s == "A":
            ax.set_yticklabels(names)
        else:
            ax.set_yticklabels([])
        dot_axes(ax)
        letter(fig, ax, s, x_in=left - (0.96 if s == "A" else 0.2))
    h = [Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=MUTED, label="Pooled mean rank"),
         Line2D([], [], marker="D", ls="", ms=3.5, color=MUTED, label="Residue-level rank"),
         Line2D([], [], color=MEASURED[False], lw=1.1, label=MEASURED_LABEL[False]),
         Line2D([], [], color=MEASURED[True], lw=1.1, label=MEASURED_LABEL[True])]
    legend_in(fig, h, 1.9, bottom - 0.47, ncol=2)
    save(fig, "residue_rankings")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or ["fig2", "fig3", "fig4", "residue"]     # optional: a subset of the four figures
    for name, f in (("fig2", fig2), ("fig3", fig3), ("fig4", fig4), ("residue", fig_residue)):
        if name in todo:
            f()
