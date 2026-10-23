"""Figure 2 as parts for a LaTeX layout: the group bars, and a kitchen per group.

One column: the bars on the left, and on the right one evaluated edit per
group, one over the other, the cells it changes framed in orange: a random
wall in an Overcooked-AI kitchen, drawn at its start, and Partition's wall at
the passage, drawn at a moment both agents stand on its left, with the blue
agent's crossing that prepares for it, as Figure 6 draws a route. The bars
are results/plot_alert_groups.py's paper figure without the OvercookedV2
group, recoloured for the recurrent IPPO policies it reports with the light
and full green of the alert-preparation figure.

    python results/plot_alert_groups_parts.py

Writes results/paper/explore/fig2_split/: a and b (each kitchen alone, no margin),
bars, overview (the parts as figure.tex sets them) and figure.tex.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results"))

import explore_notice_traces_plot as traces  # noqa: E402
import plot_alert_groups as groups_figure  # noqa: E402
import results.explore_same_edit_pairs as kitchens  # noqa: E402

#: The earlier Figure 2, an Overcooked-AI edit beside a benchmark kitchen, now
#: an exploration: the paper's Figure 2 is results/plot_alert_groups_v1maps.py,
#: which reuses this script with its own kitchens and writes results/paper/fig2/.
PARTS = ROOT / "results/paper/explore/fig2_split"
#: Figure 5's face, and its sizes as they stand on the page, in points.
FONT = ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"]
FIG5_SIZES = {"tick": 6.9, "axis": 7.2, "legend": 7.5}
#: And the furniture of its axes: error bars, gridlines, spines and ticks.
FIG5_AXES = dict(ERRORBAR=dict(ecolor="#30343B", lw=0.7, capsize=2.0),
                 GRID=dict(color="#DDE2E7", lw=0.65), SPINE="#98A1AA", TICK_LEN=2.5,
                 # Each bracket just clear of its error bars.
                 MARK_GAP=0.02,
                 # Plain numbers on the ticks, as Figures 5 and 6: the label says (%).
                 TICK_PERCENT=False)
#: The divider kitchen drawn at a moment of play rather than at the start: a
#: step of a Partition probe before its boundary, both agents on the left,
#: red low by the pots and blue at the top -- not Figure 6's own probe, so the
#: two figures show different moments.
PROBE = dict(trace="split_0_s1_r0_p10", arm="ON", step=17)
FACING_RIGHT = 2   # the cook's facing at the end of the crossing
#: Alert off and on: the Google palette's Light Green and Green, as the
#: IPPO-RNN bars of the alert-preparation figure.
COLORS = {"off": "#CEEAD6", "on": "#34A853"}
#: One kitchen per group, in the bars' order, each one of the evaluated
#: edits: (letter, layout, subcaption, the blue agent's crossing or None).
#: The random wall is drawn at the kitchen's start; the allocation-aware one
#: at PROBE, with the crossing that prepares for it, drawn as Figure 6 draws
#: a route. The OvercookedV2 kitchens are left out, as in alert_groups_noV2.
EXAMPLES = (
    ("a", "rs_v1_coord_ring_block", "Wall at a sampled cell", None),
    ("b", "split_0", "Wall at the passage",
     [(2, 1), (2, 2), (2, 3), (3, 3), (4, 3)]),
)
GROUPS = ("V1", "Structured")
#: The bars' axis labels, lettered as the kitchens beside them.
#: The groups are named under their bars; the kitchens beside them carry the
#: letter alone, so nothing is said twice.
TICKS = {"V1": "(a) Random\npermutation", "Structured": "(b) Allocation-\naware change"}
WIDTH = 3.349           # one column of the manuscript, 241 pt, so LaTeX sets it unscaled
#: The x range: the two groups sit close together, the slack at either end.
XLIM = (-0.55, 1.55)
#: The bar plot's margins, in inches: the y label and ticks on the left, a
#: sliver on the right, and under the axes the two-line group names, then the
#: key. Its top keeps room for the significance marks.
LEFT_IN, RIGHT_IN, BOTTOM_IN, KEY_IN, TOP_IN = 0.36, 0.04, 0.37, 0.24, 0.22
#: The axes a little shorter than Figure 5's 1.42 in: two groups of bars,
#: not 36, would look blown up at its height.
AXES_H = 1.15
BARS_H = TOP_IN + AXES_H + BOTTOM_IN + KEY_IN
BARS_W = 2.00           # the bar plot, leaving the kitchens a column
GAP = 0.05              # between the bars and the kitchens
CAPTION_H = 0.13        # room under a kitchen for its one-line subcaption
MAP_GAP = 0.02          # between a subcaption and the kitchen under it
#: Bar width on the page, in inches, as Figure 5's.
BAR_IN = 0.105
DPI = 320


def shapes():
    return {name: (len(kitchens.phase_grids(name)[0]), len(kitchens.phase_grids(name)[0][0]))
            for _, name, _, _ in EXAMPLES}


def tile_size(shape):
    """One tile for both kitchens: the largest at which each fits the column
    right of the bars and the two, with their subcaptions, stand no taller
    than the bars."""
    col = WIDTH - BARS_W - GAP
    stack = (BARS_H - len(EXAMPLES) * CAPTION_H - (len(EXAMPLES) - 1) * MAP_GAP
             - (HEADER_H if MAPS_HEADER else 0.0))
    return min(col / max(shape[n][1] for _, n, _, _ in EXAMPLES),
               stack / sum(shape[n][0] for _, n, _, _ in EXAMPLES))


def crossing(ax, cells):
    """The blue agent's way through the gap as Figure 6 draws a route: a
    hollow dot where it stands now, the line with its arrowhead, and the
    agent itself at the far side, facing on."""
    xy = np.asarray(cells, float)
    traces.walk(ax, xy, traces.BLUE, z=6.0)
    traces.cook(ax, xy[-1], FACING_RIGHT, 0, traces.BLUE, z=6.5)


#: Floor tints by who can reach a cell after the edit, as Figure 3 tints the
#: two sides of Partition: (shared, first agent's alone, second agent's
#: alone). None leaves the floor as rendered.
REGION_TINTS = None


def regions(grid, before):
    """Each floor cell's connected region in ``grid``, -1 off the floor, and
    the region each agent of ``before`` starts in, in reading order."""
    h, w = len(grid), len(grid[0])
    label = -np.ones((h, w), int)
    count = 0
    for y in range(h):
        for x in range(w):
            if grid[y][x] in " A" and label[y, x] < 0:
                stack, label[y, x] = [(y, x)], count
                while stack:
                    a, b = stack.pop()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        p, q = a + dy, b + dx
                        if 0 <= p < h and 0 <= q < w and grid[p][q] in " A" and label[p, q] < 0:
                            label[p, q] = count
                            stack.append((p, q))
                count += 1
    agents = [label[y, x] for y in range(h) for x in range(w) if before[y][x] == "A"]
    return label, agents


def shade(image, grid, before):
    """The render with its bare floor tinted by who can reach it in ``grid``:
    the shared tint where both agents can, an agent's own where only it can."""
    image = image.copy()
    px = kitchens.RENDER_PX
    label, agents = regions(grid, before)
    shared, *own = REGION_TINTS
    for y, x in zip(*np.nonzero(label >= 0)):
        owners = [i for i, c in enumerate(agents) if c == label[y, x]]
        if not owners:
            continue
        tint = own[owners[0]] if len(owners) == 1 else shared
        cell = image[y * px:(y + 1) * px, x * px:(x + 1) * px]
        cell[(cell == 0).all(axis=2)] = [int(tint[i:i + 2], 16) for i in (1, 3, 5)]
    return image


def kitchen(ax, name, cross, tile):
    """The kitchen before its edit, the cells the edit changes framed in
    orange. With ``cross``, drawn at PROBE, the blue agent shown by its way
    through the gap instead of where it stands."""
    before, after = kitchens.phase_grids(name)
    h, w = len(before), len(before[0])
    px = kitchens.RENDER_PX
    if cross is None:
        image = kitchens.sharp_frame(name, 0)
        if REGION_TINTS:
            image = shade(image, after, before)
    else:
        record = json.loads((traces.TRACES / f"{PROBE['trace']}.json").read_text())
        image = traces.boundary_frame(record, PROBE["arm"], partner=False,
                                      step=PROBE["step"], cooks_at=PROBE["step"])
    ax.imshow(image, interpolation="none", extent=(0, w * px, h * px, 0))
    # The trajectory module sizes its strokes by the tile.
    traces.TILE_IN, traces.PT = tile, tile * 72
    if cross is not None:
        crossing(ax, cross)
    for y, (ra, rb) in enumerate(zip(before, after)):
        for x, (was, now) in enumerate(zip(ra, rb)):
            if was != now:
                traces.outline(ax, x, y)
    ax.set_xlim(0, w * px)
    ax.set_ylim(h * px, 0)
    ax.axis("off")


def draw_kitchens(shape, tile):
    for key, name, _, cross in EXAMPLES:
        h, w = shape[name]
        fig = plt.figure(figsize=(w * tile, h * tile))
        kitchen(fig.add_axes((0, 0, 1, 1)), name, cross, tile)
        fig.savefig(PARTS / f"{key}.pdf")
        fig.savefig(PARTS / f"{key}.png", dpi=DPI)
        plt.close(fig)
        print("figure ->", PARTS / f"{key}.png")


def overview(shape, tile):
    """The saved parts at their own sizes, where figure.tex sets them."""
    keys = [key for key, _, _, _ in EXAMPLES]
    part = {k: mpimg.imread(PARTS / f"{k}.png") for k in ["bars", *keys]}
    bars_h = part["bars"].shape[0] / part["bars"].shape[1] * BARS_W
    fig = plt.figure(figsize=(WIDTH, bars_h))

    def place(k, x, y, w, h):
        ax = fig.add_axes((x / WIDTH, y / bars_h, w / WIDTH, h / bars_h))
        ax.imshow(part[k], interpolation="none")
        ax.axis("off")

    col_w = WIDTH - BARS_W - GAP
    bars_x, col_x = (col_w + GAP, 0.0) if MAPS_LEFT else (0.0, BARS_W + GAP)
    place("bars", bars_x, 0, BARS_W, bars_h)
    stack = (sum(shape[n][0] * tile + CAPTION_H for _, n, _, _ in EXAMPLES)
             + MAP_GAP * (len(EXAMPLES) - 1))
    if MAPS_HEADER:
        stack += HEADER_H
    y = (bars_h + stack) / 2
    if MAPS_HEADER:
        fig.text((col_x + col_w / 2) / WIDTH, y / bars_h, MAPS_HEADER, ha="center", va="top",
                 fontsize=7.0)
        y -= HEADER_H
    for key, name, caption, _ in EXAMPLES:
        h, w = shape[name]
        y -= h * tile
        place(key, col_x + (col_w - w * tile) / 2, y, w * tile, h * tile)
        # The subcaption under its kitchen, as LaTeX sets it.
        fig.text((col_x + col_w / 2) / WIDTH, (y - 0.03) / bars_h,
                 f"({key}) {caption}", ha="center", va="top",
                 fontsize=7.0, linespacing=1.1)
        y -= CAPTION_H + MAP_GAP
    fig.savefig(PARTS / "overview.png", dpi=DPI)
    plt.close(fig)
    print("figure ->", PARTS / "overview.png")


#: The bars' y range, as a share of the best.
YLIM = (0.4, 0.8)
#: A line over the kitchens naming what they are, or None.
MAPS_HEADER = None
HEADER_H = 0.15         # its height, taken from the kitchens' column
#: Whether the kitchens stand left of the bars rather than right.
MAPS_LEFT = False
#: The figure's caption, as figure.tex sets it.
CAPTION = ("Effect of advance notice under random permutations and allocation-aware changes.\n"
           "  Bars show normalized cross-play return. The kitchens show one edit from each group: a wall\n"
           "  at a sampled cell, and a wall at the only passage, which one agent must cross before it\n"
           "  closes.")


def write_tex(shape, tile):
    """A column figure: the bars, and beside them the two kitchens one over the
    other, sized as fractions of the column so their tiles stay equal."""
    col = WIDTH - BARS_W - GAP
    lines = [
        "% Needs \\usepackage{graphicx} and \\usepackage{subcaption}.",
        "\\begin{figure}[t]",
        "  \\centering",
        # Subcaptions at 8 pt, the size of the bars' axis labels.
        "  \\captionsetup[subfigure]{font=footnotesize,justification=centering}",
    ]
    bars = [f"  \\begin{{minipage}}[c]{{{BARS_W / WIDTH:.4f}\\linewidth}}",
            "    \\includegraphics[width=\\linewidth]{figures/fig2/bars.pdf}",
            "  \\end{minipage}"]
    maps = [f"  \\begin{{minipage}}[c]{{{col / WIDTH:.4f}\\linewidth}}",
            "    \\centering"]
    if MAPS_HEADER:
        maps += ["    {\\footnotesize " + MAPS_HEADER + "}\\par\\vspace{2pt}"]
    for i, (key, name, caption, _) in enumerate(EXAMPLES):
        h, w = shape[name]
        maps += [
            "    \\begin{subfigure}{\\linewidth}",
            "      \\centering",
            f"      \\includegraphics[width={w * tile / col:.4f}\\linewidth]{{figures/fig2/{key}}}",
            # What the edit does; the bars' axis names the group.
            "      \\caption{" + caption + "}",
            f"      \\label{{fig:alert-group-{key}}}",
            "    \\end{subfigure}",
        ]
        if i < len(EXAMPLES) - 1:
            maps.append(f"    \\par\\vspace{{{MAP_GAP / col:.4f}\\linewidth}}")
    maps.append("  \\end{minipage}")
    first, second = (maps, bars) if MAPS_LEFT else (bars, maps)
    lines += first[:-1] + [first[-1] + "\\hfill"] + second
    lines += [
        "  \\caption{" + CAPTION + "}",
        "  \\label{fig:alert-groups}",
        "\\end{figure}",
    ]
    (PARTS / "figure.tex").write_text("\n".join(lines) + "\n")
    print("latex ->", PARTS / "figure.tex")


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": FONT, "font.size": FIG5_SIZES["tick"], "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    PARTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams["hatch.linewidth"] = 0.5   # Figure 5's hatching
    # Figure 5's face and sizes.
    groups_figure.SERIF = FONT
    for name, value in FIG5_AXES.items():
        setattr(groups_figure, name, value)
    groups_figure.SIZES.update(tick=FIG5_SIZES["tick"], value=FIG5_SIZES["tick"],
                               axis=FIG5_SIZES["axis"], legend=FIG5_SIZES["legend"])
    groups = {k: v for k, v in groups_figure.normalized(groups_figure.load_cells()).items()
              if k in GROUPS}
    groups_figure.draw(groups, dots=False, stem="bars", ylim=YLIM, width_in=BARS_W,
                       marks=True, colors=COLORS, out_dir=PARTS,
                       # Narrowed, the bars take their key under the axis
                       # labels and keep room on the right for the last one.
                       legend_below=True, right_in=RIGHT_IN, left_in=LEFT_IN,
                       bottom_in=BOTTOM_IN, key_in=KEY_IN,
                       # No notice / noticed, not masked / available: the two bars are
                       # policies trained apart, one never shown the notice, rather
                       # than one policy with the notice hidden as in Figure 6.
                       arm_labels=("No Notice", "Noticed"),
                       # Without notice hatched, as Figure 6 tells its arms apart.
                       hatch_off="//",   # sparse white hatching, as Figure 6
                       # Lettered as the kitchens beside them, so each bar group
                       # names its kitchen in the figure itself.
                       # The letter leads the name; Allocation-aware breaks at its
                       # hyphen so the two labels clear each other.
                       tick_labels=TICKS,
                       # Thin bars as in Figure 5, and no values over them.
                       # In axis units, for BAR_IN on the page (draw keeps 92% of it).
                       # The two groups drawn close, with room at the plot's ends.
                       xlim=XLIM,
                       height_in=BARS_H,   # taller, so the kitchens beside it can grow
                       ytick_size=FIG5_SIZES["tick"],
                       bar_width=BAR_IN / 0.92 / ((BARS_W - LEFT_IN - RIGHT_IN) / (XLIM[1] - XLIM[0])),
                       show_values=False,
                       # The narrower plot takes a tighter key.
                       # Figure 5's swatch and swatch-to-label gap, the entries 29.8 pt
                       # label to label, as Figure 6's.
                       legend_kw=dict(fontsize=FIG5_SIZES["legend"], handlelength=1.5, handletextpad=0.8,
                                      columnspacing=1.67),
                       extra_bottom=0.0,
                       # Centred under the plot area rather than the figure.
                       legend_x=(LEFT_IN + (BARS_W - RIGHT_IN)) / 2 / BARS_W)
    shape = shapes()
    tile = tile_size(shape)
    draw_kitchens(shape, tile)
    overview(shape, tile)
    write_tex(shape, tile)


if __name__ == "__main__":
    main()
