"""Figure 6's kitchens, and the layout the figure's bar row shares with them.

Under each scenario of Figure 6, one probe state of the advance-notice
experiment played out twice, without intervention and with notice for one
agent, drawn by results/explore_notice_traces_plot.py. The bar row under them
is drawn by results/plot_notice_return.py, which takes its layout, style and
key from here.

    python results/plot_notice_combined.py
    python results/plot_notice_return.py --partner h0

Writes the six kitchens into results/paper/fig6/ -- a_masked ... c_available,
PDF for figure.tex and PNG for the overview -- and nothing else; the second
command writes the bar row (tabulation), the overview and the caption.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results"))
sys.path.insert(0, str(ROOT / "experiment/notice"))

import explore_notice_traces_plot as traces  # noqa: E402
import plot_alert_preparation as bars  # noqa: E402

OUT = ROOT / "results/paper/fig6"
PARTS = OUT                         # the separate images sit beside it
SCENARIOS = ("Split", "Outage", "Distance")
#: The trajectory under each bar panel, and what Table 1 scores there.
TRACES = {
    "Split": ("split_0_s6_r0_p6", "cross"),
    "Outage": ("outage_0_s5_r0_p22", "plate"),
    "Distance": ("distance_0_s7_r0_p20", "wait"),
}
ROWS = (("OFF", "No Intervention"), ("ON", "Intervened"))  # as the bars are ordered
#: The key's names for the two arms: the notice withheld from both agents, or
#: given to one of them.
ARM_LABELS = ("No Intervention", "Intervened")

WIDTH = 7.03            # the manuscript's text width, 506 pt, so LaTeX sets it unscaled
#: Figure 5's face, its sizes as they stand on the page, in points, and the
#: furniture of its axes.
FONT = ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"]
FIG5_SIZES = {"tick": 6.9, "axis": 7.2, "legend": 7.5}
FIG5_ERRORBAR = dict(color="#30343B", linewidth=0.7, capsize=2.0)
FIG5_GRID = dict(color="#DDE2E7", linewidth=0.65)
FIG5_SPINE, FIG5_TICK_LEN = "#98A1AA", 2.5
#: Margins kept as tight as Figure 5's: room for the y label and ticks on the
#: left, almost none on the right, and between panels the next one's ticks.
LEFT, RIGHT = 0.36, 0.02
COL_GAP = 0.36          # between scenarios: the next panel's y label and ticks (Figure 6 sets
                        # a return panel beside each, results/plot_notice_return.py)
BAR_H = 1.05            # shorter than Figure 5's 1.42: four bars to a panel, not 36
#: Slack either side of a panel's two groups, in x units: tighter than the
#: bar plot's 0.6, so the bars spread across the panel instead of crowding
#: its middle.
XPAD = 0.40
PAIR_GAP = 0.05         # between the two trajectories of one scenario
#: The bars are coloured by baseline, from the Google News palette: solid for
#: the notice available, the same colour hatched for the notice masked.
METHOD_COLORS = {"IPPO-RNN": "#34A853", "FCP": "#EA4335"}
#: A frame round each kitchen, so a trajectory says which arm it is without a
#: label. Google palette: Light Yellow for the notice masked, Yellow for the
#: notice available -- light and strong, as the bars are.
ARM_GREYS = {"OFF": None, "ON": None}
#: No kitchen is framed now; the labels under them name the arm.
FRAME_PT = 1.0   # the frame's width, in points


def setup_bars():
    """The bar plot module in its paper style, as its main() would leave it."""
    bars.STYLE.clear()
    bars.STYLE.update(bars.STYLES["paper"])
    bars.SIZES.clear()
    bars.SIZES.update(bars.STYLES["paper"]["sizes"])
    bars.DATA.extend(json.loads(Path(bars.DATA_PATH).read_text()))
    scope = bars.STYLE["scope"]
    methods = ["IPPO-RNN", "FCP"]
    tops = [
        100 * max(item["ON_ci95"][1], item["OFF_ci95"][1], item["ON"], item["OFF"])
        for scenario in SCENARIOS
        for method in methods
        for item in [bars.select(scenario, method, "initiation", scope, bars.VARIANTS[scenario])]
    ]
    ymax = float(10 * np.ceil((max(tops) + 6) / 10))
    return scope, methods, ymax


#: Each bar panel on its own y range, so Blackout's small rates are not
#: flattened against Inversion's; on, the three share Inversion's.
SHARE_Y = False


def panel_ymax(scenario, scope, methods):
    """The y range one scenario's bars need: its highest bar or interval,
    with room over it, to the next ten."""
    top = max(100 * max(item["ON_ci95"][1], item["OFF_ci95"][1], item["ON"], item["OFF"])
              for method in methods
              for item in [bars.select(scenario, method, "initiation", scope, bars.VARIANTS[scenario])])
    return float(10 * np.ceil((top + 6) / 10))


KEY_H = 0.17   # the key's one row under the figure
KEY_GREY = "#9AA0A6"   # Google palette Grey, for the arms in the key
#: The key's spacing, in font sizes: Figure 5's swatch and swatch-to-label
#: gap, the entries a little further apart than its (29.8 pt label to label).
KEY_SPACING = dict(handlelength=1.5, handletextpad=0.8, columnspacing=1.67)


def key(fig):
    """The figure's key along its foot: the two arms, each as one grey swatch,
    hatched for no intervention and solid for intervened, set as Figure 5
    sets its key."""
    height = fig.get_size_inches()[1]
    swatches = [Rectangle((0, 0), 1, 1, facecolor=KEY_GREY, edgecolor="white", hatch="///",
                          linewidth=0),
                Rectangle((0, 0), 1, 1, facecolor=KEY_GREY, edgecolor=KEY_GREY, linewidth=0)]
    fig.legend(handles=swatches, labels=list(ARM_LABELS), ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 0.03 / height), frameon=False, fontsize=FIG5_SIZES["legend"],
               borderaxespad=0.0, **KEY_SPACING)


def frame(ax, arm):
    """The arm's colour round a kitchen, just outside its edge.

    Drawn as a filled block behind the kitchen, the kitchen's size plus the
    frame's width on every side, rather than as an outline: the kitchen then
    covers it right to its edge, so no sliver of page shows between the two at
    any resolution, in the PNG or the PDF.
    """
    if ARM_GREYS[arm] is None:
        return
    fig = ax.figure
    W, H = fig.get_size_inches()
    pos = ax.get_position()
    band = FRAME_PT / 72
    fig.patches.append(Rectangle(
        (pos.x0 - band / W, pos.y0 - band / H), pos.width + 2 * band / W, pos.height + 2 * band / H,
        transform=fig.transFigure, facecolor=ARM_GREYS[arm], edgecolor="none", zorder=0))
    # The kitchen over the block, whatever order the figure draws them in.
    ax.set_zorder(1)
    ax.patch.set_visible(False)


def save(fig, stem, where=OUT, formats=("pdf", "png")):
    where.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(where / f"{stem}.{fmt}", **({"dpi": 320} if fmt == "png" else {}))
    plt.close(fig)
    print("figure ->", where / f"{stem}.png")


def kitchens(records, shape, col_w):
    """Each kitchen as an image of its own, at one tile per pair of widths.

    Inversion's pair is as wide as one bar panel; Blackout's is drawn at the
    tile that makes its pair as wide as Inversion's; Partition shares
    Blackout's tile. Only the frame's width surrounds each, so figure.tex
    can set the six independently and the kitchens match in size.
    """
    # Room for the frame round each of the pair, outside the kitchens.
    inner = col_w - PAIR_GAP - 4 * FRAME_PT / 72
    tile = {"Distance": inner / (2 * shape["Distance"][1])}
    tile["Outage"] = inner / (2 * shape["Outage"][1])
    tile["Split"] = tile["Outage"]
    band = FRAME_PT / 72
    for i, scenario in enumerate(SCENARIOS):
        record, (h, w), t = records[scenario], shape[scenario], tile[scenario]
        traces.TILE_IN, traces.PT = t, t * 72
        for arm, name in (("OFF", "masked"), ("ON", "available")):
            width, height = w * t + 2 * band, h * t + 2 * band
            fig = plt.figure(figsize=(width, height))
            ax = fig.add_axes((band / width, band / height, w * t / width, h * t / height))
            image = traces.boundary_frame(record, arm, partner=True, step=0, cooks_at=record["pre"])
            traces.panel(ax, record, image, arm, TRACES[scenario][1], "line")
            frame(ax, arm)
            save(fig, f"{chr(97 + i)}_{name}", PARTS)


def overview(col_w, dpi=320, caption_h=0.14, gap=0.04):
    """The saved parts, at their own sizes, where the LaTeX layout puts them:
    each scenario's two kitchens side by side over its panels, each with its
    arm named under it, and the bar row under them. Read back from the PNGs,
    so it shows the files themselves rather than a redrawing of them. A
    preview only, so a PNG."""
    import matplotlib.image as mpimg
    keys = [f"{k}_{n}" for k in "abc" for n in ("masked", "available")]
    part = {k: mpimg.imread(PARTS / f"{k}.png") for k in [*keys, "tabulation"]}
    size = {k: (im.shape[1] / dpi, im.shape[0] / dpi) for k, im in part.items()}
    maps_h = max(size[k][1] for k in keys)
    height = maps_h + caption_h + gap + size["tabulation"][1]
    fig = plt.figure(figsize=(WIDTH, height))

    def place(key, x, y_top):
        w, h = size[key]
        ax = fig.add_axes((x / WIDTH, (y_top - h) / height, w / WIDTH, h / height))
        ax.imshow(part[key], interpolation="none")
        ax.axis("off")

    for i, k in enumerate("abc"):
        x0 = LEFT + i * (col_w + COL_GAP)
        pair = size[f"{k}_masked"][0] + PAIR_GAP + size[f"{k}_available"][0]
        x = x0 + (col_w - pair) / 2
        for (_, name), n in zip(ROWS, ("masked", "available")):
            w, h = size[f"{k}_{n}"]
            place(f"{k}_{n}", x, height - (maps_h - h) / 2)
            fig.text((x + w / 2) / WIDTH, (height - maps_h - 0.02) / height, name,
                     ha="center", va="top", fontsize=6.5)
            x += w + PAIR_GAP
    place("tabulation", 0.0, height - maps_h - caption_h - gap)
    save(fig, "overview", PARTS, formats=("png",))


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": FONT, "mathtext.fontset": "stix", "font.size": FIG5_SIZES["tick"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    # Only the informed cook's route.
    traces.PARTNER_ROUTE = False
    records = {s: json.loads((traces.TRACES / f"{TRACES[s][0]}.json").read_text()) for s in SCENARIOS}
    shape = {s: (len(r["static_a"]), len(r["static_a"][0])) for s, r in records.items()}
    # The scenarios' columns, as the bar row lays them out.
    col_w = (WIDTH - LEFT - RIGHT - 2 * COL_GAP) / 3
    kitchens(records, shape, col_w)


if __name__ == "__main__":
    main()
