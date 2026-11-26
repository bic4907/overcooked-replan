"""Self-play behind cross-play on the seven kitchens under the five
alert-window change rates, recurrent IPPO (top row) above FCP (bottom row).
FCP is cross-played against FCP of other seeds, as the repository's FCP
evaluation does (bernoulli_1014 hm50each / fcp_bernoulli_1016).

Same drawing as the paper's return bars: for each setting the wide hatched
bar is self-play and the narrow solid bar in front is cross-play, error bars
the 95% interval over pairs (6 SP pairs, 30 XP pairs, 20 episodes of 600
steps each). A setting p changes the kitchen with probability p per step after
a still stretch of 100 - 1/p steps, so a change comes about every 100 steps;
the alert is on from the end of the still stretch until the change.

    python results/bernoulli_1014/scripts/plot_bernoulli_window_bars_ippo_fcp.py [--refresh]

The pair tables are read from the evaluation sweeps and cached in
``results/bernoulli_1014/data/bernoulli_window_cells_ippo_fcp.json``; ``--refresh`` pulls again.
Writes results/bernoulli_1014/bernoulli_window_bars_ippo_fcp.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
# 11-05 (user): the Bernoulli results live in one folder, results/bernoulli_1014 (figures; pair tables and planner
# scores under data/).
OUT_DIR = Path(__file__).resolve().parents[1]
CACHE = OUT_DIR / "data" / "bernoulli_window_cells_ippo_fcp.json"

ENTITY = "cilab-overcooked"
PROJECT = "overcooked-v3-bernoulli-hm50each-{}-ippo-alert-window-rnn-1015_eval"
FCP_PROJECT = "overcooked-v3-bernoulli-hm50each-{}-fcp-alert-window-rnn-1016_eval"
FCP_SWEEPS = {"p01": "48jp2m2o", "p02": "wy3usu5u", "p04": "a74n7zdi", "p10": "qr03lbe8", "p100": "z9kyo8yt"}
#: Eval sweeps per setting: the six benchmark kitchens, then distance_2.
SWEEPS = {
    "p01": ("r4y6kc5u", "lfgq282p"),
    "p02": ("iunyr48z", "d4rzud7x"),
    "p04": ("bm052w9g", "qaqq74rf"),
    "p10": ("0m7y9v5p", "e5cbxu1r"),
    "p100": ("1os9992f", "msaab611"),
}
SETTINGS = tuple(SWEEPS)
SETTING_LABELS = {"p01": "p = 1%", "p02": "p = 2%", "p04": "p = 4%", "p10": "p = 10%", "p100": "p = 100%"}
COLORS = {"p01": "#9ecae1", "p02": "#6baed6", "p04": "#3d8dc4", "p10": "#1f65a8", "p100": "#0b3d7a"}
LAYOUTS = ("split_0", "split_1", "outage_0", "outage_1", "distance_0", "distance_1", "distance_2")
DISPLAY = {
    "split_0": "Partition-0", "split_1": "Partition-1",
    "outage_0": "Blackout-0", "outage_1": "Blackout-1",
    "distance_0": "Inversion-0", "distance_1": "Inversion-1", "distance_2": "Inversion-2",
}


def fetch():
    """(setting, layout) -> {"SP": [pair means], "XP": [pair means]}."""
    import wandb

    api = wandb.Api(timeout=90)
    cells = {}
    scratch = ROOT / "outputs/figures/bernoulli_window_tables"
    jobs = [("IPPO", setting, PROJECT.format(setting), sweep) for setting, sweeps in SWEEPS.items() for sweep in sweeps]
    jobs += [("FCP", setting, FCP_PROJECT.format(setting), sweep) for setting, sweep in FCP_SWEEPS.items()]
    for algo, setting, project, sweep in jobs:
        if True:
            for run in api.sweep(f"{ENTITY}/{project}/{sweep}").runs:
                layout = run.config.get("layout")
                if run.state != "finished" or layout not in LAYOUTS:
                    continue
                path = run.summary["results/pairs"]["path"]
                local = run.file(path).download(root=str(scratch / algo / setting / layout), replace=True)
                table = json.load(open(local.name))
                col = {c: i for i, c in enumerate(table["columns"])}
                cells[f"{algo}/{setting}/{layout}"] = {
                    kind: [row[col["mean_return"]] for row in table["data"] if row[col["pair_type"]] == kind]
                    for kind in ("SP", "XP")
                }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cells, indent=1))
    return cells


def interval(values):
    """Mean and the half-width of its 95% t interval."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()), 0.0
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(half)


def draw(axes, cells, layouts, algo="IPPO"):
    x = np.arange(len(layouts))
    slot = 0.84 / len(SETTINGS)
    offsets = (np.arange(len(SETTINGS)) - (len(SETTINGS) - 1) / 2) * slot
    error = dict(ecolor="#30343B", elinewidth=0.7, capsize=2.0, capthick=0.7)
    for setting, offset in zip(SETTINGS, offsets):
        color = COLORS[setting]
        for i, layout in enumerate(layouts):
            cell = cells.get(f"{algo}/{setting}/{layout}")
            if cell is None:
                continue
            sp = float(np.mean(cell["SP"]))
            xp, xp_half = interval(cell["XP"])
            # SP is the wide rear bar, XP the narrow one in front.
            axes.bar(x[i] + offset, sp, width=slot * 0.9, color="white", edgecolor=color,
                     linewidth=0.8, hatch="////", zorder=1)
            axes.bar(x[i] + offset, xp, width=slot * 0.55, color=color, edgecolor="white",
                     linewidth=0.35, zorder=3)
            axes.errorbar(x[i] + offset, xp, yerr=xp_half, fmt="none", zorder=4, **error)
    for i in range(len(layouts) - 1):
        axes.axvline(i + 0.5, color="#E6EAEE", linewidth=0.6, zorder=0)
    axes.set_xticks(x, [DISPLAY[layout] for layout in layouts])
    axes.set_xlim(-0.5, len(layouts) - 0.5)
    axes.set_ylim(0, 700)
    axes.set_ylabel("Return (higher is better)", fontsize=7.2)
    axes.tick_params(axis="both", labelsize=6.9, length=2.5, color="#98A1AA")
    axes.grid(axis="y", color="#DDE2E7", linewidth=0.65)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color("#98A1AA")


def main():
    cells = fetch() if "--refresh" in sys.argv or not CACHE.exists() else json.loads(CACHE.read_text())
    missing = [f"{a}/{s}/{l}" for a in ("IPPO", "FCP") for s in SETTINGS for l in LAYOUTS if f"{a}/{s}/{l}" not in cells]
    if missing:
        print("not evaluated yet, left out:", ", ".join(missing))

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.5,
    })
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(7.03, 4.3), sharex=True)
    # 11-03 (user): the ORACLE (joint plan, not told when the kitchen changes) as a black diamond over each bar,
    # as in bernoulli_window_bars_all; no GREEDY.
    from plot_bernoulli_window_bars_all import planner_scores
    oracle = "jx_oracle_final3_x64"
    scores = planner_scores()
    # 11-03 (user): Inversion-2 (distance_2) left out of this figure.
    layouts = tuple(layout for layout in LAYOUTS if layout != "distance_2")
    x = np.arange(len(layouts)); slot = 0.84 / len(SETTINGS)
    offsets = (np.arange(len(SETTINGS)) - (len(SETTINGS) - 1) / 2) * slot
    for axes, algo, name in ((top, "IPPO", "IPPO-RNN"), (bottom, "FCP", "FCP")):
        draw(axes, cells, layouts, algo)
        for setting, offset in zip(SETTINGS, offsets):
            points = [(x[i] + offset, scores[(oracle, setting, layout)])
                      for i, layout in enumerate(layouts) if (oracle, setting, layout) in scores]
            if points:
                axes.scatter(*zip(*points), zorder=5, clip_on=False, marker="D", s=9, color="#111111", linewidths=0)
        axes.set_ylim(0, 720)
        axes.text(0.005, 0.97, name, transform=axes.transAxes, ha="left", va="top", fontsize=7.5, fontweight="bold")
    handles = [Patch(facecolor=COLORS[s], edgecolor="none", label=SETTING_LABELS[s]) for s in SETTINGS]
    handles += [Patch(facecolor="white", edgecolor="#626A73", hatch="////", label="SP"),
                Patch(facecolor="#626A73", edgecolor="white", label="XP")]
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], linestyle="none", marker="D", markersize=3.6, markerfacecolor="#111111",
                          markeredgecolor="#111111", markeredgewidth=0, label="ORACLE (joint plan)"))
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=len(handles),
                  frameon=False, fontsize=7.5, handlelength=1.2, columnspacing=1.0)
    figure.subplots_adjust(left=0.075, right=0.995, top=0.93, bottom=0.06, hspace=0.12)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT_DIR / "bernoulli_window_bars_ippo_fcp.png", dpi=240)
    plt.close(figure)

    for algo in ("IPPO", "FCP"):
      print(algo)
      print(f"{'':12s}" + "".join(f"{SETTING_LABELS[s]:>17s}" for s in SETTINGS))
      for layout in LAYOUTS:
        row = []
        for s in SETTINGS:
            cell = cells.get(f"{algo}/{s}/{layout}")
            row.append(f"{np.mean(cell['SP']):7.1f}/{np.mean(cell['XP']):7.1f}" if cell else f"{'--':>15s}")
        print(f"{DISPLAY[layout]:12s}" + "".join(f"{r:>17s}" for r in row))


if __name__ == "__main__":
    main()
