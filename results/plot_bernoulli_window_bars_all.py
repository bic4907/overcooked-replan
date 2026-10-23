"""Self-play behind cross-play on the seven kitchens under the five change
rates, the three agents of the alert-window study in one figure: recurrent
IPPO given the alert window (top), recurrent IPPO given only the time step
(middle), and FCP given the alert window, cross-played against FCP of other
seeds (bottom).

Same drawing as the paper's return bars (results/plot_bernoulli_window_bars_time_only.py):
the wide hatched bar is self-play, the narrow solid bar in front cross-play,
error bars the 95% interval over cross-play pairs.

    python results/plot_bernoulli_window_bars_all.py

Markers over each bar: the planners of baselines/oracle on the same
(setting, kitchen), 20 episodes on the test keys PRNGKey(1000 + i), each
planner paired with itself -- ORACLE (one plan for both cooks, black diamond)
and the decentralised GREEDY heuristic (each cook plans alone, open circle);
neither is told when the kitchen changes (outputs/oracle/results.jsonl).

Reads the pair tables cached by the two figures it combines
(outputs/figures/bernoulli_window_cells_time_only.json for both IPPO arms,
outputs/figures/bernoulli_window_cells_ippo_fcp.json for FCP); run those with
--refresh to pull newer evaluations first.
Writes results/paper/explore/bernoulli_window_bars_all.{pdf,png}.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_bernoulli_window_bars_time_only import (  # noqa: E402
    COLORS, LAYOUTS, OUT_DIR, ROOT, SETTING_LABELS, SETTINGS, draw,
)

ROWS = (("ALERT", "IPPO-RNN, alert window"), ("TIME", "IPPO-RNN, time step only"), ("FCP", "FCP, alert window"))
#: results.jsonl run names of the planners drawn as markers.
PLANNERS = (("jx_oracle_final3_x64", "ORACLE (joint plan)", dict(marker="D", s=9, color="#111111", linewidths=0)),
            ("jx_greedy_greedy1_x64", "GREEDY (each plans alone)", dict(marker="o", s=10, facecolors="white",
                                                                          edgecolors="#111111", linewidths=0.6)))
YMAX = 720


def planner_scores(path=ROOT / "outputs/oracle/results.jsonl"):
    """(planner name, setting, kitchen) -> mean return over the 20 test episodes."""
    scores = {}
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        if record.get("base", 1000) == 1000 and record.get("episodes") == 20 and not record.get("params"):
            scores[(record["name"], record["setting"], record["map"])] = record["mean"]
    return scores


def draw_planners(axes, scores, layouts):
    """One marker per planner above each (setting, kitchen) bar, at the bars' x positions."""
    x = np.arange(len(layouts))
    slot = 0.84 / len(SETTINGS)
    offsets = (np.arange(len(SETTINGS)) - (len(SETTINGS) - 1) / 2) * slot
    for name, _, style in PLANNERS:
        for setting, offset in zip(SETTINGS, offsets):
            points = [(x[i] + offset, scores[(name, setting, layout)])
                      for i, layout in enumerate(layouts) if (name, setting, layout) in scores]
            if points:
                axes.scatter(*zip(*points), zorder=5, clip_on=False, **style)
    axes.set_ylim(0, YMAX)


def planner_handles():
    from matplotlib.lines import Line2D

    return [Line2D([], [], linestyle="none", marker=style["marker"], markersize=3.6,
                   markerfacecolor=style.get("facecolors", style.get("color")),
                   markeredgecolor=style.get("edgecolors", style.get("color")),
                   markeredgewidth=style.get("linewidths", 0) or 0, label=label)
            for _, label, style in PLANNERS]


def main():
    cells = json.loads((ROOT / "outputs/figures/bernoulli_window_cells_time_only.json").read_text())
    fcp = json.loads((ROOT / "outputs/figures/bernoulli_window_cells_ippo_fcp.json").read_text())
    cells.update({key: value for key, value in fcp.items() if key.startswith("FCP/")})
    missing = [f"{a}/{s}/{l}" for a, _ in ROWS for s in SETTINGS for l in LAYOUTS if f"{a}/{s}/{l}" not in cells]
    if missing:
        print("not evaluated yet, left out:", ", ".join(missing))

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.5,
    })
    figure, axes_rows = plt.subplots(len(ROWS), 1, figsize=(7.03, 6.2), sharex=True)
    scores = planner_scores()
    for axes, (arm, name) in zip(axes_rows, ROWS):
        draw(axes, cells, LAYOUTS, arm)
        draw_planners(axes, scores, LAYOUTS)
        axes.text(0.005, 0.97, name, transform=axes.transAxes, ha="left", va="top", fontsize=7.5, fontweight="bold")
    handles = [Patch(facecolor=COLORS[s], edgecolor="none", label=SETTING_LABELS[s]) for s in SETTINGS]
    handles += [Patch(facecolor="white", edgecolor="#626A73", hatch="////", label="SP"),
                Patch(facecolor="#626A73", edgecolor="white", label="XP")] + planner_handles()
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=5,
                  frameon=False, fontsize=7.5, handlelength=1.2, columnspacing=1.0)
    figure.subplots_adjust(left=0.075, right=0.995, top=0.93, bottom=0.04, hspace=0.12)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT_DIR / "bernoulli_window_bars_all.pdf")
    figure.savefig(OUT_DIR / "bernoulli_window_bars_all.png", dpi=240)
    plt.close(figure)

    print(f"{'':26s}" + "".join(f"{SETTING_LABELS[s]:>17s}" for s in SETTINGS))
    for arm, name in ROWS:
        means = []
        for s in SETTINGS:
            have = [cells[f"{arm}/{s}/{l}"] for l in LAYOUTS if f"{arm}/{s}/{l}" in cells]
            means.append(f"{np.mean([np.mean(c['SP']) for c in have]):7.1f}/{np.mean([np.mean(c['XP']) for c in have]):7.1f}")
        print(f"{name:26s}" + "".join(f"{m:>17s}" for m in means))
    for name, label, _ in PLANNERS:
        means = [np.mean([scores[(name, s, l)] for l in LAYOUTS if (name, s, l) in scores]) for s in SETTINGS]
        print(f"{label:26s}" + "".join(f"{m:17.1f}" for m in means))


if __name__ == "__main__":
    main()
