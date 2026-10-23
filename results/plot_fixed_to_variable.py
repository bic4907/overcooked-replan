"""Fixed period -> variable timing: policies trained at p = 100% (the kitchen
changes exactly every 100 steps, the alert on for the one step before) scored
without retraining under the four variable settings, below the policies
trained at each setting (experiment/ten_seeds_1021, cross_*_p100_on_variable).

Rows, for each arm whose cross evaluation has results: the arm trained at the
setting it is scored on, then the same arm trained at p = 100%. Same drawing
as the paper's return bars (wide hatched bar self-play, narrow solid bar in
front cross-play, error bars the 95% interval over cross-play pairs). The
p = 100% bars of both rows are the p = 100% policies on their own setting.

    python results/plot_fixed_to_variable.py [--refresh]

Markers: the ORACLE and GREEDY planners on the setting the bars are scored
at (see results/plot_bernoulli_window_bars_all.py); a planner is not trained,
so both rows carry the same markers.

The trained-at-the-setting cells come from the cache of
results/plot_bernoulli_window_bars_time_only.py (6 seeds); the p = 100% policies'
cells (10 seeds) are read from the cross and p100 10-seed evaluation sweeps and
cached in outputs/figures/fixed_to_variable_cells.json; --refresh pulls again.
Writes results/paper/explore/fixed_to_variable_bars.{pdf,png}.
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
from plot_bernoulli_window_bars_all import draw_planners, planner_handles, planner_scores  # noqa: E402
from plot_bernoulli_window_bars_time_only import (  # noqa: E402
    COLORS, LAYOUTS, OUT_DIR, ROOT, SETTING_LABELS, SETTINGS, draw,
)

CACHE = ROOT / "outputs/figures/fixed_to_variable_cells.json"
ENTITY = "cilab-overcooked"
CROSS_PROJECT = "overcooked-v3-bernoulli-hm50each-p100-cross-setting-1021_eval"
#: arm -> (cross sweep, the p100 policies' 10-seed sweep on their own setting)
SWEEPS = {
    "ALERT": (f"{CROSS_PROJECT}/ryrwrkvt",
              "overcooked-v3-bernoulli-hm50each-p100-ippo-alert-window-rnn-1015_eval/43ak6h97"),
    "TIME": (f"{CROSS_PROJECT}/ryeze5xn",
             "overcooked-v3-bernoulli-hm50each-p100-ippo-time-only-rnn-1020_eval/lyzqs1z2"),
}
OVERRIDES = {
    "schedule_honeymoon_steps=0,schedule_change_prob=0.01": "p01",
    "schedule_honeymoon_steps=50,schedule_change_prob=0.02": "p02",
    "schedule_honeymoon_steps=75,schedule_change_prob=0.04": "p04",
    "schedule_honeymoon_steps=90,schedule_change_prob=0.1": "p10",
}
ARM_NAMES = {"ALERT": "alert window", "TIME": "time step only"}


def fetch():
    """"<arm>100/<setting>/<layout>" -> {"SP": [pair means], "XP": [pair means]}."""
    import wandb

    api = wandb.Api(timeout=120)
    cells = {}
    scratch = ROOT / "outputs/figures/fixed_to_variable_tables"
    for arm, (cross, native) in SWEEPS.items():
        for sweep, setting_of in ((cross, lambda run: OVERRIDES.get(run.config.get("env-override"))),
                                  (native, lambda _run: "p100")):
            for run in api.sweep(f"{ENTITY}/{sweep}").runs:
                layout, setting = run.config.get("layout"), setting_of(run)
                if run.state != "finished" or layout not in LAYOUTS or setting is None:
                    continue
                path = run.summary["results/pairs"]["path"]
                local = run.file(path).download(root=str(scratch / run.id), replace=True)
                table = json.load(open(local.name))
                col = {c: i for i, c in enumerate(table["columns"])}
                cells[f"{arm}100/{setting}/{layout}"] = {
                    kind: [row[col["mean_return"]] for row in table["data"] if row[col["pair_type"]] == kind]
                    for kind in ("SP", "XP")
                }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cells, indent=1))
    return cells


def main():
    crossed = fetch() if "--refresh" in sys.argv or not CACHE.exists() else json.loads(CACHE.read_text())
    cells = {**json.loads((ROOT / "outputs/figures/bernoulli_window_cells_time_only.json").read_text()), **crossed}
    # An arm is drawn once any of its variable-setting cells is in.
    arms = [arm for arm in SWEEPS if any(k.startswith(f"{arm}100/") and not k.startswith(f"{arm}100/p100/") for k in cells)]
    rows = [(key, name) for arm in arms for key, name in (
        (arm, f"IPPO-RNN, {ARM_NAMES[arm]}: trained at the setting"),
        (f"{arm}100", f"IPPO-RNN, {ARM_NAMES[arm]}: trained at p = 100%"))]
    missing = [f"{k}/{s}/{l}" for k, _ in rows for s in SETTINGS for l in LAYOUTS if f"{k}/{s}/{l}" not in cells]
    if missing:
        print("not evaluated yet, left out:", ", ".join(missing))

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.5,
    })
    figure, axes_rows = plt.subplots(len(rows), 1, figsize=(7.03, 0.6 + 2.05 * len(rows)), sharex=True, squeeze=False)
    scores = planner_scores()
    for axes, (key, name) in zip(axes_rows[:, 0], rows):
        draw(axes, cells, LAYOUTS, key)
        draw_planners(axes, scores, LAYOUTS)
        axes.text(0.005, 0.97, name, transform=axes.transAxes, ha="left", va="top", fontsize=7.5, fontweight="bold")
    handles = [Patch(facecolor=COLORS[s], edgecolor="none", label=f"scored at {SETTING_LABELS[s]}") for s in SETTINGS]
    handles += [Patch(facecolor="white", edgecolor="#626A73", hatch="////", label="SP"),
                Patch(facecolor="#626A73", edgecolor="white", label="XP")] + planner_handles()
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=5,
                  frameon=False, fontsize=7.5, handlelength=1.2, columnspacing=0.8)
    figure.subplots_adjust(left=0.075, right=0.995, top=1 - 0.5 / (0.6 + 2.05 * len(rows)), bottom=0.06, hspace=0.12)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT_DIR / "fixed_to_variable_bars.pdf")
    figure.savefig(OUT_DIR / "fixed_to_variable_bars.png", dpi=240)
    plt.close(figure)

    print(f"{'':52s}" + "".join(f"{SETTING_LABELS[s]:>17s}" for s in SETTINGS))
    for key, name in rows:
        means = []
        for s in SETTINGS:
            have = [cells[f"{key}/{s}/{l}"] for l in LAYOUTS if f"{key}/{s}/{l}" in cells]
            means.append(f"{np.mean([np.mean(c['SP']) for c in have]):7.1f}/{np.mean([np.mean(c['XP']) for c in have]):7.1f}"
                         if have else f"{'--':>15s}")
        print(f"{name:52s}" + "".join(f"{m:>17s}" for m in means))


if __name__ == "__main__":
    main()
