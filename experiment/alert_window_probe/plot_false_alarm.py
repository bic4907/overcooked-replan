"""Figures of Analysis 2 (false_alarm.py): what a false alarm costs.

false_alarm_curves.{pdf,png}: as Analysis 1's curves, after each (fake)
    alert onset of the kitchen that never changes: P(joint action differs)
    between alert-visible and alert-masked branches, and the JS divergence of
    the two policies on the visible branch's states, by steps since onset.
false_alarm_cost.{pdf,png}: per kitchen and setting, visible minus masked
    return of the same episode (same reset, same keys), left over the whole
    episode, right inside the alert windows only and per 100 alert steps.
    Bars are seed means (per-seed means over episodes first), whiskers
    +-1 s.e. over seeds. Below zero: the false alarm cost reward.
Also writes false_alarm_summary.csv.

    python experiment/alert_window_probe/plot_false_alarm.py \
        --in outputs/alert_window_probe/false_alarm --out outputs/alert_window_probe/figures
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_divergence as pdv  # noqa: E402
import probe_core as core  # noqa: E402


def seed_stat(rows, value):
    by_seed = defaultdict(list)
    for r in rows:
        v = value(r)
        if v is not None:
            by_seed[r["seed"]].append(v)
    means = np.array([np.mean(v) for v in by_seed.values()])
    if means.size == 0:
        return np.nan, 0.0, 0
    se = means.std(ddof=1) / np.sqrt(means.size) if means.size > 1 else 0.0
    return float(means.mean()), float(se), int(means.size)


MEASURES = (
    ("Whole episode", lambda r: r["return_a"] - r["return_b"]),
    ("Inside alert windows, per 100 alert steps",
     lambda r: 100.0 * (r["return_alert_a"] - r["return_alert_b"]) / r["alert_steps"] if r["alert_steps"] else None),
)


def plot_cost(rows, out_stem):
    layouts = pdv.ordered({r["layout"] for r in rows}, core.LAYOUTS)
    settings = pdv.ordered({r["setting"] for r in rows}, core.SETTINGS)
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(pdv.WIDTH, 1.75), squeeze=False)
    width = 0.8 / len(settings)
    x = np.arange(len(layouts))
    for ax, (label, value) in zip(axes[0], MEASURES):
        for i, setting in enumerate(settings):
            colour, _ = pdv.SETTING_STYLE[setting]
            stats = [seed_stat([r for r in rows if r["layout"] == l and r["setting"] == setting], value)
                     for l in layouts]
            m = np.array([s[0] for s in stats])
            se = np.array([s[1] for s in stats])
            pos = x - 0.4 + width * (i + 0.5)
            ax.bar(pos, m, width * 0.9, color=colour, label=pdv.SETTING_LABEL[setting], zorder=3)
            ax.errorbar(pos, m, yerr=se, fmt="none", color="#30343B", lw=0.7, capsize=1.5, zorder=4)
        ax.axhline(0, color="#30343B", lw=0.6, zorder=4)
        ax.set_xticks(x, layouts, rotation=30, ha="right")
        ax.set_title(label, pad=3)
        ax.set_ylabel("return, visible \u2212 masked")
        ax.grid(True, axis="y", **pdv.GRID)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=1.5)
    pdv.save(fig, out_stem)


def summary(eps, onsets, path):
    keys = sorted({(r["setting"], r["layout"]) for r in eps},
                  key=lambda k: (list(core.SETTINGS).index(k[0]), list(core.LAYOUTS).index(k[1])))
    fields = ["setting", "layout", "seeds", "episodes", "return_visible", "return_masked",
              "return_diff", "return_diff_se", "alert_steps", "alert_return_diff_per100",
              "act_diff_alert", "act_diff_quiet", "onsets", "act_diff_window", "js_shadow_window"]
    with open(path, "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields)
        w.writeheader()
        for setting, layout in keys:
            e = [r for r in eps if r["setting"] == setting and r["layout"] == layout]
            o = [r for r in onsets if r["setting"] == setting and r["layout"] == layout]
            mean = lambda rows, k: float(np.mean([r[k] for r in rows if r.get(k) is not None])) \
                if any(r.get(k) is not None for r in rows) else ""  # noqa: E731
            diff, diff_se, _ = seed_stat(e, MEASURES[0][1])
            per100, _, _ = seed_stat(e, MEASURES[1][1])
            w.writerow(dict(
                setting=setting, layout=layout, seeds=len({r["seed"] for r in e}), episodes=len(e),
                return_visible=mean(e, "return_a"), return_masked=mean(e, "return_b"),
                return_diff=diff, return_diff_se=diff_se, alert_steps=mean(e, "alert_steps"),
                alert_return_diff_per100=per100, act_diff_alert=mean(e, "act_diff_alert"),
                act_diff_quiet=mean(e, "act_diff_quiet"), onsets=len(o),
                act_diff_window=mean(o, "act_diff_window"), js_shadow_window=mean(o, "js_shadow_window"),
            ))
    print(f"wrote {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--in", dest="inp", default=str(core.ROOT / "outputs/alert_window_probe/false_alarm"))
    parser.add_argument("--out", default=str(core.ROOT / "outputs/alert_window_probe/figures"))
    parser.add_argument("--max-k", type=int, default=40)
    parser.add_argument("--min-n", type=int, default=10)
    args = parser.parse_args(argv)
    pdv.style()
    eps = pdv.load(args.inp, kind="episode")
    onsets = pdv.load(args.inp, kind="onset")
    if not eps:
        raise SystemExit(f"no rows in {args.inp}")
    out = Path(args.out)
    if onsets:
        pdv.plot_curves(onsets, out / "false_alarm_curves", args.max_k, args.min_n, title_prefix="false alarm: ")
    plot_cost(eps, out / "false_alarm_cost")
    summary(eps, onsets, out / "false_alarm_summary.csv")


if __name__ == "__main__":
    main()
