"""Figures of Analysis 1 (branch_divergence.py).

(a) traces_<setting>.{pdf,png}: for one representative onset per kitchen, the
    kitchen as the alert switches on and the route of each cook through the
    window -- top row alert visible (A), bottom row alert masked (B), same
    keys. agent_0 red solid, agent_1 blue dashed; a ring marks where each
    cook starts, a dot where it is when the window ends; the tiles the change
    will touch are framed orange.
(b) divergence_curves.{pdf,png}: per kitchen, the fraction of onsets on which
    the two branches' joint action differs (top) and the JS divergence of the
    alert-visible vs alert-masked policy on branch A's states (bottom), by
    steps since the onset, one line per setting. Only steps still inside the
    window (before the change) count. Means over seeds (per-seed means
    first), band = +-1 s.e. over seeds.
Also writes summary.csv (one row per setting x kitchen).

    python experiment/alert_window_probe/plot_divergence.py \
        --in outputs/alert_window_probe/divergence --out outputs/alert_window_probe/figures
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_core as core  # noqa: E402

WIDTH = 7.03
FONT = ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"]
SIZES = {"tick": 6.9, "axis": 7.2, "legend": 7.5}
GRID = dict(color="#DDE2E7", linewidth=0.65)
SPINE = "#98A1AA"
#: one fixed hue per setting (validated categorical order), plus a marker
SETTING_STYLE = {
    "p01": ("#2a78d6", "o"),
    "p02": ("#eb6834", "s"),
    "p04": ("#1baf7a", "^"),
    "p10": ("#eda100", "D"),
    "p100": ("#e87ba4", "v"),
}
SETTING_LABEL = {s: f"H={h}, p={p:g}" for s, (h, p) in core.SETTINGS.items()}
AGENT_COLOURS = ("#E8322A", "#2F5FD0")
FRAME = "#DF7900"
PX = 64


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": FONT, "font.size": SIZES["tick"],
        "axes.labelsize": SIZES["axis"], "axes.titlesize": SIZES["axis"],
        "xtick.labelsize": SIZES["tick"], "ytick.labelsize": SIZES["tick"],
        "legend.fontsize": SIZES["legend"], "axes.edgecolor": SPINE, "axes.linewidth": 0.6,
        "xtick.color": SPINE, "ytick.color": SPINE, "xtick.labelcolor": "black",
        "ytick.labelcolor": "black", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def load(directory, kind=None):
    rows = []
    for path in sorted(Path(directory).glob("*.jsonl")):
        for line in path.open():
            row = json.loads(line)
            if kind is None or row.get("kind", "onset") == kind:
                rows.append(row)
    return rows


def ordered(values, order):
    return [v for v in order if v in set(values)]


# --------------------------------------------------------------------------
# (b) curves
# --------------------------------------------------------------------------


def step_curve(rows, metric, max_k):
    """Per-seed mean of ``metric`` at each step since onset, inside the window."""
    by_seed = defaultdict(lambda: [[] for _ in range(max_k)])
    for r in rows:
        n = min(r["window_measured"], max_k)
        if metric == "act_diff":
            vals = [float(a != b) for a, b in zip(map(tuple, r["act_a"][:n]), map(tuple, r["act_b"][:n]))]
        else:
            vals = [float(np.mean(v)) for v in r[metric][:n]]
        for k, v in enumerate(vals):
            by_seed[r["seed"]][k].append(v)
    seeds = sorted(by_seed)
    per_seed = np.full((len(seeds), max_k), np.nan)
    counts = np.zeros(max_k, int)
    for i, s in enumerate(seeds):
        for k, vals in enumerate(by_seed[s][:max_k]):
            if vals:
                per_seed[i, k] = np.mean(vals)
                counts[k] += len(vals)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(per_seed, 0)
            n_seed = np.sum(~np.isnan(per_seed), 0)
            se = np.nanstd(per_seed, 0, ddof=1) / np.sqrt(np.maximum(n_seed, 1)) if len(seeds) > 1 else np.zeros(max_k)
    return mean, np.nan_to_num(se), counts


def plot_curves(rows, out_stem, max_k, min_n, title_prefix=""):
    layouts = ordered({r["layout"] for r in rows}, core.LAYOUTS)
    settings = ordered({r["setting"] for r in rows}, core.SETTINGS)
    metrics = (("act_diff", "P(actions differ)"), ("js_shadow", "JS(visible, masked)"))
    fig, axes = plt.subplots(len(metrics), len(layouts), figsize=(WIDTH, 0.95 * len(metrics) + 0.55),
                             squeeze=False, sharex=True)
    x = np.arange(max_k)
    for col, layout in enumerate(layouts):
        for row_i, (metric, ylabel) in enumerate(metrics):
            ax = axes[row_i, col]
            for setting in settings:
                sel = [r for r in rows if r["layout"] == layout and r["setting"] == setting]
                if not sel:
                    continue
                mean, se, counts = step_curve(sel, metric, max_k)
                ok = counts >= min_n
                colour, marker = SETTING_STYLE[setting]
                m = np.where(ok, mean, np.nan)
                ax.plot(x, m, color=colour, lw=1.0, marker=marker, ms=2.2, markevery=max(1, max_k // 8),
                        label=SETTING_LABEL[setting])
                if ok.sum() == 1:  # a one-step window (p100): show the point
                    ax.plot(x[ok], m[ok], color=colour, marker=marker, ms=3, ls="none")
                ax.fill_between(x, m - se, m + se, color=colour, alpha=0.15, lw=0)
            ax.set_ylim(0, 1.0 if metric == "act_diff" else None)
            ax.set_xlim(0, max_k - 1)
            ax.grid(True, **GRID)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if row_i == 0:
                ax.set_title(title_prefix + layout, pad=3)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row_i == len(metrics) - 1:
                ax.set_xlabel("steps since onset")
    for ax in axes[1]:
        ax.set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=len(seen), frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.4, h_pad=0.5)
    save(fig, out_stem)


# --------------------------------------------------------------------------
# (a) paired traces
# --------------------------------------------------------------------------


def kitchen_frame(row, step=0, branch="a"):
    """Render the stored onset kitchen with the cooks as they stand at ``step``."""
    import jax.numpy as jnp
    import jaxmarl
    from jaxmarl.environments.overcooked_v3.common import Position
    from jaxmarl.viz.overcooked_v3_visualizer import OvercookedV3Visualizer

    tr = row["trace"]
    env = jaxmarl.make("overcooked_v3", layout=row["layout"], max_steps=600, random_agent_positions=False)
    import jax

    _, state = env.reset(jax.random.PRNGKey(0))
    xy = np.asarray(tr[f"xy_{branch}"][step])
    state = state.replace(
        grid=jnp.asarray(np.asarray(tr["grid"]), dtype=state.grid.dtype),
        agents=state.agents.replace(
            pos=Position(x=jnp.asarray(xy[:, 0]), y=jnp.asarray(xy[:, 1])),
            dir=jnp.asarray(tr[f"dir_{branch}"][step]),
            inventory=jnp.asarray(tr[f"inv_{branch}"][step]),
        ),
    )
    viz = OvercookedV3Visualizer(tile_size=PX, countdown_numbers=False, alert_lamp=False)
    return np.asarray(viz._render_frame(state))


def pick_representative(rows, min_window):
    """Per kitchen, the traced onset whose window action divergence is closest
    to the kitchen's median (ties: the longer window)."""
    picks = {}
    for layout in ordered({r["layout"] for r in rows}, core.LAYOUTS):
        sel = [r for r in rows if r["layout"] == layout and r["act_diff_window"] is not None]
        traced = [r for r in sel if "trace" in r and r["window_len"] >= min_window] or \
                 [r for r in sel if "trace" in r]
        if not traced:
            continue
        median = float(np.median([r["act_diff_window"] for r in sel]))
        picks[layout] = min(traced, key=lambda r: (abs(r["act_diff_window"] - median), -r["window_len"]))
    return picks


def draw_route(ax, xy, colour, dashed, offset):
    xy = np.asarray(xy, dtype=float)
    pts = (xy + 0.5 + offset) * PX
    ax.plot(pts[:, 0], pts[:, 1], color=colour, lw=1.1, ls=(0, (3, 1.5)) if dashed else "-",
            solid_capstyle="round", zorder=6)
    ax.plot(*pts[0], marker="o", ms=4.2, mfc="white", mec=colour, mew=1.0, zorder=7)
    ax.plot(*pts[-1], marker="o", ms=3.4, color=colour, zorder=7)


def plot_traces(rows, setting, out_stem, trace_steps, min_window):
    rows = [r for r in rows if r["setting"] == setting]
    picks = pick_representative(rows, min_window)
    if not picks:
        print(f"no traced onsets for {setting}")
        return
    layouts = list(picks)
    frames = {}
    for layout, r in picks.items():
        frames[layout] = {b: kitchen_frame(r, 0, b) for b in ("a", "b")}
    widths = [frames[l]["a"].shape[1] for l in layouts]
    heights = [frames[l]["a"].shape[0] for l in layouts]
    # full text width for the seven kitchens; fewer (a smoke test) keep the panel size
    fig_w = WIDTH * min(1.0, len(layouts) / len(core.LAYOUTS))
    panel_w = fig_w / sum(widths) * np.array(widths)
    fig_h = 2 * max(h / w * pw for h, w, pw in zip(heights, widths, panel_w)) + 0.75
    fig, axes = plt.subplots(2, len(layouts), figsize=(fig_w, fig_h), squeeze=False,
                             gridspec_kw=dict(width_ratios=widths, wspace=0.05, hspace=0.08))
    for col, layout in enumerate(layouts):
        r = picks[layout]
        tr = r["trace"]
        n = max(1, min(r["window_len"], trace_steps, len(tr["xy_a"]) - 1))
        mask = np.asarray(tr["change_mask"])
        diff_steps = sum(tuple(a) != tuple(b) for a, b in zip(r["act_a"][:n], r["act_b"][:n]))
        for row_i, (branch, label) in enumerate((("a", "Alert visible"), ("b", "Alert masked"))):
            ax = axes[row_i, col]
            ax.imshow(frames[layout][branch], interpolation="nearest")
            for y, x in zip(*np.nonzero(mask)):
                ax.add_patch(Rectangle((x * PX + 3, y * PX + 3), PX - 6, PX - 6, fill=False,
                                       edgecolor=FRAME, lw=1.0, zorder=5))
            xy = np.asarray(tr[f"xy_{branch}"][: n + 1])
            for agent in (0, 1):
                draw_route(ax, xy[:, agent], AGENT_COLOURS[agent], dashed=agent == 1,
                           offset=-0.12 if agent == 0 else 0.12)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if row_i == 0:
                ax.set_title(layout, pad=2)
            else:
                ax.set_xlabel(
                    f"seed {r['seed']}, t={r['onset_step']}, {n} st.\n"
                    f"differ {diff_steps}/{n}, JS {r['js_shadow_window']:.2f}",
                    fontsize=SIZES["tick"] - 0.9, labelpad=2,
                )
            if col == 0:
                ax.set_ylabel(label)
    fig.suptitle(f"{SETTING_LABEL[setting]}: routes from the onset until the change "
                 f"(at most {trace_steps} steps)", fontsize=SIZES["axis"], y=1.0)
    save(fig, out_stem)


# --------------------------------------------------------------------------


def summary(rows, path):
    keys = sorted({(r["setting"], r["layout"]) for r in rows},
                  key=lambda k: (list(core.SETTINGS).index(k[0]), list(core.LAYOUTS).index(k[1])))
    fields = ["setting", "layout", "seeds", "onsets", "window_len_mean", "act_diff_window",
              "js_shadow_window", "js_instant_window", "first_diff_step_median",
              "return_window_a", "return_window_b", "return_post_a", "return_post_b"]
    with open(path, "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields)
        w.writeheader()
        for setting, layout in keys:
            sel = [r for r in rows if r["setting"] == setting and r["layout"] == layout]
            mean = lambda k: float(np.mean([r[k] for r in sel if r.get(k) is not None])) \
                if any(r.get(k) is not None for r in sel) else ""  # noqa: E731
            firsts = [r["first_diff_step"] for r in sel if r["first_diff_step"] is not None]
            w.writerow(dict(
                setting=setting, layout=layout, seeds=len({r["seed"] for r in sel}), onsets=len(sel),
                window_len_mean=mean("window_len"), act_diff_window=mean("act_diff_window"),
                js_shadow_window=mean("js_shadow_window"), js_instant_window=mean("js_instant_window"),
                first_diff_step_median=float(np.median(firsts)) if firsts else "",
                return_window_a=mean("return_window_a"), return_window_b=mean("return_window_b"),
                return_post_a=mean("return_post_a"), return_post_b=mean("return_post_b"),
            ))
    print(f"wrote {path}")


def save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {stem}.pdf/.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--in", dest="inp", default=str(core.ROOT / "outputs/alert_window_probe/divergence"))
    parser.add_argument("--out", default=str(core.ROOT / "outputs/alert_window_probe/figures"))
    parser.add_argument("--trace-setting", nargs="+", default=None,
                        help="Settings to draw trace panels for (default: every setting present).")
    parser.add_argument("--trace-steps", type=int, default=30, help="Most steps of a route drawn.")
    parser.add_argument("--min-window", type=int, default=8, help="Prefer onsets with windows this long.")
    parser.add_argument("--max-k", type=int, default=40, help="Steps since onset on the curves' x axis.")
    parser.add_argument("--min-n", type=int, default=10, help="Hide curve points with fewer onsets.")
    args = parser.parse_args(argv)
    style()
    rows = load(args.inp, kind="onset")
    if not rows:
        raise SystemExit(f"no rows in {args.inp}")
    out = Path(args.out)
    plot_curves(rows, out / "divergence_curves", args.max_k, args.min_n)
    for setting in args.trace_setting or ordered({r["setting"] for r in rows}, core.SETTINGS):
        plot_traces(rows, setting, out / f"traces_{setting}", args.trace_steps, args.min_window)
    summary(rows, out / "divergence_summary.csv")


if __name__ == "__main__":
    main()
