"""Behaviour of the palette 1103 policies around kitchen changes (11-10), from the step records of behavior_rollouts.py:
one line or bar per alert length (none, 5, 10, 15, 20, random 5-20), one map per row, SP and XP in separate files
(*_sp, *_xp). One folder per behaviour in behavior/<method>/<plan>/ (11-10, user):
  points/   episode: team points per step over the whole episode (mean of the next 20 steps)
            change: every change lined up at its step (0 = the new kitchen is in place), 25 steps before to 75 after
  stay/     share of "stay" actions -- episode (5-step running mean), change, and bars (per change, per map)
  split/    Partition: both agents in different rooms --
            episode: of the kitchen in place until 25 steps after a change, then of the next kitchen (blank in the last
            stretch after that); blank where that kitchen does not part the floor or an agent stands on one of its walls
            change: of the coming kitchen, among changes that part the floor, 50 steps before (25 after the previous change)
            to 25 after; bars: at the change
  stock/    Blackout: onions / plates within reach of the rooms that lose every pile of that kind at a change (held by an
            agent standing there or on a counter beside them; behavior_metrics.deprived) -- change: 75 steps before to 75
            after (there is no whole-episode reference: the rooms that lose a kind differ per change); bars: at the change
  handoff/, path_eff/, dead_face/   bars: the per-change metrics of behavior_metrics.py (data/behavior/metrics.json)
Dots mark where each alert starts (not for the random alert); in the episode views solid lines are the changes and the
unseen kitchens (train_test plan) are shaded.
    METHOD=rnn PLAN=train_test PYTHONPATH=results/family_sets_1103/scripts python results/family_sets_1103/scripts/plot_behavior.py"""
import json, os, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from behavior_metrics import rooms, room_kinds, deprived, deprived_stock

HERE = "results/family_sets_1103"; ROOT = os.path.join(HERE, "data", "behavior")
METHOD = os.environ.get("METHOD", "rnn"); PLAN = os.environ.get("PLAN", "train_test")
OUT = os.path.join(HERE, "behavior", METHOD, PLAN)
# alert length -> (label, colour, steps of warning): a single-hue ramp, random in orange (as the alert-sweep figures)
CONDS = {"alert-00": ("No alert", "#C6DBEF", None), "alert-05": ("5 steps", "#9ECAE1", 5),
         "alert-10": ("10 steps", "#6BAED6", 10), "alert-15": ("15 steps", "#3182BD", 15),
         "alert-20": ("20 steps", "#08519C", 20), "alert-rd": ("Random 5-20", "#E6550D", None)}
SETS = [("split_2_family", "Partition 1"), ("split_3_family", "Partition 2"), ("outage_2_family", "Blackout 1"),
        ("outage_3_family", "Blackout 2"), ("distance_2_family", "Inversion 1"), ("distance_3_family", "Inversion 2")]
PARTITION, BLACKOUT = SETS[:2], SETS[2:4]
KITCHENS = ("A | train | F | train | G | train" if PLAN == "train_test" else
            "A | B-E in a shuffled order | the first of them again")
# change windows: steps before and after the change (the stock looks a whole stretch back, 11-10 user)
# split: from 25 steps after the previous change to 25 after this one, against this change's rooms (11-10 user)
# 11-10 (user): 25 steps is the unit everywhere (window edges, the grey line, the split reference, the x grid)
WINDOW = {"points": (25, 75), "stay": (25, 75), "split": (50, 25), "stock": (75, 75)}
AHEAD = 25
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
                     "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
                     "legend.fontsize": 7.5, "axes.edgecolor": "#98A1AA", "xtick.color": "#98A1AA", "ytick.color": "#98A1AA",
                     "xtick.labelcolor": "#30343B", "ytick.labelcolor": "#30343B", "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5})


def records(cond, s):
    f = os.path.join(ROOT, cond, METHOD, PLAN, f"{s}.npz")
    return dict(np.load(f)) if os.path.exists(f) else None  # one read per array (npz keys reload on access)


def series(b):
    """Per pair type: whole-episode rows (ep_points, ep_stay, ep_split) and change-aligned rows (points, stay, split,
    stock), each row one episode / one change."""
    T = b["reward"].shape[2]; out = {}; cache = {}

    def parted(S):
        k = S.tobytes()
        if k not in cache:
            lab, n = rooms(S); cache[k] = lab if sum(1 for r in room_kinds(S, lab, n) if r) >= 2 else None
        return cache[k]

    def apart(lab, p):
        ra, rb = lab[p[0, 1], p[0, 0]], lab[p[1, 1], p[1, 0]]
        return float(ra != rb) if ra >= 0 and rb >= 0 else np.nan

    for p in range(len(b["pairs"])):
        d = out.setdefault(str(b["pair_type"][p]), {})
        for e in range(b["pos"].shape[1]):
            ph, st, pos, inv, items = b["phase"][p, e], b["static"][p, e], b["pos"][p, e], b["inv"][p, e], b["items"][p, e]
            stay = (b["action"][p, e] == 4).mean(1) if "action" in b else None
            d.setdefault("ep_points", []).append(b["reward"][p, e])
            if stay is not None:
                d.setdefault("ep_stay", []).append(stay)
            # 11-10 (user): rooms of the kitchen in place until AHEAD steps after a change, then of the next kitchen
            # (the last stretch has no next kitchen: blank after its first AHEAD steps)
            bounds = [0] + [t for t in range(1, T) if ph[t] != ph[t - 1]] + [T]
            ahead = np.full(T, np.nan)
            for t in range(T):
                k = max(i for i, c0 in enumerate(bounds[:-1]) if c0 <= t)
                if t - bounds[k] >= AHEAD and bounds[k + 1] == T:
                    continue
                ref = st[bounds[k]] if t - bounds[k] < AHEAD else st[bounds[k + 1]]
                lab = parted(ref)
                if lab is not None:
                    ahead[t] = apart(lab, pos[t])
            d.setdefault("ep_split", []).append(ahead)
            for c in [t for t in range(1, T) if ph[t] != ph[t - 1]]:
                S0, S1 = st[c - 1], st[c]

                def win(key):
                    pre, post = WINDOW[key]
                    return range(c - pre, c + post) if c - pre >= 0 and c + post <= T else None
                if (r := win("points")) is not None:
                    d.setdefault("points", []).append(b["reward"][p, e, r.start:r.stop])
                    if stay is not None:
                        d.setdefault("stay", []).append(stay[r.start:r.stop])
                lab = parted(S1)
                if lab is not None and (r := win("split")) is not None:
                    d.setdefault("split", []).append(np.array([apart(lab, pos[t]) for t in r]))
                dep = deprived(S0, S1)
                if dep and (r := win("stock")) is not None:
                    d.setdefault("stock", []).append(np.array([deprived_stock(dep, S1, inv[t], pos[t], items[t]) for t in r],
                                                              float))
    return {t: {k: np.asarray(v) for k, v in d.items()} for t, d in out.items()}


def smooth(x, k):
    """k > 1: centred k-step running mean; k < -1: mean of the next -k steps (this one included, fewer at the end)."""
    if k < -1:
        c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x))]); n = len(x); i = np.arange(n); j = np.minimum(i - k, n)
        return (c[j] - c[i]) / (j - i)
    if k <= 1:
        return x
    return np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def style(ax):
    ax.grid(color="#DDE2E7", lw=0.65); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)


METHOD_NAME = {"rnn": "IPPO-RNN", "fcp": "FCP"}.get(METHOD, METHOD)
PLAN_NAME = {"train_test": "train + test plan", "train": "train plan", "test": "test plan"}.get(PLAN, PLAN)
TYPE_NAME = {"SP": "SP (self-play)", "XP": "XP (cross-play)"}


def header(fig, h_in, title, note, typ, bars=False):
    """Title (what the figure shows), a one-line note, and the alert-length legend, above the panels."""
    # 11-10 (user): no big title on top -- the note says what the figure is
    fig.text(0.5, 1.0 + 0.9 / h_in, textwrap.fill(f"{title} ({METHOD_NAME}, {PLAN_NAME}). {note}", 130), ha="center",
             va="center", fontsize=6.9, color="#5F6368")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) if bars else plt.Line2D([0], [0], color=c, lw=1.4) for _, c, _ in CONDS.values()]
    fig.legend(h, [n for n, _, _ in CONDS.values()], ncol=6, loc="upper center",
               bbox_to_anchor=(0.5, 1.0 + 0.55 / h_in), frameon=False, handlelength=1.4, columnspacing=1.0)


def label(ax, text):
    ax.text(0.005, 0.97, text, transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color="#30343B",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))


def lines(folder, name, key, sets, ylabel, title, note, k=1, episode=False):
    os.makedirs(os.path.join(OUT, folder), exist_ok=True)
    x = None if episode else np.arange(-WINDOW[key][0], WINDOW[key][1])
    for typ in ("XP", "SP"):
        h_in = 1.6 * len(sets) + 0.5
        fig, axes = plt.subplots(len(sets), 1, figsize=(7.03, h_in), sharex=True, squeeze=False)
        drawn = False
        for ax, (s, sname) in zip(axes[:, 0], sets):
            for cond, (cname, col, warn) in CONDS.items():
                v = D.get((cond, s), {}).get(typ, {}).get(key)
                if v is None or not len(v):
                    continue
                with np.errstate(all="ignore"), np.testing.suppress_warnings() as sup:
                    sup.filter(RuntimeWarning)
                    y = np.nanmean(v, 0)
                xs = np.arange(len(y)) if episode else x; ys = smooth(y, k)
                # 11-10 (user): no line across a step where the reference kitchen moves on (split, 25 steps after a change)
                cut = [c + AHEAD for c in range(0, len(y) - 75, 75)] if key == "ep_split" else []
                px, py = np.insert(xs.astype(float), cut, np.nan), np.insert(ys, cut, np.nan)
                ax.plot(px, py, color=col, lw=0.9 if episode else 1.1)
                drawn = True
                # a dot where each alert starts (11-10, user)
                if warn:
                    # in a change view that runs to +75 the next change's alert too (11-10, user)
                    for xa in ([c - warn for c in range(75, len(y), 75)] if episode else
                               [-warn] + ([75 - warn] if WINDOW[key][1] >= 75 else [])):
                        i = int(np.searchsorted(xs, xa))
                        if 0 <= i < len(xs) and np.isfinite(ys[i]):
                            ax.plot(xs[i], ys[i], "o", ms=3.0 if episode else 5.0, color=col, mec="none", zorder=2)  # with its line
            if episode:
                if PLAN == "train_test":  # the unseen kitchens F and G (3rd and 5th stretch)
                    for a0 in (150, 300):
                        ax.axvspan(a0, a0 + 75, color="#F2E6D9", lw=0, zorder=0)
                for c in range(75, 450, 75):
                    ax.axvline(c, color="#5F6368", lw=0.6)
                ax.set_xticks(range(0, 451, 75)); ax.set_xticks(range(0, 451, 25), minor=True); ax.set_xlim(0, 450)
                ax.grid(which="minor", axis="x", color="#DDE2E7", lw=0.65)
            else:
                ax.axvline(0, color="#5F6368", lw=0.7)
                ax.axvline(-25, color="#98A1AA", lw=0.6)  # 11-10 (user): a line 25 steps before too
                ax.set_xticks(range(-75, 76, 25)); ax.set_xlim(x[0] - 1, x[-1] + 1)
            style(ax); ax.set_ylabel(ylabel, fontsize=7.2); label(ax, f"{sname} · {typ}")
        if not drawn:
            plt.close(fig); continue
        axes[-1, 0].set_xlabel("Episode step" if episode else "Steps from the change")
        header(fig, h_in, title, note, typ)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, folder, f"{name}_{typ.lower()}.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


def bars(folder, key, sets, ylabel, title, note):
    os.makedirs(os.path.join(OUT, folder), exist_ok=True)
    for typ in ("XP", "SP"):
        h_in = 2.0
        fig, ax = plt.subplots(figsize=(7.03 if len(sets) > 2 else 3.5, h_in))
        w = 0.8 / len(CONDS); drawn = False
        for i, (s, sname) in enumerate(sets):
            for j, (cond, (cname, col, _)) in enumerate(CONDS.items()):
                v = M.get(f"{METHOD}/{cond}/{PLAN}/{s}", {}).get(typ, {}).get(key)
                if v:
                    ax.bar(i + (j - (len(CONDS) - 1) / 2) * w, v[0], w * 0.9, color=col, zorder=2); drawn = True
        if not drawn:
            plt.close(fig); continue
        ax.set_xticks(range(len(sets)), [n for _, n in sets]); ax.set_ylabel(ylabel)
        style(ax); ax.grid(axis="x", visible=False)
        header(fig, h_in, title, note, typ, bars=True)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, folder, f"bars_{typ.lower()}.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


D = {}
for cond in CONDS:
    for s, _ in SETS:
        b = records(cond, s)
        if b is not None:
            D[(cond, s)] = series(b)
M = json.load(open(os.path.join(ROOT, "metrics.json")))

EP = (f"Lines: kitchen changes ({KITCHENS}){'; shaded: unseen kitchens' if PLAN == 'train_test' else ''}; "
      "dots: alert starts.")
CH = "Every change lined up at step 0 (grey line: 25 steps before); dots: alert starts."
lines("points", "episode", "ep_points", SETS, "Points / step", "Team points over the episode", EP + " Mean of the next 20 steps.", k=-20,
      episode=True)
lines("points", "change", "points", SETS, "Points / step", "Team points around a change", CH + " Mean of the next 20 steps.", k=-20)
lines("stay", "episode", "ep_stay", SETS, "Stay rate", "Share of stay actions over the episode", EP + " 5-step mean.", k=5,
      episode=True)
lines("stay", "change", "stay", SETS, "Stay rate", "Share of stay actions around a change", CH)
bars("stay", "stay", SETS, "Stay rate", "Share of stay actions per change", "Mean over the 75 steps after each change.")
lines("split", "episode", "ep_split", PARTITION, "Split rate", "Agents in different rooms over the episode",
      "Rooms of the current kitchen until 25 steps after a change, then of the next one; blank: one room. " + EP,
      episode=True)
lines("split", "change", "split", PARTITION, "Split rate", "Agents in different rooms around a parting change",
      "Rooms of the new kitchen, from 25 steps after the previous change to 25 after this one. " + CH)
bars("split", "split", PARTITION, "Split rate", "Agents in different rooms after a parting change",
     "Share of parting changes that find the two agents in different rooms.")
lines("stock", "change", "stock", BLACKOUT, "Items", "Stock of the lost item around a Blackout change",
      "Onions / plates held or on counters in the rooms that lose that pile. " + CH)
bars("stock", "stock", BLACKOUT, "Items", "Stock of the lost item at a Blackout change",
     "Onions / plates held or on counters in the rooms that lose that pile, at the change.")
bars("handoff", "handoff", SETS, "Handoffs", "Handoffs per change",
     "Items one agent put on a counter and the other picked up, in the 75 steps after a change.")
bars("path_eff", "path_eff", SETS, "Path efficiency", "Path efficiency after a change",
     "Shortest walk / steps taken, onion and soup carries in the 75 steps after a change (1 = straight).")
bars("dead_face", "dead_face", BLACKOUT, "Steps", "Steps facing a removed station",
     "Steps the agents faced a station cell the change turned into wall, in the 75 steps after it.")
print("wrote", OUT)
