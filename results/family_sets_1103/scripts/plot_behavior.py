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
SINGLE_KITCHEN=1 (11-26, user: the single-kitchen specialists against the same method trained on the same kitchens,
A + B-G, method by method): one line / bar per method instead of per alert length (alert 20, plan "all"), and
three figures instead of two -- *_sp / *_xp: the method trained on every kitchen (behavior_rollouts.py --method full
etc., data/behavior/alert-20/<FULL[m]>), its SP and its XP pairs; *_sk: its single-kitchen specialists
(single_kitchen_eval.py --record, data/behavior/alert-20/single_<m>), SP pairs (no alert for them, so no dots). A method
is drawn once its specialists' records exist (11-27, user: E3T too); its SP / XP lines once the all-kitchen records
exist too, and each figure's legend names only the methods it draws. Written to single_kitchen_figures/behavior/<folder>/ (behavior/ is left as it is).
    METHOD=rnn PLAN=train_test PYTHONPATH=results/family_sets_1103/scripts python results/family_sets_1103/scripts/plot_behavior.py
    SINGLE_KITCHEN=1 PYTHONPATH=results/family_sets_1103/scripts python results/family_sets_1103/scripts/plot_behavior.py
BY_METHOD=1 [PLAN=train|all] (11-27, user): one line / bar per method (IPPO, FCP, E3T, UPD, PBT, MEP), alert 20, SP and
XP figures, into behavior/by_method/<plan>/<folder>/ -- PLAN train the runs on A + B-E, PLAN all the runs on A + B-G.
    BY_METHOD=1 PLAN=train PYTHONPATH=results/family_sets_1103/scripts python results/family_sets_1103/scripts/plot_behavior.py"""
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
# 11-26: what one figure draws -- SERIES: key -> (legend label, colour); FIGS: file suffix -> per series key the
# (condition folder, method folder, pair type, alert steps) of its records. By default the alert lengths of METHOD,
# an XP and an SP figure.
SERIES = {c: (n, col) for c, (n, col, _) in CONDS.items()}
FIGS = {"xp": lambda c: (c, METHOD, "XP", CONDS[c][2]), "sp": lambda c: (c, METHOD, "SP", CONDS[c][2])}
CONTEXT = {}  # file suffix -> what the figure's note names in brackets (default: method and plan)
SINGLE = os.environ.get("SINGLE_KITCHEN") == "1"
if SINGLE:  # 11-26 (user): per method, trained on every kitchen (SP, XP) and single-kitchen specialists (SK), alert 20
    PLAN = "all"; OUT = os.path.join(HERE, "single_kitchen_figures", "behavior")  # 11-26 (user): B-G evenly
    # method -> (label, colour as plot_baselines_1117.py, records of the all-kitchen runs, of the specialists); the
    # all-kitchen FCP / E3T / UPD / PBT / MEP are recorded once trained (behavior_rollouts.py needs their projects then)
    SK_METHODS = {"ippo": ("IPPO", "#2a78d6", "full", "single_ippo"), "fcp": ("FCP", "#eb6834", "fcp_full", "single_fcp"),
                  "e3t": ("E3T", "#1A9E77", "e3t_full", "single_e3t"), "upd": ("UPD", "#7B4FB8", "upd_full", "single_upd"),
                  "pbt": ("PBT", "#C2378B", "pbt_full", "single_pbt"), "mep": ("MEP", "#B08900", "mep_full", "single_mep")}
    SK_METHODS = {m: v for m, v in SK_METHODS.items() if os.path.isdir(os.path.join(ROOT, "alert-20", v[3], PLAN))}
    SERIES = {m: v[:2] for m, v in SK_METHODS.items()}
    FIGS = {"sp": lambda m: ("alert-20", SK_METHODS[m][2], "SP", 20), "xp": lambda m: ("alert-20", SK_METHODS[m][2], "XP", 20),
            "sk": lambda m: ("alert-20", SK_METHODS[m][3], "SP", None)}
    CONTEXT = {"sp": "SP, trained on A + B-G", "xp": "XP, trained on A + B-G", "sk": "SK, single-kitchen specialists"}
BY_METHOD = os.environ.get("BY_METHOD") == "1"
if BY_METHOD:  # 11-27 (user: "행동평가 지표를 alert별 대신 메소드별로", B-E first, every kitchen once trained): alert 20,
    # one line / bar per method; PLAN train = the baselines trained on A + B-E on their own kitchens (records
    # behavior_rollouts.py --method rnn / fcp / e3t / upd / pbt / mep), PLAN all = the same methods trained on A + B-G
    PLAN = os.environ.get("PLAN", "train")
    _folders = {"train": ("rnn", "fcp", "e3t", "upd", "pbt", "mep"),
                "all": ("full", "fcp_full", "e3t_full", "upd_full", "pbt_full", "mep_full")}[PLAN]
    _labels = (("IPPO", "#2a78d6"), ("FCP", "#eb6834"), ("E3T", "#1A9E77"), ("UPD", "#7B4FB8"), ("PBT", "#C2378B"),
               ("MEP", "#B08900"))  # the colours of plot_baselines_1117.py
    SERIES = {f: lc for f, lc in zip(_folders, _labels) if os.path.isdir(os.path.join(ROOT, "alert-20", f, PLAN))}
    FIGS = {"sp": lambda f: ("alert-20", f, "SP", 20), "xp": lambda f: ("alert-20", f, "XP", 20)}
    _on = {"train": "trained on A + B-E, train plan", "all": "trained on A + B-G, all plan"}[PLAN]
    CONTEXT = {"sp": f"SP, {_on}", "xp": f"XP, {_on}"}
    OUT = os.path.join(HERE, "behavior", "by_method", PLAN)
SETS = [("split_2_family", "Partition 1"), ("split_3_family", "Partition 2"), ("outage_2_family", "Blackout 1"),
        ("outage_3_family", "Blackout 2"), ("distance_2_family", "Inversion 1"), ("distance_3_family", "Inversion 2")]
PARTITION, BLACKOUT = SETS[:2], SETS[2:4]
KITCHENS = ("A | train | F | train | G | train" if PLAN == "train_test" else
            "A | five of B-G in a shuffled order" if PLAN == "all" else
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


def records(cond, method, s):
    f = os.path.join(ROOT, cond, method, PLAN, f"{s}.npz")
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


def header(fig, h_in, title, note, fk, bars=False, keys=None):
    """Title (what the figure shows), a one-line note, and the alert-length (method) legend, above the panels; keys:
    the series the figure draws (11-27: a method without all-kitchen records is left out of the SP / XP legends)."""
    # 11-10 (user): no big title on top -- the note says what the figure is
    context = CONTEXT.get(fk, f"{METHOD_NAME}, {PLAN_NAME}")
    fig.text(0.5, 1.0 + 0.9 / h_in, textwrap.fill(f"{title} ({context}). {note}", 130), ha="center",
             va="center", fontsize=6.9, color="#5F6368")
    shown = [v for k, v in SERIES.items() if keys is None or k in keys]
    h = [plt.Rectangle((0, 0), 1, 1, color=c) if bars else plt.Line2D([0], [0], color=c, lw=1.4) for _, c in shown]
    fig.legend(h, [n for n, _ in shown], ncol=max(6, len(shown)) if not (SINGLE or BY_METHOD) else len(shown), loc="upper center",
               bbox_to_anchor=(0.5, 1.0 + 0.55 / h_in), frameon=False, handlelength=1.4, columnspacing=1.0)


def label(ax, text):
    ax.text(0.005, 0.97, text, transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color="#30343B",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))


def lines(folder, name, key, sets, ylabel, title, note, k=1, episode=False):
    os.makedirs(os.path.join(OUT, folder), exist_ok=True)
    x = None if episode else np.arange(-WINDOW[key][0], WINDOW[key][1])
    top = None
    if SINGLE or BY_METHOD:  # 11-26 (user: "y축 스케일을 통일"): one y range for the SK / SP / XP figures and all their rows
        vals = [smooth(np.nanmean(v, 0), k) for fk, src in FIGS.items() for s, _ in sets for sk in SERIES
                for v in [D.get(src(sk)[:2] + (s,), {}).get(src(sk)[2], {}).get(key)] if v is not None and len(v)]
        top = 1.05 * max((np.nanmax(y) for y in vals), default=0) or None
    for fk, src in FIGS.items():
        h_in = 1.6 * len(sets) + 0.5
        fig, axes = plt.subplots(len(sets), 1, figsize=(7.03, h_in), sharex=True, squeeze=False)
        drawn = False; keys = set()
        for ax, (s, sname) in zip(axes[:, 0], sets):
            for sk, (cname, col) in SERIES.items():
                cond, method, typ, warn = src(sk)
                v = D.get((cond, method, s), {}).get(typ, {}).get(key)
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
                drawn = True; keys.add(sk)
                # a dot where each alert starts (11-10, user)
                if warn:
                    # in a change view that runs to +75 the next change's alert too (11-10, user)
                    for xa in ([c - warn for c in range(75, len(y), 75)] if episode else
                               [-warn] + ([75 - warn] if WINDOW[key][1] >= 75 else [])):
                        i = int(np.searchsorted(xs, xa))
                        if 0 <= i < len(xs) and np.isfinite(ys[i]):
                            ax.plot(xs[i], ys[i], "o", ms=3.0 if episode else 5.0, color=col, mec="none", zorder=2)  # with its line
            if episode:
                if PLAN == "train_test" and not SINGLE:  # the unseen kitchens F and G (3rd and 5th stretch)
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
            style(ax); ax.set_ylabel(ylabel, fontsize=7.2); label(ax, f"{sname} · {fk.upper()}")
            if top:
                ax.set_ylim(0, top)
        if not drawn:
            plt.close(fig); continue
        axes[-1, 0].set_xlabel("Episode step" if episode else "Steps from the change")
        header(fig, h_in, title, note, fk, keys=keys)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, folder, f"{name}_{fk}.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


def bars(folder, key, sets, ylabel, title, note):
    os.makedirs(os.path.join(OUT, folder), exist_ok=True)
    top = None
    if SINGLE or BY_METHOD:  # 11-26 (user: "y축 스케일을 통일"): one y range for the SK / SP / XP bar figures
        vals = [v[0] for fk, src in FIGS.items() for s, _ in sets for sk in SERIES
                for v in [M.get(f"{src(sk)[1]}/{src(sk)[0]}/{PLAN}/{s}", {}).get(src(sk)[2], {}).get(key)] if v]
        top = 1.08 * max(vals, default=0) or None
    for fk, src in FIGS.items():
        h_in = 2.0
        fig, ax = plt.subplots(figsize=(7.03 if len(sets) > 2 else 3.5, h_in))
        w = 0.8 / max(len(SERIES), 6 if SINGLE or BY_METHOD else 1); drawn = False; keys = set()  # 11-26: methods as wide as six alert bars
        for i, (s, sname) in enumerate(sets):
            for j, (sk, (cname, col)) in enumerate(SERIES.items()):
                cond, method, typ, _ = src(sk)
                v = M.get(f"{method}/{cond}/{PLAN}/{s}", {}).get(typ, {}).get(key)
                if v:
                    ax.bar(i + (j - (len(SERIES) - 1) / 2) * w, v[0], w * 0.9, color=col, zorder=2); drawn = True; keys.add(sk)
        if not drawn:
            plt.close(fig); continue
        ax.set_xticks(range(len(sets)), [n for _, n in sets]); ax.set_ylabel(ylabel)
        style(ax); ax.grid(axis="x", visible=False)
        if top:
            ax.set_ylim(0, top)
        header(fig, h_in, title, note, fk, bars=True, keys=keys)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, folder, f"bars_{fk}.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


D = {}
for cond, method in {src(sk)[:2] for src in FIGS.values() for sk in SERIES}:
    for s, _ in SETS:
        b = records(cond, method, s)
        if b is not None:
            D[(cond, method, s)] = series(b)
M = json.load(open(os.path.join(ROOT, "metrics.json")))

EP = (f"Lines: kitchen changes ({KITCHENS}){'; shaded: unseen kitchens' if PLAN == 'train_test' and not SINGLE else ''}; "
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
