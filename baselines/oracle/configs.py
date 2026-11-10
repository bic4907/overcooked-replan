"""Tuned controller options, per map and optionally per setting.

``CONFIGS[name][map]`` holds the options for a map; a key ``"<map>@<setting>"``
overrides them for one setting. They were chosen by ``tune.py`` on tuning
episodes (reset keys 5000+), never on the reported ones (1000+).
"""

from __future__ import annotations

CONFIGS: dict = {
    "default": {},
    # tune.py --tag t2: planner weights, 20 trials per map (p100 x1, p01 x2, p10 x1 tuning episodes)
    "t2": {
        "distance_0": {
                "w_ing_held": 0.638,
                "w_ing_pot": 2.997,
                "w_full_bonus": 3.487,
                "w_plate": 0.391,
                "w_dish": 15.567,
                "w_handoff": 1.048,
                "w_conc": 0.16,
                "next_batch": 0,
                "staging": 1,
                "w_stock": 1.447,
                "stock_plates": 6,
                "stock_cells": 10,
                "keep_bonus": 0.019,
                "zone_margin": 4,
                "rho": 0.167
            },
        "distance_1": {
                "w_ing_held": 1.342,
                "w_ing_pot": 2.06,
                "w_full_bonus": 3.936,
                "w_plate": 0.425,
                "w_dish": 17.124,
                "w_handoff": 0.595,
                "w_conc": 0.081,
                "next_batch": 1,
                "staging": 1,
                "w_stock": 2.5,
                "stock_plates": 2,
                "stock_cells": 8,
                "keep_bonus": 0.08,
                "zone_margin": 4,
                "rho": 0.327
        },
        "distance_2": {},
        "outage_0": {
                "w_ing_held": 0.323,
                "w_ing_pot": 2.852,
                "w_full_bonus": 3.536,
                "w_plate": 0.849,
                "w_dish": 13.504,
                "w_handoff": 0.895,
                "w_conc": 0.442,
                "next_batch": 0,
                "staging": 0,
                "w_stock": 1.679,
                "stock_plates": 5,
                "stock_cells": 8,
                "keep_bonus": 0.389,
                "zone_margin": 3,
                "rho": 0.335
        },
        "outage_1": {
                "w_ing_held": 0.564,
                "w_ing_pot": 2.621,
                "w_full_bonus": 1.037,
                "w_plate": 1.548,
                "w_dish": 14.015,
                "w_handoff": 0.069,
                "w_conc": 0.281,
                "next_batch": 0,
                "staging": 1,
                "w_stock": 1.381,
                "stock_plates": 4,
                "stock_cells": 8,
                "keep_bonus": 0.354,
                "zone_margin": 4,
                "rho": 0.053
        },
        "split_0": {
                "w_ing_held": 1.306,
                "w_ing_pot": 3.016,
                "w_full_bonus": 2.262,
                "w_plate": 0.703,
                "w_dish": 15.068,
                "w_handoff": 0.607,
                "w_conc": 0.784,
                "next_batch": 1,
                "staging": 1,
                "w_stock": 1.395,
                "stock_plates": 3,
                "stock_cells": 6,
                "keep_bonus": 0.169,
                "zone_margin": 0,
                "rho": 0.247
        },
        "split_1": {
                "w_ing_held": 1.249,
                "w_ing_pot": 2.594,
                "w_full_bonus": 1.863,
                "w_plate": 0.41,
                "w_dish": 16.788,
                "w_handoff": 0.476,
                "w_conc": 0.242,
                "next_batch": 0,
                "staging": 0,
                "w_stock": 2.554,
                "stock_plates": 2,
                "stock_cells": 8,
                "keep_bonus": 0.286,
                "zone_margin": 0,
                "rho": 0.271
        }
},
}


# t2 everywhere, plus the recipe-compatibility discount on the one map whose
# recipe changes with the phase (validation episodes 3000+: +10 on average)
CONFIGS["final"] = {m: dict(v) for m, v in CONFIGS["t2"].items()}
CONFIGS["final"]["distance_0"]["compat"] = 0.3


def options(config: str | None, layout: str, setting: str) -> dict:
    if not config:
        return {}
    table = CONFIGS[config]
    out = dict(table.get("*", {}))
    out.update(table.get(layout, {}))
    out.update(table.get(f"{layout}@{setting}", {}))
    return out

# Round 2: a wider beam (48 instead of 24). With the round-1 fixes in place it pays where it did
# not before: p100 split_1 480 -> 500, distance_0 260 -> 300; validation keys 3000+ (6 episodes,
# p01/p04/p10) mostly ahead (distance_1 +20, distance_0 +17 at p04, outage_1 +13 at p01). Width 64
# is erratic (p100 split_1 400). A larger p01 plate stock on the outage maps looked +8..+21 on
# validation but lost on the test keys, so it is not in. Everything else as "final".
CONFIGS["final2"] = {m: {**v, "width": 48} for m, v in CONFIGS["final"].items()}

# Round 4 (user feedback): final2 plus
# * distance_0 -- driven by pot use: an ingredient hand-over counter is kept for ingredients
#   (handoff_need), plates/dishes are not dropped on it (drop_off_handoff), and a plate is fetched
#   only when a soup is due within plate_lead steps of the walk;
# * distance_2 -- dishes are parked on counters by the coming shortcut while the long route is
#   open and the change may be near (park), then delivered when it opens.
# Validation keys 3000+ (4 episodes, p01/p04/p100): distance_0 270/265/300 -> 285/310/300,
# distance_2 500/480/500 -> 505/530/520. Switched on only there: on split_0/split_1 the
# distance_0 rules cost 80 at p100.
CONFIGS["final3"] = {m: dict(v) for m, v in CONFIGS["final2"].items()}
CONFIGS["final3"]["distance_0"].update(handoff_need=1, drop_off_handoff=1, plate_lead=4)
CONFIGS["final3"]["distance_2"].update(park=1)

# GREEDY mode (round 4): the planner's default weights plus the relay values -- a plate (0.5) or a
# dish (1.0) left on a counter between two rooms. Each cook plans alone and the partner leaves the
# model after its held item, so without them nobody hands anything over in a zone-split kitchen
# (split_0 p01: 75 -> 385 on tuning keys 5000+). The per-map ORACLE weights (final3) do badly when
# each cook plans alone (tuning keys, mean over 7 maps, p01/p04/p100: 189/259/240 vs 318/331/377),
# so GREEDY keeps the defaults. GreedyCook(commit=1) is the default in both versions.
CONFIGS["greedy1"] = {"*": {"w_handoff_plate": 0.5, "w_handoff_dish": 1.0}}

# Round 5 (10-22): the three-thick-wall Partition kitchens (settings.THICK_MAPS). While the floor is
# joined the bays share no counter, so the hard zone rule (never be where a split could cut you off)
# leaves the open phase with no deliveries at all at p01 (ORACLE final3 62 on split_thick_0). Here
# the zones are a cost instead: every plan pays the expected points a trap would cost
# (trap_cost x P(split while the cook is caught in the wrong part), from H, p, the last change and
# the alert; controllers.Oracle.trap_strategy, planner.Planner.trap_loss); the counters reachable
# only from the doorway carry plates towards the pots and dishes towards the windows while it is
# open (door_relay); no plate goes onto a hand-over counter while the other side holds a plate or a
# dish, and none is dropped there (relay_turns: the single doorway counter jammed both ways);
# the next batch is not fetched ahead (next_batch 0: six onions on the few counters of a bay
# blocked the relay). Tuning keys 5000+ (4 episodes x p01/p02/p04/p10, p100 x1; outputs/oracle/LOG.md).
# Only the two new maps get these options; the seven others keep final3 / greedy1 exactly.
_THICK = dict(door_relay=1, next_batch=0, relay_turns=1)
CONFIGS["thick1"] = {m: dict(v) for m, v in CONFIGS["final3"].items()}
CONFIGS["greedy_thick1"] = {m: dict(v) for m, v in CONFIGS["greedy1"].items()}
for _m in ("split_thick_0", "split_thick_1"):
    CONFIGS["thick1"][_m] = dict(_THICK, trap_cost=60, zone_margin=0)
    CONFIGS["greedy_thick1"][_m] = dict(_THICK, trap_cost=40, zone_margin=4)

# Round 5b: a wider ORACLE beam on split_thick_1 (tuning keys 5000+, 4 episodes: mean 343 -> 359,
# p100 360 -> 400; on split_thick_0 it lost 6, so it is not taken there).
CONFIGS["thick2"] = {m: dict(v) for m, v in CONFIGS["thick1"].items()}
CONFIGS["thick2"]["split_thick_1"]["width"] = 48

# Family pools (11-02, settings.FAMILY_SETTINGS): the starting options are the per-map ones the
# Bernoulli / thick-wall rounds chose -- thick2 (ORACLE) and greedy_thick1 (GREEDY) -- with split_2
# read as split_thick_0 (the same kitchen under the family experiment's name). Maps no round tuned
# (outage_3 and the held-out maps) get the defaults (ORACLE: final2's beam width 48).
CONFIGS["fam_base"] = {m: dict(v) for m, v in CONFIGS["thick2"].items()}
CONFIGS["fam_base"]["split_2"] = dict(CONFIGS["thick2"]["split_thick_0"])
for _m in ("outage_3", "split_unseen", "outage_unseen", "distance_unseen"):
    CONFIGS["fam_base"][_m] = {"width": 48}
CONFIGS["greedy_fam_base"] = {m: dict(v) for m, v in CONFIGS["greedy_thick1"].items()}
CONFIGS["greedy_fam_base"]["split_2"] = dict(CONFIGS["greedy_thick1"]["split_thick_0"])
