"""Hierarchical agent of 11-20 (user): a high-level action, executed by a low-level policy.

policies.py  the low-level networks and their act() functions (option policy, preparation policy)
common.py    frozen IPPO partners, the interaction / feasibility rules of the options, parameter grafting
option_train.py  piece A, the option policy (one goal-conditioned policy for the seven interaction types)
prep_train.py    piece B, the coordination-preparation policy (acts in the alert windows only)
selector.py      (11-24) the high-level selector: 7 types + PREPARE, masks, decision points, partner predictor
selector_train.py  the selector, SMDP PPO over decisions on the frozen low level (PARTNER_PRED on / off)
evaluate.py      whole-episode scores on the palette plans (prep, selector), and the option policy's per-type success
"""
