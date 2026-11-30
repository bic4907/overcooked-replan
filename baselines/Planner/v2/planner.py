"""Joint task planning for both cooks over an abstract, event-timed model.

A *task* is "walk to a working pose of station c and interact with it". Its
duration is read off the pose-distance table (other cooks ignored), plus any
wait: a soup can only be taken once it is cooked, an item on a counter once
it has been put there, a pot refilled once its soup is out. The model applies
the interaction's effect at the step it happens.

Search is a time-synchronous beam: the cook that frees up first picks its
next task, every candidate is a child, duplicates are merged, and the best
``width`` partial plans by discounted progress are kept, until both cooks are
busy past the horizon.

Progress is a potential over the kitchen -- ingredients held or in pots,
full pots, plates that have a soup to go to, dishes -- which telescopes to
the 20 points of a delivery, and each gain is discounted by when it happens,
so the plan that gets the same things done sooner wins.
"""

from __future__ import annotations

from dataclasses import dataclass

INF_T = 10**6

from baselines.Planner.v2.sim import COOK_TIME, COOKED, PLATE, count, counts, ingredient, is_ingredient


@dataclass
class Task:
    cell: tuple  # station (None for wait)
    kind: str  # pick_ing pick_plate pick_counter put_pot put_counter drop soup deliver wait
    pose: int  # working pose chosen
    at: int  # step of the interaction
    item: int = 0  # what is picked or put

    def key(self):
        return (self.cell, self.kind)


class Node:
    __slots__ = ("pots", "counters", "cooks", "score", "first", "reward", "plan", "sig", "pv")

    def __init__(self, pots, counters, cooks, score, first, reward, plan):
        # sig / pv (11-03, speed): the signature and the potential, cached once the node is no
        # longer changed (apply clears them; plan sets pv from apply's return)
        self.sig = None
        self.pv = None
        self.pots = pots  # cell -> [contents, ready_at or None, free_from, last_add, idle_since, idle_acc]
        self.counters = counters  # cell -> [item (0 = empty), from_step]
        self.cooks = cooks  # [[pose, held, free_at, arrived_at], ...]
        self.score = score
        self.first = first  # [Task or None, Task or None]
        self.reward = reward
        self.plan = plan  # tuple of (cook, Task)

    def child(self):
        return Node(
            {c: list(v) for c, v in self.pots.items()},
            {c: list(v) for c, v in self.counters.items()},
            [list(c) for c in self.cooks],
            self.score,
            list(self.first),
            self.reward,
            self.plan,
        )

    def signature(self):
        s = self.sig
        if s is None:
            s = self.sig = (tuple(tuple(c) for c in self.cooks),
                            tuple(sorted((c, v[0], v[1]) for c, v in self.pots.items())),
                            tuple(sorted((c, v[0]) for c, v in self.counters.items() if v[0])))
        return s


DEFAULTS = dict(
    w_ing_held=0.5,
    w_ing_pot=2.5,
    w_full_bonus=2.5,
    w_plate=0.5,
    w_dish=16.0,
    w_handoff=0.3,  # extra for an ingredient left on a counter between two rooms
    w_handoff_plate=0.0,  # extra for a plate left there (up to one per filled pot); GREEDY relays
    w_handoff_dish=0.0,  # extra for a dish left there; GREEDY relays
    w_wait=0.0,  # cost per step a cook waits
    keep_bonus=0.3,
    rho=0.0,  # opportunity cost of a committed cook-step, when ranking partial plans
    w_conc=0.0,  # extra per ingredient beyond the first in a partly filled pot
    next_batch=1,  # a full pot also wants its next batch fetched
    staging=1,  # counters by the pots may hold the next batch
    w_stock=1.0,  # a plate laid in for a phase with no plate pile
    w_idle=0.0,  # cost per pot-step not cooking, over the plan
    time_value=0,  # value soups by estimated delivery time (tvalue) instead of the progress potential
    tv_gamma=0.99,  # its per-step discount
    tv_next_plate=4,  # extra steps assumed for the next batch's plate
    w_churn=0.05,  # cost of moving a plate or dish on or off a counter (breaks ties against shuffling)
    handoff_need=0,
    drop_off_handoff=0,  # drop things on hand-over counters only if no other counter is free  # hand a plate or dish over only if this cook cannot use it itself
    w_park=3.0,  # bonus for a dish parked where the next phase delivers much sooner
    park_cells=4,  # how many parking counters
    park_window=60,  # parking applies when the change may come within this many steps
    park_tail=60,  # ... and not in the last this many steps of the episode
    all_piles=0,
    pile_trip=0,
    staging_radius=0,  # 0: counters touching a pot's working cell; r: up to 6 counters within r moves  # choose the pile by the trip through it to the nearest pot, not by the walk to it  # offer every pile of a kind, not only the one nearest the cook
    stock_after_batch=0,  # lay in stock plates only once every pot's next batch is out of the piles
    plate_gate=1,  # take a plate off a counter only if some soup on the way has no plate in a hand
    plate_lead=-1,  # fetch a plate only if it reaches a pot at most this long before its soup (-1: always)
    compat=0.0,  # discount on a part-filled pot the next recipe cannot finish, when a change may come
    relay_turns=0,  # no plate onto a hand-over counter while the other cook holds a plate or a dish
    relay_pick=0,  # take an item off a counter also when this cook can only pass it on (palette, 10-28)
    relay_ing=0,  # no ingredient onto a hand-over while the other cook holds a plate or dish (1), or also while
    # no pot can take it now (2): the hand-over stays free for what has to come back (11-03, distance_2)
    relay_order=0,  # no plate onto (or dropped on) a hand-over counter while no soup is cooking or done (11-03)
    w_churn_ing=0.0,  # cost of moving an ingredient on or off a plain counter (0: free, as before)
    w_stock_ing=1.0,  # an ingredient laid in for a phase without its pile (controller option ing_stock)
    drop_to_pot=0,  # an ingredient or plate with nowhere to go is put down on the way to the pot, nearest it (palette)
    w_near=0.0,  # extra for an ingredient out of the piles, the nearer its pot the more (palette)
    near_range=10,  # ... falling to 0 at this many moves from the pot
    dish_near=0,  # a dish may wait on a counter by the pots while the next batch goes in (palette, reload)
    free_relays=0,  # in a kitchen of one room, nothing is left on the counters that are the other kitchen's hand-overs
    unjam=0,  # take an item nobody can use off a hand-over when the other cook has something to pass (palette)
    stock_plates=4,  # how many
    stock_cells=6,  # on how many of the counters nearest the pots
)


class Planner:
    def __init__(self, kitchen, width=24, horizon=40, gamma=0.985, max_wait=40, **weights):
        self.kitchen = kitchen
        self.width = width
        self.horizon = horizon
        self.gamma = gamma
        self.max_wait = max_wait
        self.w = dict(DEFAULTS)
        for k, v in weights.items():
            if k in self.w:
                self.w[k] = v
        self._disc = [gamma ** k for k in range(4000)]
        self._pcache = {}
        self._ucache = {}
        self._near_on = bool(self.w["w_near"])
        self.now = 0
        # trap risk (controller option trap_cost): None, or the hazard model of the coming split
        # and where each cook belongs then; set by the controller before each plan
        self.trap = None
        # ingredient stock (controller option ing_stock): kind -> how many to have out of the
        # piles beyond what the pots need, for a coming phase without that pile; set by the
        # controller before each plan
        self.extra_ings = {}
        self.dish_cells = ()  # set per plan (set_context)
        self.relay_free = frozenset()
        self.avoid_cells = frozenset()  # stations left to the partner (GREEDY option infer)
        # set by the controller (option defer_deliver, 11-03): dishes are kept, not delivered, in the last steps
        # before a kitchen that has a window but cannot make new dishes
        self.no_deliver = False

    # -- the potential ---------------------------------------------------

    def potential(self, node, recipe):
        if self.time_value:
            return self.tvalue(node, recipe)
        # memoized (11-03, speed) on everything _potential reads, in the order it reads it, so a hit
        # returns the very float a fresh evaluation would; cleared by set_context
        cooks = node.cooks
        key = (recipe, cooks[0][1], cooks[1][1],
               (cooks[0][0], cooks[1][0]) if self._near_on else None,
               tuple([(v[0], v[1] is None) for v in node.pots.values()]),
               tuple([(c, v[0]) for c, v in node.counters.items() if v[0]]))
        out = self._pcache.get(key)
        if out is None:
            out = self._pcache[key] = self._potential(node, recipe)
        return out

    def tvalue(self, node, recipe):
        """Value of the kitchen as soups to come, each worth 20 discounted by
        an estimate of when it can be delivered.

        Tokens: every correct dish (in a hand or on a counter), every pot's
        soup (cooking, cooked, or still to be filled), and the next batch of
        a pot that is already full. Delivery times are optimistic -- each
        missing ingredient or plate comes from its nearest source, by the cook
        whose hands are free soonest -- but they move with every task, so a
        plan that brings the next delivery forward scores more.
        """
        ph = self.ph
        Dl = ph.Dl
        cost_to = ph.cost_to
        best_spot = ph.best_spot
        now = self.now
        g = self.tv_gamma
        want = self.want
        size = self.size
        dish = recipe | PLATE | COOKED
        legacy = self.legacy_dish if self.legacy else -1
        goals = ph.goals
        cooks = node.cooks

        def to_goal(pose):
            best = INF_T
            for gc in goals:
                d = cost_to[gc][pose]
                if d < best:
                    best = d
            return best + 1

        def nearest(cells, pose):
            best, bc = INF_T, None
            for c in cells:
                d = cost_to[c][pose]
                if d < best:
                    best, bc = d, c
            return best, bc

        # when and where each cook has empty hands: now if empty, else once what
        # it holds is where it goes (an ingredient in the nearest pot, a dish at
        # the window, a plate at the nearest pot and its soup at the window)
        pots_all = list(node.pots)
        free_cooks = []
        for ck in cooks:
            pose, held, t = ck[0], ck[1], ck[2]
            if held == 0:
                free_cooks.append((t, pose))
                continue
            if held & COOKED:
                d, gc = nearest(goals, pose)
                if gc is not None:
                    free_cooks.append((t + d + 1, best_spot[gc][pose]))
                continue
            d, pc = nearest(pots_all, pose)
            if pc is None:
                continue
            sp = best_spot[pc][pose]
            if held == PLATE:
                dg, gc = nearest(goals, sp)
                if gc is not None:
                    free_cooks.append((t + d + 1 + dg + 1, best_spot[gc][sp]))
            else:
                free_cooks.append((t + d + 1, sp))

        def fetch(c, dest, t_min=0):
            """Earliest a free cook can take what is at station c and stand at dest's working pose."""
            best = INF_T
            for t, pose in free_cooks:
                d = cost_to[c][pose]
                if d >= 1000:
                    continue
                sp = best_spot[c][pose]
                t1 = max(t + d, t_min) + 1
                d2 = cost_to[dest][sp]
                if d2 >= 1000:
                    continue
                if t1 + d2 < best:
                    best = t1 + d2
            return best

        v = 0.0
        # dishes
        for ck in cooks:
            if ck[1] == dish or ck[1] == legacy:
                v += 20.0 * g ** max(0, ck[2] + to_goal(ck[0]) - now)
        counter_items = [(c, it, av) for c, (it, av) in node.counters.items() if it]
        for c, it, av in counter_items:
            if it == dish or it == legacy:
                best = INF_T
                for t, pose in free_cooks:
                    d = cost_to[c][pose]
                    if d < 1000:
                        best = min(best, max(t + d, av) + 1 + to_goal(best_spot[c][pose]))
                if best < INF_T:
                    v += 20.0 * g ** max(0, best - now)

        def plate_time(pot):
            best = INF_T
            for ck in cooks:
                if ck[1] == PLATE:
                    d = cost_to[pot][ck[0]]
                    if d < 1000:
                        best = min(best, ck[2] + d)
            for c, it, av in counter_items:
                if it == PLATE:
                    best = min(best, fetch(c, pot, av))
            for c in ph.plate_piles:
                best = min(best, fetch(c, pot))
            return best

        def ingredient_times(pot, need):
            """Arrival times of the ingredients ``need`` (counts) at ``pot``."""
            times = []
            for k in range(3):
                if need[k] <= 0:
                    continue
                item = ingredient(k)
                arr = []
                for ck in cooks:
                    if ck[1] == item:
                        d = cost_to[pot][ck[0]]
                        if d < 1000:
                            arr.append(ck[2] + d)
                for c, it, av in counter_items:
                    if it == item:
                        arr.append(fetch(c, pot, av))
                arr.sort()
                arr = arr[: need[k]]
                if len(arr) < need[k]:
                    pile_t = INF_T
                    for c in ph.piles.get(k, ()):
                        f = fetch(c, pot)
                        if f < pile_t:
                            pile_t = f
                    if pile_t >= INF_T:
                        return None
                    # one trip after another from the pile, shared by the free cooks
                    n_free = max(1, len(free_cooks))
                    trip = self.trip.get((k, pot))
                    if trip is None:
                        trip = self._trip(k, pot)
                    for j in range(need[k] - len(arr)):
                        arr.append(pile_t + (j // n_free) * trip)
                times.extend(arr)
            return times

        for pot, (cont, ready, free_from, *_) in node.pots.items():
            if cont & COOKED or ready is not None:
                r = ready if ready is not None else now
                tp = plate_time(pot)
                pick = max(r, tp) + 1
                spot_goal = to_goal(best_spot[pot][cooks[0][0]] if cost_to[pot][cooks[0][0]] < 1000
                                    else best_spot[pot][cooks[1][0]])
                T = pick + spot_goal
                if T < INF_T:
                    v += 20.0 * g ** max(0, T - now)
                if self.next_batch:
                    # the same reckoning as for this pot once its soup is out
                    times = ingredient_times(pot, want)
                    if times is not None:
                        t_load = max([pick + 1] + times)
                        T2 = max(t_load + COOK_TIME, plate_time(pot)) + 1 + spot_goal
                        if T2 < INF_T:
                            v += 20.0 * g ** max(0, T2 - now)
                continue
            have = counts(cont)
            if have[0] > want[0] or have[1] > want[1] or have[2] > want[2]:
                continue
            need = [want[k] - have[k] for k in range(3)]
            times = ingredient_times(pot, need)
            if times is None:
                continue
            t_load = max([free_from] + times)
            tp = plate_time(pot)
            spot_goal = to_goal(best_spot[pot][cooks[0][0]] if cost_to[pot][cooks[0][0]] < 1000
                                else best_spot[pot][cooks[1][0]])
            T = max(t_load + COOK_TIME, tp) + 1 + spot_goal
            if T < INF_T:
                v += 20.0 * g ** max(0, T - now)
        if self.extra_plates:
            plates = sum(1 for ck in cooks if ck[1] == PLATE) + sum(1 for _, it, _ in counter_items if it == PLATE)
            v += self.w["w_stock"] * min(plates, self.extra_plates)
        return v

    def _trip(self, k, pot):
        """Round trip pot -> nearest pile of ingredient k -> pot, in actions."""
        ph = self.ph
        best = INF_T
        for sp in ph.spots[pot]:
            for c in ph.piles.get(k, ()):
                d = ph.cost_to[c][sp]
                if d < 1000:
                    back = ph.cost_to[pot][ph.best_spot[c][sp]]
                    best = min(best, d + back + 2)
        self.trip[(k, pot)] = best
        return best

    def _potential(self, node, recipe):
        w = self.w
        want = self.want
        size = self.size
        dish = recipe | PLATE | COOKED
        v = 0.0
        nonempty = 0
        need = [0, 0, 0]
        nb = self.next_batch
        for cont, ready, *_ in node.pots.values():
            if cont == 0:
                need[0] += want[0]
                need[1] += want[1]
                need[2] += want[2]
                continue
            if cont & COOKED or ready is not None:
                v += w["w_ing_pot"] * size + w["w_full_bonus"]
                nonempty += 1
                if nb:
                    need[0] += want[0]
                    need[1] += want[1]
                    need[2] += want[2]
                continue
            have = counts(cont)
            if have[0] > want[0] or have[1] > want[1] or have[2] > want[2]:
                continue  # spoiled mixture: worthless
            nonempty += 1
            n_in = have[0] + have[1] + have[2]
            pv = w["w_ing_pot"] * n_in + w["w_conc"] * max(0, n_in - 1)
            nw = self.next_want
            if nw is not None and (have[0] > nw[0] or have[1] > nw[1] or have[2] > nw[2]):
                pv *= 1.0 - self.compat_risk  # the next recipe cannot use this mixture
            v += pv
            need[0] += want[0] - have[0]
            need[1] += want[1] - have[1]
            need[2] += want[2] - have[2]
        plates = 0
        stock_left = dict(self.extra_ings) if self.extra_ings else {}
        items = [(ck[1], False) for ck in node.cooks]
        handoff = self.handoff_set
        park = self.park_set
        # option w_near: an ingredient the pots need is worth more the nearer it is to a pot
        # (in a hand: from where the cook stands; on a counter: from where it is picked up),
        # so laying the next batch in by the pot shows as progress, and taking it off that
        # counter again does not look like a loss
        near = None
        if w["w_near"]:
            wn, rng = w["w_near"], float(w["near_range"])
            cost_to = self.ph.cost_to
            pots = list(node.pots)
            near = [wn * max(0.0, 1.0 - min((cost_to[p][ck[0]] for p in pots), default=INF_T) / rng)
                    for ck in node.cooks]
        for c, (it, _) in node.counters.items():
            if it:
                items.append((it, c in handoff))
                if near is not None:
                    near.append(wn * max(0.0, 1.0 - self.near_dist.get(c, INF_T) / rng))
                if park and it == dish and c in park:
                    v += w["w_park"]
        for idx, (it, on_handoff) in enumerate(items):
            if it == 0:
                continue
            if it == PLATE:
                plates += 1
            elif it == dish:
                v += w["w_dish"]
            elif it & (PLATE | COOKED):
                pass
            else:
                c = counts(it)
                for k in range(3):
                    if c[k] and need[k] > 0:
                        need[k] -= 1
                        v += w["w_ing_held"] + (w["w_handoff"] if on_handoff else 0.0)
                        if near is not None:
                            v += near[idx]
                        break
                    if c[k] and stock_left.get(k, 0) > 0:
                        stock_left[k] -= 1
                        v += w["w_stock_ing"]
                        break
        v += w["w_plate"] * min(plates, nonempty)
        if w["w_handoff_plate"] or w["w_handoff_dish"]:
            # a relay: what is left between two rooms is worth a little more (the one who
            # left it cannot finish the job from its side; whoever is on the other side can)
            ph_ = sum(1 for it, h in items if h and it == PLATE)
            v += w["w_handoff_plate"] * min(ph_, nonempty)
            v += w["w_handoff_dish"] * sum(1 for it, h in items if h and it == dish)
        if self.extra_plates and plates > nonempty:
            v += w["w_stock"] * min(plates - nonempty, self.extra_plates)
        return v

    # -- candidate tasks ---------------------------------------------------

    def candidates(self, node, i, recipe, ph, allowed):
        self.allowed = allowed
        pose, held, t0, _ = node.cooks[i]
        out = []
        want = self.want
        size = self.size
        dish = recipe | PLATE | COOKED
        cost_to = ph.cost_to
        best_spot = ph.best_spot

        Dp = ph.Dl[pose]
        spots = ph.spots
        other = node.cooks[1 - i]
        o_cell, o_arr, o_free = other[0] // 4, other[3], other[2]

        def add(c, kind, item=0, earliest=0):
            if c in self.avoid_cells:
                return False
            best = None
            for sp in spots[c]:
                d = Dp[sp]
                if d >= 1000:
                    continue
                at = t0 + d
                if earliest > at:
                    at = earliest
                # the other cook stands on this cell from o_arr until it leaves at o_free
                if sp // 4 == o_cell and at >= o_arr and t0 + d <= o_free:
                    at = max(at, o_free + 1)
                if best is None or at < best[0]:
                    best = (at, sp, d)
            if best is None:
                return False
            at, sp, d = best
            if at - (t0 + d) > self.max_wait:
                return False
            if allowed is not None and not allowed(i, c, kind, sp, at, item):
                return False
            out.append(Task(c, kind, sp, at, item))
            return True

        if held == 0:
            # what the pots still need, against what is already out of the piles
            need = [0, 0, 0]
            nonempty = 0
            for cont, ready, *_ in node.pots.values():
                if ready is not None or cont & COOKED:
                    nonempty += 1
                    if self.next_batch:
                        for k in range(3):
                            need[k] += want[k]
                    continue
                have = counts(cont)
                if have[0] > want[0] or have[1] > want[1] or have[2] > want[2]:
                    continue
                if cont:
                    nonempty += 1
                for k in range(3):
                    need[k] += want[k] - have[k]
            for k, n in self.extra_ings.items():
                need[k] += n
            plates = 0
            for it in [ck[1] for ck in node.cooks] + [s[0] for s in node.counters.values()]:
                if it == PLATE:
                    plates += 1
                elif it and not it & (PLATE | COOKED):
                    c = counts(it)
                    for k in range(3):
                        need[k] -= c[k]
            for k, cells in ph.piles.items():
                if need[k] <= 0:
                    continue
                if self.w["all_piles"]:
                    for c in cells:
                        add(c, "pick_ing", ingredient(k))
                elif self.w["pile_trip"]:
                    add(min(cells, key=lambda c: self._trip_cost(node, c, pose, ph, "ing")), "pick_ing", ingredient(k))
                else:
                    best = min(cells, key=lambda c: cost_to[c][pose])
                    add(best, "pick_ing", ingredient(k))
            stock_ok = not (self.w["stock_after_batch"] and plates >= nonempty and any(n > 0 for n in need))
            if ph.plate_piles and (plates < nonempty or (stock_ok and plates < nonempty + self.extra_plates)):
                if self.w["all_piles"]:
                    piles = ph.plate_piles
                elif self.w["pile_trip"]:
                    piles = [min(ph.plate_piles, key=lambda c: self._trip_cost(node, c, pose, ph, "plate"))]
                else:
                    piles = [min(ph.plate_piles, key=lambda c: cost_to[c][pose])]
                lead = self.w["plate_lead"]
                for best in piles:
                    if lead < 0 or plates < self.extra_plates or self._plate_due(
                            node, t0 + cost_to[best][pose], ph, best_spot[best][pose], lead):
                        add(best, "pick_plate", PLATE)
            plates_in_hand = sum(1 for ck in node.cooks if ck[1] == PLATE)
            for c, (it, avail) in node.counters.items():
                if not it or c not in cost_to:
                    continue
                if it == PLATE and self.w["plate_gate"] and plates_in_hand >= nonempty:
                    continue  # every soup on the way already has a plate in a hand
                if c in self.door_set and not self.door_ok(i, it, take=True):
                    continue
                if self.can_use(node, i, it, ph) or (self.w["relay_pick"] and c not in self.handoff_set
                                                     and self.can_relay(node, i, it, ph)):
                    add(c, "pick_counter", it, earliest=avail)
                elif self.w["unjam"] and c in self.handoff_set and node.cooks[1 - i][1] \
                        and not self.can_use(node, 1 - i, it, ph):
                    # option unjam: the hand-over is blocked by something neither side takes
                    # while the other cook holds what has to cross it: clear it
                    add(c, "pick_counter", it, earliest=avail)
            return out
        useful = True
        if held == PLATE:
            for c, (cont, ready, *_) in node.pots.items():
                if cont & COOKED:
                    add(c, "soup", cont | PLATE)
                elif ready is not None:
                    add(c, "soup", cont | PLATE | COOKED, earliest=ready)
        elif held & COOKED:
            if held == dish or (self.legacy and held == self.legacy_dish):
                if ph.goals and not self.no_deliver:
                    best = min(ph.goals, key=lambda c: cost_to[c][pose])
                    add(best, "deliver", held)
            else:
                useful = False
        else:
            have_held = counts(held)
            useful = any(have_held[k] for k in self.extra_ings if self.extra_ings[k] > 0)
            pot_now = False  # relay_ing: some pot can take it now (not only as the next batch)
            for c, (cont, ready, free_from, *_) in node.pots.items():
                if ready is not None or cont & COOKED:
                    if self.next_batch and have_held[0] <= want[0] and have_held[1] <= want[1] \
                            and have_held[2] <= want[2]:
                        useful = True
                    continue
                have = counts(cont)
                if count(cont) >= size:
                    continue
                if all(have[k] + have_held[k] <= want[k] for k in range(3)):
                    useful = True
                    pot_now = True
                    add(c, "put_pot", held, earliest=free_from)
        if useful:
            o_pose = other[0]
            soup_due = self.w["relay_order"] and any(v[1] is not None or v[0] & COOKED for v in node.pots.values())
            other_can = self.can_use(node, 1 - i, held, ph)
            # a plate or dish crosses to the other cook only if this cook has no use for it
            self_can = True
            if self.w["handoff_need"] and (held == PLATE or held & COOKED):
                self_can = self.can_use(node, i, held, ph)
            for c in self.counter_cells:
                if c in self.door_set and not ((held == PLATE or held & COOKED) and self.door_ok(i, held, take=False)):
                    continue  # door counters carry plates and dishes only, towards where they are used
                if c in self.relay_free:
                    continue  # free_relays: the coming kitchen's hand-over
                if held == PLATE and self.w["relay_turns"] and c in self.handoff_set and (
                        other[1] == PLATE or other[1] & COOKED):
                    continue  # the other side holds a plate or a dish: keep the hand-over free for it
                if self.w["relay_ing"] and c in self.handoff_set and is_ingredient(held) and (
                        other[1] == PLATE or other[1] & COOKED or (self.w["relay_ing"] >= 2 and not pot_now)):
                    continue  # relay_ing: the hand-over is kept for the plate or dish coming back
                if held == PLATE and self.w["relay_order"] and c in self.handoff_set and not soup_due:
                    continue  # relay_order: ingredients cross first; a plate only once a soup cooks
                if c in self.park_set:
                    if not (held & COOKED):
                        continue
                elif c in self.staging_set:
                    if held & COOKED:
                        continue
                elif not (other_can and cost_to[c][o_pose] < 1000):
                    continue
                elif self.w["handoff_need"] and (held == PLATE or held & COOKED) and self_can:
                    continue
                slot = node.counters.get(c)
                if slot is None:
                    add(c, "put_counter", held)
                elif slot[0] == 0:
                    add(c, "put_counter", held, earliest=slot[1])
        if held & COOKED and self.dish_cells and useful:
            # option dish_near: the dish may wait by the pots while the next batch goes in
            done_cells = {tk.cell for tk in out if tk.kind == "put_counter"}
            for c in self.dish_cells:
                if c in done_cells:
                    continue
                slot = node.counters.get(c)
                if slot is None:
                    add(c, "put_counter", held)
                elif slot[0] == 0:
                    add(c, "put_counter", held, earliest=slot[1])
        if not useful or not out:
            # nothing to do with it (or nowhere to take it): put it down on the
            # nearest free counter this cook may use
            best, bd = None, 10**9
            avoid = self.w["drop_off_handoff"]
            # option drop_to_pot: an ingredient (or a plate) kept for later is put down where
            # it will be used -- the free counter on the way to the nearest pot it can reach,
            # nearest that pot -- not next to the pile it came from
            to_pot = bool(self.w["drop_to_pot"]) and (held == PLATE or is_ingredient(held))
            for c in ph.counters:
                slot = node.counters.get(c)
                if slot is not None and slot[0]:
                    continue
                if c in self.relay_free:
                    continue  # free_relays: the coming kitchen's hand-over
                if c in self.door_set:
                    continue  # never left on a door counter: it is the relay's
                if self.w["relay_turns"] and (held == PLATE or held & COOKED) and c in self.handoff_set:
                    continue  # nor a plate or dish dropped on a hand-over counter (it would block it)
                if held == PLATE and self.w["relay_order"] and c in self.handoff_set and not any(
                        v[1] is not None or v[0] & COOKED for v in node.pots.values()):
                    continue  # relay_order: nor dropped there while no soup is on the way
                d = cost_to[c][pose]
                pen = 1000 if avoid and c in self.kitchen.handoff else 0
                d += pen  # a hand-over counter only if nothing else is free
                key = d
                if to_pot and d - pen < 1000:
                    d0 = d - pen
                    sp = best_spot[c][pose]
                    dp = min((cost_to[p][sp] for p in node.pots), default=INF_T)
                    # on the way first, then nearest the pot (all below 10**9, where bd starts)
                    key = (1000 * (d0 + dp) + dp if dp < 1000 else 10**8 + d0) + 10**4 * pen
                if key < bd and (allowed is None or allowed(i, c, "drop", best_spot[c][pose], t0 + d % 1000, held)):
                    best, bd = c, key
            if best is not None:
                add(best, "drop", held)
        return out

    def door_ok(self, i, item, take):
        """A door counter passes plates towards the pots' part and dishes towards the
        windows': the cook of that part takes, the other puts."""
        tr = self.trap
        uz = self.kitchen.use_zones
        if tr is None or uz is None:
            return True
        zones = uz["plate"] if item == PLATE else uz["dish"]
        return (tr["home"][i] in zones) == take

    def _trip_cost(self, node, c, pose, ph, what):
        """Steps from ``pose`` to pile ``c`` and on to the nearest pot it would serve."""
        d = ph.cost_to[c][pose]
        if d >= 1000:
            return 10**6
        sp = ph.best_spot[c][pose]
        on = min((ph.cost_to[p][sp] for p, v in node.pots.items()
                  if what == "ing" or v[0] or v[1] is not None), default=0)
        return d + (on if on < 1000 else 0)

    def _plate_due(self, node, t_have, ph, pose, lead):
        """Whether a plate in hand at ``t_have`` (at ``pose``) reaches some
        pot no more than ``lead`` steps before its soup is ready."""
        for c, (cont, ready, *_) in node.pots.items():
            if cont & COOKED:
                return True
            if ready is None:
                continue
            if ready - (t_have + ph.cost_to[c][pose]) <= lead:
                return True
        return False

    def can_relay(self, node, i, item, ph):
        """Whether cook ``i`` can put ``item`` on a hand-over counter from which the other
        cook has a next step for it (option ``relay_pick``: a plate left on the wrong side of
        a split is otherwise stranded, and with it every plate the pair counts on)."""
        cost_to = ph.cost_to
        pose, o_pose = node.cooks[i][0], node.cooks[1 - i][0]
        if not any(cost_to[c][pose] < 1000 and cost_to[c][o_pose] < 1000 for c in self.handoff_set):
            return False
        return self.can_use(node, 1 - i, item, ph)

    def can_use(self, node, j, item, ph):
        """Whether cook ``j`` (where it is, within what it is allowed) has a next step for ``item``."""
        # memoized (11-03, speed) on all it reads: the allowed rule, the cook's pose and time, the
        # item and the pots' contents / readiness; cleared by set_context
        key = (self.allowed, ph, j, node.cooks[j][0], node.cooks[j][2], item,
               tuple([(v[0], v[1] is None) for v in node.pots.values()]))
        out = self._ucache.get(key)
        if out is None:
            out = self._ucache[key] = self._can_use(node, j, item, ph)
        return out

    def _can_use(self, node, j, item, ph):
        cost_to = ph.cost_to
        best_spot = ph.best_spot
        pose, t = node.cooks[j][0], node.cooks[j][2]
        allowed = self.allowed

        def ok(c):
            d = cost_to[c][pose]
            if d >= 1000:
                return False
            return allowed is None or allowed(j, c, "use", best_spot[c][pose], t + d, item)

        if item == PLATE:
            for c, (cont, ready, *_) in node.pots.items():
                if (cont or self.extra_plates) and ok(c):
                    return True
            return False
        if item & COOKED:
            if any(ok(g) for g in ph.goals):
                return True
            # relay_turns: a dish this side cannot deliver is still of use if it can go on a
            # hand-over counter the other side reaches
            return bool(self.w["relay_turns"]) and any(ok(c) for c in self.handoff_set)
        have_held = counts(item)
        want = self.want
        for c, (cont, ready, *_) in node.pots.items():
            if not ok(c):
                continue
            if ready is not None or cont & COOKED:
                if self.next_batch:
                    return True
                continue
            have = counts(cont)
            if all(have[k] + have_held[k] <= want[k] for k in range(3)):
                return True
        return False

    # -- applying a task ---------------------------------------------------

    def apply(self, node, i, task, recipe, now, potential_before):
        node.sig = node.pv = None  # the node changes
        ck = node.cooks[i]
        at = task.at
        kind = task.kind
        reward = 0.0
        if kind == "pick_ing" or kind == "pick_plate":
            ck[1] = task.item
        elif kind == "pick_counter":
            slot = node.counters[task.cell]
            ck[1] = slot[0]
            node.counters[task.cell] = [0, at + 1]
        elif kind == "put_counter" or kind == "drop":
            node.counters[task.cell] = [ck[1], at + 1]
            ck[1] = 0
        elif kind == "put_pot":
            pot = node.pots[task.cell]
            pot[0] += ck[1]
            ck[1] = 0
            pot[3] = max(pot[3], at)
            if pot[0] == recipe:
                pot[1] = pot[3] + COOK_TIME  # cooked at this state step
                if pot[4] is not None:
                    pot[5] += max(0, pot[3] - pot[4])
                pot[4] = pot[1]  # idle again once cooked, until collected
        elif kind == "soup":
            pot = node.pots[task.cell]
            ck[1] = (pot[0] | COOKED) | PLATE
            pot[0] = 0
            pot[1] = None
            pot[2] = at + 1
            pot[3] = 0
            if pot[4] is not None:
                pot[5] += max(0, at - pot[4])
            pot[4] = at + 1
        elif kind == "deliver":
            if ck[1] == (recipe | PLATE | COOKED):
                reward = 20.0
            elif self.legacy and ck[1] == self.legacy_dish:
                reward = 20.0
                self.legacy_used = True
            ck[1] = 0
        elif kind == "wait":
            node.score -= self.w["w_wait"] * (at + 1 - ck[2])
        if kind in ("put_counter", "drop", "pick_counter") and not is_ingredient(task.item) \
                and task.cell not in self.kitchen.handoff:
            node.score -= self.w["w_churn"]  # a hand-over between rooms is work, not a shuffle
        elif kind in ("put_counter", "drop", "pick_counter") and self.w["w_churn_ing"] \
                and task.cell not in self.kitchen.handoff:
            # option w_churn_ing (palette): ingredient shuffles between plain counters tie at 0
            # with the one productive plan and crowd it out of the beam
            node.score -= self.w["w_churn_ing"]
        if self.trap is not None:
            node.score -= self.trap_loss(i, ck[0], ck[2], task.pose, at)
        if kind != "wait":
            ck[3] = ck[2] + self.Dl[ck[0]][task.pose]  # when it reaches the pose
        ck[0] = task.pose
        ck[2] = at + 1
        after = self.potential(node, recipe)
        disc = self._disc[max(0, at - now)]
        if self.time_value:
            # the value is already discounted by when things happen
            node.score += (after - potential_before) + disc * reward
        else:
            node.score += disc * (after - potential_before + reward)
        node.reward += reward
        return after

    def trap_loss(self, i, pose0, t0, pose1, at):
        """Expected points lost to a trap while cook i does a task from (pose0, t0) to pose1.

        The cook is caught out if the floor splits while it is where it would end up in the
        wrong part (``close_zone`` != its home): from where its walk leaves its part to the
        interaction if the task is out there, or for the walk back if only its start is. The split comes at the earliest step
        E or later, each step with probability p (the hazard H and p imply, never the drawn
        schedule); a trap costs ``cost`` points, scaled down when less than one expected
        stretch is left in the episode.
        """
        tr = self.trap
        h = tr["home"][i]
        cz = tr["cz"]
        if cz[pose1] != h:
            # out from where the walk leaves its part (or from the start, if it is out already)
            a = t0 if cz[pose0] != h else max(t0, t0 + self.Dl[pose0][pose1] - tr["to_zone"][h][pose1])
            b = at + 1
        elif cz[pose0] != h:
            a, b = t0, t0 + tr["to_zone"][h][pose0]
        else:
            return 0.0
        E = tr["E"]
        b += tr["margin"]  # slack for a late return
        if b < E:
            return 0.0
        q = 1.0 - tr["p"]
        s_a = q ** max(0, a - E)
        s_b = q ** max(0, b + 1 - E)
        rem = max(0.0, min(1.0, (tr["T"] - max(a, E)) / tr["L"]))
        return tr["cost"] * rem * self._disc[max(0, a - self.now)] * (s_a - s_b)

    # -- search ------------------------------------------------------------

    @staticmethod
    def idle(node, t):
        """Pot-steps without cooking up to step t (empty, filling, or done and waiting)."""
        total = 0
        for pot in node.pots.values():
            total += pot[5]
            if pot[4] is not None and t > pot[4]:
                total += t - pot[4]
        return total

    def set_context(self, recipe, ph, extra_plates=0, legacy_dish=None, counter_cells=None, stock_cells=(),
                    next_recipe=None, compat_risk=0.0, park_cells=()):
        self._pcache = {}
        self._ucache = {}
        self._near_on = bool(self.w["w_near"])
        self.next_batch = bool(self.w["next_batch"])
        self.next_want = counts(next_recipe) if next_recipe is not None and next_recipe != recipe else None
        self.compat_risk = compat_risk
        self.want = counts(recipe)
        self.size = count(recipe)
        self.extra_plates = extra_plates
        self.legacy = legacy_dish is not None
        self.legacy_dish = legacy_dish
        if counter_cells is None:
            counter_cells = [c for c in self.kitchen.handoff if c in ph.spots and ph.static[c[1], c[0]] == 1]
            if self.w["staging"]:
                r = int(self.w["staging_radius"])
                cells = ph.staging if r <= 0 else ph.staging_by_radius[min(r, 3)][:6]
                counter_cells += [c for c in cells if c not in counter_cells]
        counter_cells = counter_cells + [c for c in stock_cells if c not in counter_cells]
        self.park_set = set(c for c in park_cells if c not in counter_cells)
        counter_cells = counter_cells + [c for c in park_cells if c not in counter_cells]
        self.allowed = None
        self.door_set = self.kitchen.door_set
        self.counter_cells = counter_cells
        self.handoff_set = set(c for c in counter_cells if c in self.kitchen.handoff)
        # option free_relays: in a kitchen of one room, the counters that are hand-overs between
        # the rooms of the other kitchen of the pair stay empty (an item left there can block
        # the only way across once the kitchen changes)
        self.relay_free = (frozenset(self.kitchen.handoff) if self.w["free_relays"] and ph.n_rooms < 2
                           else frozenset())
        self.dish_cells = ([c for c in ph.staging_by_radius[2][:4] if c not in self.door_set]
                           if self.w["dish_near"] else ())
        if self.w["w_near"] and getattr(self, "_near_ph", None) is not ph:
            # moves from where a counter's item is picked up to the nearest pot
            self.near_dist = {c: min((ph.cost_to[p][s] for p in ph.pots for s in ph.spots[c]), default=INF_T)
                              for c in ph.counters}
            self._near_ph = ph
        self.staging_set = set(c for c in counter_cells if c not in self.handoff_set)
        self.Dl = ph.Dl
        self.ph = ph
        self.time_value = bool(self.w["time_value"])
        self.tv_gamma = float(self.w["tv_gamma"])
        self.tv_next_plate = int(self.w["tv_next_plate"])
        if getattr(self, "_trip_ph", None) is not ph or getattr(self, "_trip_recipe", None) != recipe:
            self.trip = {}
            self._trip_ph = ph
            self._trip_recipe = recipe

    def wait_task(self, node, i):
        other_free = node.cooks[1 - i][2]
        t = node.cooks[i][2]
        wait_until = min(max(other_free, t + 2), t + 8)
        return Task(None, "wait", node.cooks[i][0], wait_until - 1, 0)

    def plan(self, root, recipe, ph, now, allowed=None, keep=None, extra_plates=0, legacy_dish=None,
             counter_cells=None, stock_cells=(), next_recipe=None, compat_risk=0.0, park_cells=()):
        """Best plan from ``root``; ``best.first`` holds each cook's first task.

        ``keep`` is the task key each cook is currently on; continuing it gets a
        small bonus so plans do not flap between equals.
        """
        self.set_context(recipe, ph, extra_plates, legacy_dish, counter_cells, stock_cells, next_recipe,
                         compat_risk, park_cells)
        self.now = now
        horizon_end = now + self.horizon
        beam = [root]
        done = []
        for _ in range(1000):
            if not beam:
                break
            t_star = 10**18
            for n in beam:
                c0, c1 = n.cooks[0][2], n.cooks[1][2]
                m = c0 if c0 <= c1 else c1
                if m < t_star:
                    t_star = m
            children = []
            rest = []
            for n in beam:
                t_n = n.cooks[0][2] if n.cooks[0][2] <= n.cooks[1][2] else n.cooks[1][2]
                if t_n != t_star:
                    rest.append(n)
                    continue
                i = 0 if n.cooks[0][2] <= n.cooks[1][2] else 1
                if n.cooks[i][2] >= horizon_end:
                    done.append(n)
                    continue
                pot0 = n.pv if n.pv is not None else self.potential(n, recipe)
                cands = self.candidates(n, i, recipe, ph, allowed)
                other_free = n.cooks[1 - i][2]
                wait_until = max(other_free, n.cooks[i][2] + 2)
                wait_until = min(wait_until, n.cooks[i][2] + 8)
                cands.append(Task(None, "wait", n.cooks[i][0], wait_until - 1, 0))
                for task in cands:
                    ch = n.child()
                    ch.pv = self.apply(ch, i, task, recipe, now, pot0)
                    if ch.first[i] is None:
                        ch.first[i] = task
                        if keep is not None and keep[i] is not None and task.key() == keep[i] \
                                and task.kind != "wait":
                            ch.score += self.w["keep_bonus"]
                    ch.plan = ch.plan + ((i, task),)
                    children.append(ch)
            pool = rest + children
            rho = self.w["rho"]
            lam = self.w["w_idle"]
            if rho or lam:
                pool.sort(key=lambda n: -(n.score - rho * (n.cooks[0][2] + n.cooks[1][2] - 2 * t_star)
                                          - lam * self.idle(n, t_star)))
            else:
                pool.sort(key=lambda n: -n.score)
            beam = []
            seen = set()
            for n in pool:
                sig = n.signature()
                if sig in seen:
                    continue
                seen.add(sig)
                beam.append(n)
                if len(beam) >= self.width:
                    break
            if all(min(ck[2] for ck in n.cooks) >= horizon_end for n in beam):
                done.extend(beam)
                break
        if not done:
            done = beam
        rho = self.w["rho"]
        lam = self.w["w_idle"]

        def key(n):
            return n.score - rho * (n.cooks[0][2] + n.cooks[1][2] - 2 * horizon_end) - lam * self.idle(n, horizon_end)

        done.sort(key=lambda n: -key(n))
        self.last_done = done
        return done[0]
