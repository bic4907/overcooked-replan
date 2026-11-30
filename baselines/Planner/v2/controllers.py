"""Controllers that play both seats, and the registry ``build`` reads.

What a controller may know, and all it reads:

* at construction, from the simulator: the static layouts and recipes of the
  map's phases (A and B; the cooks learn both in training), the still
  stretch H and the change probability p. It keeps no reference to the
  simulator or the env, so it cannot reach the drawn schedule;
* every step, ``sim.Obs``: the current state (positions, facings, hands,
  grid, pot timers, recipe, layout index) and the window alert exactly as the
  agents observe it -- never ``schedule_ends`` or the countdown to the change;
* its own memory: the step at which it last saw the layout index change.

``Oracle`` (registered as "oracle") is the controller the results are
reported for: every step it plans both cooks' next tasks jointly with a beam
over the abstract task model (``planner.py``), subject to a strategy layer
(zones for maps whose other phase splits the floor, a plate stock before a
phase with no plate pile), and turns the two tasks into one collision-free
joint action (``motion.py``). The earliest step the kitchen can change is
known from H and the last change seen (``earliest_change``); nothing else
about the timing of the change is used.
"""

from __future__ import annotations

from baselines.Planner.v2.kitchen import Kitchen
from baselines.Planner.v2.motion import Motion
from baselines.Planner.v2.planner import Node, Planner, Task
from baselines.Planner.v2.sim import (
    A_INTERACT,
    A_STAY,
    COOKED,
    PLATE,
    POT,
    WALL,
    count,
    is_ingredient,
)
from baselines.Planner.v2.kitchen import INF

GATE_LATER = 10**6  # option gate: a task that waits on the other cook's first


class Oracle:
    """Joint task planning (beam search over tasks) + coordinated motion."""

    def __init__(self, sim, width=24, horizon=40, gamma=0.985, replan_every=1, **kw):
        self.kitchen = Kitchen(sim)
        self.planner = Planner(self.kitchen, width=width, horizon=horizon, gamma=gamma, **kw)
        mname = kw.get("motion", "pst")
        if mname == "pst":
            self.motion = Motion(self.kitchen)
        else:
            from baselines.Planner.v2.motion2 import PLANNERS

            self.motion = PLANNERS[mname](self.kitchen)
        self.motion.unblock = int(kw.get("unblock", 0))
        if hasattr(self.motion, "turn_first"):
            self.motion.turn_first = int(kw.get("turn_first", 0))
        self.replan_every = replan_every
        self.H = sim.H
        self.p = sim.p
        self.sim_max_steps = sim.max_steps
        self.period = int(getattr(sim, "period", 0) or 75)
        self.opts = kw
        if kw.get("door_relay", 0) and self.kitchen.zone is not None:
            self.kitchen.add_door_handoffs()
        if kw.get("room_stock", 0):
            self.add_room_stock()
        self.kitchen.same_zone = None
        if kw.get("same_room", 0):
            self.add_same_room()

    def add_same_room(self):
        """Option ``same_room`` (11-05, partition): when the coming kitchen divides the floor and every room but one
        holds nothing but plate piles (no pot, window or ingredient pile), both cooks keep to that one room -- the
        work room -- instead of one being shut in with the plates, idle but for a plate per soup; plates are laid in
        beforehand on the counters that stay counters and are worked from the work room, nearest its pots (the
        ``stock_plates`` machinery). Sets ``kitchen.same_zone`` (the work room's zone), read by the zone rules here
        and by ``PoolController``'s room assignment."""
        from baselines.Planner.v2.kitchen import INF

        k = self.kitchen
        if k.zone is None:
            return
        sp = k.phase[k.split_phase]
        if sp.n_rooms < 2:
            return
        work = None
        for r in range(sp.n_rooms):
            has = lambda cells: any(r in sp.station_rooms[c] for c in cells)
            pots, goals = has(sp.pots), has(sp.goals)
            ings = has([c for cells in sp.piles.values() for c in cells])
            if pots or goals or ings:
                if work is not None:
                    return  # two rooms do work: not this case
                if not (pots and goals and ings):
                    return
                work = r
        if work is None:
            return
        k.same_zone = work
        other = 1 - k.split_phase
        ph = k.phase[other]
        if not k.stock_cells[other] and ph.plate_piles:
            pot_poses = [s for c in sp.pots for s in sp.spots[c] if sp.room[s // 4] == work]
            cells = []
            for c in ph.counters:
                if c not in sp.spots or sp.static[c[1], c[0]] != WALL:
                    continue
                poses = [s for s in sp.spots[c] if sp.room[s // 4] == work]
                if not poses:
                    continue
                d = min(sp.D[a, b] for a in pot_poses for b in poses)
                if d < INF:
                    cells.append((d, c))
            k.stock_cells[other] = [c for _, c in sorted(cells)]

    def add_room_stock(self):
        """Option ``room_stock`` (11-03, family-set plans): act ahead on what a room of the coming kitchen loses.
        When the coming kitchen divides the floor, a room that works a pot but has no pile of some ingredient
        kind (or no plate pile) that this kitchen has, is a kitchen without it for the cook in it: lay that
        in on this kitchen's counters that stay counters and are worked from that room, nearest its pots
        (the ``ing_stock`` / ``stock_plates`` machinery, which by itself only sees a pile gone from the whole
        kitchen). Only where that machinery has no cells of its own."""
        from baselines.Planner.v2.kitchen import INF

        k = self.kitchen
        for cur in range(2):
            ph, nxt = k.phase[cur], k.phase[1 - cur]
            if nxt.n_rooms < 2:
                continue
            ing_cells, ing_kinds, plate_cells = [], set(), []
            for r in range(nxt.n_rooms):
                pots = [c for c in nxt.pots if r in nxt.station_rooms[c]]
                if not pots:
                    continue
                pot_poses = [s for c in pots for s in nxt.spots[c] if nxt.room[s // 4] == r]
                lost = [kd for kd in ph.piles
                        if not any(r in nxt.station_rooms[c] for c in nxt.piles.get(kd, []))]
                no_plate = bool(ph.plate_piles) and not any(r in nxt.station_rooms[c] for c in nxt.plate_piles)
                if not lost and not no_plate:
                    continue
                cells = []
                for c in ph.counters:
                    if c not in nxt.spots or nxt.static[c[1], c[0]] != WALL:
                        continue
                    poses = [s for s in nxt.spots[c] if nxt.room[s // 4] == r]
                    if not poses:
                        continue
                    d = min(nxt.D[a, b] for a in pot_poses for b in poses)
                    if d < INF:
                        cells.append((d, c))
                cells = [c for _, c in sorted(cells)]
                if lost:
                    ing_kinds.update(lost)
                    ing_cells += [c for c in cells if c not in ing_cells]
                if no_plate:
                    plate_cells += [c for c in cells if c not in plate_cells]
            if ing_kinds and not k.ing_stock_cells[cur]:
                k.ing_stock_kinds[cur] = sorted(ing_kinds)
                k.ing_stock_cells[cur] = ing_cells
            if plate_cells and not k.stock_cells[cur]:
                k.stock_cells[cur] = plate_cells

    def reset(self, obs):
        self.last_change = 0
        self.last_index = obs.layout_index
        self.tasks = [None, None]
        self.last_plan_step = -10**9
        self.prev_inv = list(obs.inv)
        k = self.kitchen
        self.home = [k.zone_of(*obs.pos[i]) for i in range(2)]
        if k.zone is not None and self.home[0] == self.home[1]:
            # both start in one zone: the second takes the other
            self.home[1] = 1 - self.home[0] if self.home[0] in (0, 1) else 1
        if getattr(k, "same_zone", None) is not None:
            self.home = [k.same_zone, k.same_zone]

    # -- what the change asks for -----------------------------------------

    def earliest_change(self, obs):
        """The first step the kitchen may be different (known from H, p and
        when the last change was seen; never from the schedule)."""
        if obs.alert:
            return obs.step + 1
        return self.last_change + self.H + 1

    def strategy(self, obs, ph):
        """Constraints and targets for the planner that the next kitchen asks for.

        * Zones: on a map whose other phase splits the floor, each cook keeps
          to its own part of the floor whenever it could be cut off there --
          a task is allowed outside it only if the cook can be back before
          the earliest step the kitchen can change.
        * Plate stock: before a phase with no plate pile, plates are laid in
          on counters that survive the change.
        """
        k = self.kitchen
        opts = self.planner.w
        cur = obs.layout_index % 2
        allowed = None
        self.planner.trap = None
        if k.zone is not None and self.opts.get("trap_cost", 0) and self.opts.get("zones", 1):
            self.trap_strategy(obs, ph)
        elif k.zone is not None and self.opts.get("zones", 1):
            if cur == k.split_phase:
                for i in range(2):
                    z = k.zone_of(*obs.pos[i])
                    if z >= 0:
                        self.home[i] = z
            else:
                if getattr(k, "same_zone", None) is not None:
                    self.home = [k.same_zone, k.same_zone]  # option same_room
                elif self.home[0] == self.home[1] and k.phase[k.split_phase].n_rooms >= 2:
                    # both belong to one part (one was cut off there): the one nearer
                    # the other part takes it over
                    other = 1 - self.home[0] if self.home[0] in (0, 1) else 0
                    to_zone = k.to_zone[cur]
                    d = [to_zone[other][ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i])] for i in range(2)]
                    self.home[0 if d[0] < d[1] else 1] = other
                earliest = self.earliest_change(obs)
                margin = self.opts.get("zone_margin", 2)
                # a planned stay outside the zone this short is taken even when the
                # change could cut the cook off (0: never)
                excursion = self.opts.get("excursion", 0)
                # which tasks may be done on an excursion (default: any)
                exc_kinds = self.opts.get("excursion_kinds")
                now = obs.step
                to_zone = k.to_zone[cur]
                home = self.home
                zone = k.zone

                def allowed(i, c, kind, pose, at, item=0, home=home, zone=zone, to_zone=to_zone):
                    if zone[pose // 4] == home[i]:
                        return True
                    back = at + 1 + to_zone[home[i]][pose]
                    if back + margin < earliest:
                        return True
                    if exc_kinds is not None and kind not in exc_kinds:
                        return False
                    return back - now <= excursion

        roles = self.roles(obs, ph)
        if roles is not None:
            zone_rule = allowed

            def allowed(i, c, kind, pose, at, item=0, roles=roles, zone_rule=zone_rule):
                r = roles[i]
                if r != "all" and kind != "drop":
                    ing = is_ingredient(item)
                    if (r == "loader") != ing:
                        return False
                return zone_rule is None or zone_rule(i, c, kind, pose, at, item)

        extra, stock = 0, ()
        if k.stock_cells[cur]:
            extra = int(opts["stock_plates"])
            stock = k.stock_cells[cur][: int(opts["stock_cells"])]
        # parking dishes for a phase that delivers sooner, when the change may come soon
        self.park = ()
        if self.opts.get("park", 0) and k.park_cells[cur]:
            soon = self.earliest_change(obs) - obs.step <= opts["park_window"]
            if soon and self.sim_max_steps - obs.step > opts["park_tail"]:
                self.park = tuple(k.park_cells[cur][: int(opts["park_cells"])])
        # palette options (10-28): ingredients laid in for a phase without their pile
        # (ing_stock: how many beyond what the pots need), and dishes made in a phase with no
        # window kept on the counters nearest the next phase's windows (bank)
        # option defer_deliver = T (11-03, outage): in the last T steps before a change into a kitchen that
        # has a window but no pot, no ingredient pile or no plate pile (it can deliver but not make dishes),
        # dishes are plated and kept -- delivered there, where the cooks would otherwise stand idle -- instead of
        # walked to this kitchen's window now; never before the end of the episode
        dd = int(self.opts.get("defer_deliver", 0))
        if dd:
            nxt = k.phase[1 - cur]
            change = self.earliest_change(obs)
            self.planner.no_deliver = bool(
                change - obs.step <= dd and change < self.sim_max_steps and nxt.goals
                and (not nxt.pots or not nxt.piles or not nxt.plate_piles))
        self.planner.extra_ings = {}
        n_ing = int(self.opts.get("ing_stock", 0))
        if n_ing and k.ing_stock_cells[cur]:
            self.planner.extra_ings = {kd: n_ing for kd in k.ing_stock_kinds[cur]}
            more = k.ing_stock_cells[cur][: int(self.opts.get("ing_stock_cells", 8))]
            stock = tuple(stock) + tuple(c for c in more if c not in stock)
        # option stock_need = steps per soup (11-06, user: in Blackout lay in ENOUGH before a pile vanishes): when
        # the coming kitchen has no pile of an ingredient or no plate pile (known from the change mask: before it
        # the pair's next kitchen is A or the one this kitchen came after), lay in what the coming stretch cooks
        # with -- S = ceil(period / stock_need) soups: 3 (S - 1) ingredients beyond the pots' own batch and S
        # plates beyond the pots' (in place of stock_plates) -- and weigh each laid-in item stock_w (planner default
        # 1.0; a soup is 20)
        sn = int(self.opts.get("stock_need", 0))
        if sn:
            if not hasattr(self, "_stock_w0"):
                self._stock_w0 = (opts["w_stock_ing"], opts["w_stock"])
            n_soups = -(-int(getattr(self, "period", 75)) // sn)
            sw = float(self.opts.get("stock_w", 5.0))
            opts["w_stock_ing"], opts["w_stock"] = self._stock_w0
            if k.ing_stock_cells[cur]:
                for kd in k.ing_stock_kinds[cur]:
                    self.planner.extra_ings[kd] = max(self.planner.extra_ings.get(kd, 0), 3 * (n_soups - 1))
                more = k.ing_stock_cells[cur][: int(self.opts.get("ing_stock_cells", 8))]
                stock = tuple(stock) + tuple(c for c in more if c not in stock)
                opts["w_stock_ing"] = sw
            if k.stock_cells[cur]:
                extra = n_soups
                opts["w_stock"] = sw
        if self.opts.get("bank", 0) and k.bank_cells[cur]:
            self.park = tuple(k.bank_cells[cur][: int(opts["park_cells"])])
        # the next phase's recipe, if it differs, matters once the change can come soon
        self.next_recipe = k.recipes[1 - cur]
        horizon = self.opts.get("compat_window", 30)
        self.compat_risk = float(opts["compat"]) if self.earliest_change(obs) - obs.step <= horizon else 0.0
        return allowed, extra, stock

    def trap_strategy(self, obs, ph):
        """Zones as a cost (option ``trap_cost``) instead of a rule.

        While the floor is joined, no task is forbidden; the planner charges each plan the
        expected points a trap would cost (``Planner.trap_loss``) for the time a cook would be
        caught in the wrong part if the floor split, from H, p, the last change seen and the
        alert. The cooks' parts follow them: when each stands in the other's, they swap.
        """
        k = self.kitchen
        cur = obs.layout_index % 2
        if cur == k.split_phase:
            for i in range(2):
                z = k.zone_of(*obs.pos[i])
                if z >= 0:
                    self.home[i] = z
            return
        if self.home[0] == self.home[1] and k.phase[k.split_phase].n_rooms >= 2:
            other = 1 - self.home[0] if self.home[0] in (0, 1) else 0
            to_zone = k.to_zone[cur]
            d = [to_zone[other][ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i])] for i in range(2)]
            self.home[0 if d[0] < d[1] else 1] = other
        z = [k.zone_of(*obs.pos[i]) for i in range(2)]
        if z[0] == self.home[1] and z[1] == self.home[0] and self.home[0] != self.home[1]:
            self.home = [self.home[1], self.home[0]]
        p = self.p
        E = self.earliest_change(obs)
        # the margin is slack for getting back before the earliest split; once the split may
        # come any step there is no such deadline, only the risk per step, so it is dropped
        margin = self.opts.get("zone_margin", 2) if E > obs.step + 1 else 0
        self.planner.trap = dict(
            home=list(self.home), cz=k.close_zone, to_zone=k.to_zone[cur], E=E,
            margin=margin, p=p, cost=float(self.opts["trap_cost"]),
            T=self.sim_max_steps, L=self.H + (1.0 / p if p > 0 else 10**6))

    def roles(self, obs, ph):
        """Each cook's role this phase from option ``roles``: {"<phase>": [role of
        identity 0, role of identity 1]}, roles "all", "loader" (ingredients only)
        or "server" (plates, soups, dishes only). A cook's identity is the room it
        is in when the phase has two rooms, else its zone, else its seat."""
        spec = self.opts.get("roles")
        if not spec:
            if self.opts.get("loader_role", 0):
                return self.loader_roles(obs, ph)
            return None
        cur = obs.layout_index % 2
        table = spec.get(str(cur))
        if not table:
            return None
        k = self.kitchen
        ident = []
        for i in range(2):
            x, y = obs.pos[i]
            if ph.n_rooms >= 2:
                ident.append(ph.room_of(x, y))
            elif k.zone is not None:
                ident.append(self.home[i])
            else:
                ident.append(i)
        if ident[0] == ident[1]:
            ident = [0, 1]
        return [table[ident[i]] if 0 <= ident[i] < len(table) else "all" for i in range(2)]

    def loader_roles(self, obs, ph):
        """Option ``loader_role`` (palette, 10-29): in a kitchen of one room whose pots are each
        worked from a single cell, one cook loads (ingredients only) and the other serves (plates,
        soups, dishes) -- so the two do not queue for that cell with onions. Who loads is read
        off the state at every plan: the one holding an ingredient (if only one does), else the
        loader of the last plan while it does not hold a plate or a dish, else the one nearer
        the ingredient piles. None (no roles) anywhere else."""
        if ph.n_rooms >= 2 or not ph.pots or not ph.piles:
            self.loader = None
            return None
        if any(len({s // 4 for s in ph.spots[c]}) > 1 for c in ph.pots):
            self.loader = None
            return None
        ing = [bool(obs.inv[i]) and is_ingredient(obs.inv[i]) for i in range(2)]
        busy = [bool(obs.inv[i]) and not is_ingredient(obs.inv[i]) for i in range(2)]
        prev = getattr(self, "loader", None)
        if ing[0] != ing[1]:
            ld = 0 if ing[0] else 1
        elif prev is not None and not busy[prev]:
            ld = prev
        elif busy[0] != busy[1]:
            ld = 1 if busy[0] else 0
        else:
            piles = [c for cells in ph.piles.values() for c in cells]
            d = [min(ph.cost_to[c][ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i])] for c in piles)
                 for i in range(2)]
            ld = 0 if d[0] <= d[1] else 1
        self.loader = ld
        return ["loader" if i == ld else "server" for i in range(2)]

    def go_home(self, obs, ph, i):
        """Goal poses that bring cook i back into its zone, if it must go now."""
        k = self.kitchen
        if k.zone is None or not self.opts.get("zones", 1) or obs.layout_index % 2 == k.split_phase:
            return None
        if self.opts.get("trap_cost", 0):
            return self.go_home_trap(obs, ph, i)
        x, y = obs.pos[i]
        if k.zone_of(x, y) == self.home[i]:
            return None
        pose = ph.pose(x, y, obs.dir[i])
        back = k.to_zone[obs.layout_index % 2][self.home[i]][pose]
        if obs.step + back + self.opts.get("zone_margin", 2) < self.earliest_change(obs):
            return None
        if self.opts.get("excursion", 0) > 0:
            # out on an allowed excursion: the planner brings it back
            return None
        return frozenset(s for s in range(ph.S) if k.zone[s // 4] == self.home[i] and ph.floor[s // 4])

    def go_home_trap(self, obs, ph, i):
        """With trap costs: a cook in the wrong part with nothing planned there walks back
        once a split may come within its way back plus ``trap_slack`` steps."""
        k = self.kitchen
        pose = ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i])
        t = self.tasks[i]
        idle = t is None or t.kind == "wait" or t.cell is None
        home = frozenset(s for s in range(ph.S) if k.zone[s // 4] == self.home[i] and ph.floor[s // 4])
        if idle and k.zone[pose // 4] < 0:
            return home  # nothing to do in a doorway: clear it
        if k.close_zone[pose] == self.home[i]:
            return None
        if not idle:
            return None
        back = k.to_zone[obs.layout_index % 2][self.home[i]][pose]
        slack = self.opts.get("trap_slack", 10)
        if obs.step + back + self.opts.get("zone_margin", 2) + slack < self.earliest_change(obs):
            return None
        return home

    # -- the model's view of the state ------------------------------------

    def root(self, obs, ph):
        pots = {}
        for (x, y) in ph.pots:
            cont = int(obs.items[y, x])
            timer = int(obs.timer[y, x])
            ready = obs.step + timer if timer > 0 else None
            cooking = timer > 0
            # idle accounting: a cooking pot is busy until ready; any other is idle from now
            idle_since = ready if cooking else obs.step
            pots[(x, y)] = [cont, ready, obs.step, obs.step - 1, idle_since, 0]
        counters = {}
        for (x, y) in ph.counters:
            it = int(obs.items[y, x])
            if it:
                counters[(x, y)] = [it, obs.step]
        cooks = []
        for i in range(2):
            x, y = obs.pos[i]
            cooks.append([ph.pose(x, y, obs.dir[i]), int(obs.inv[i]), obs.step, obs.step])
        return Node(pots, counters, cooks, 0.0, [None, None], 0.0, ())

    def valid_now(self, obs, i, task):
        """Would interacting now do what the task means?"""
        held = obs.inv[i]
        if task.kind == "wait" or task.cell is None:
            return False
        x, y = task.cell
        it = int(obs.items[y, x])
        if task.kind in ("pick_ing", "pick_plate"):
            return held == 0
        if task.kind == "pick_counter":
            return held == 0 and it != 0
        if task.kind in ("put_counter", "drop"):
            return held != 0 and it == 0
        if task.kind == "put_pot":
            return is_ingredient(held) and int(obs.timer[y, x]) == 0 and not it & COOKED and \
                count(it) < count(obs.recipe)
        if task.kind == "soup":
            return held == PLATE and bool(it & COOKED)
        if task.kind == "deliver":
            return bool(held & COOKED)
        return False

    # -- acting -------------------------------------------------------------

    def act(self, obs):
        if obs.layout_index != self.last_index:
            self.last_change = obs.step
            self.last_index = obs.layout_index
            self.tasks = [None, None]
        ph = self.kitchen.of(obs.layout_index)
        changed_hands = obs.inv != self.prev_inv
        self.prev_inv = list(obs.inv)
        if (self.tasks[0] is None or self.tasks[1] is None or changed_hands
                or obs.step - self.last_plan_step >= self.replan_every):
            keep = [t.key() if t is not None else None for t in self.tasks]
            legacy = (obs.previous_recipe | PLATE | COOKED) if obs.legacy > 0 else None
            allowed, extra, stock = self.strategy(obs, ph)
            root = self.root(obs, ph)
            solo = self._pure_cook(obs, ph) if self.opts.get("supply_solo", 0) else None
            if solo is not None:
                # option supply_solo: the cook in a pile-only room is scripted (supply_need); the partner is
                # planned alone, on the kitchen as it stands, not counting on moves the script will not make
                root.cooks[solo][2] = 10**8
                root.cooks[solo][3] = 10**8
            best = self.planner.plan(root, obs.recipe, ph, obs.step, keep=keep, legacy_dish=legacy,
                                     allowed=allowed, extra_plates=extra, stock_cells=stock,
                                     next_recipe=self.next_recipe, compat_risk=self.compat_risk,
                                     park_cells=self.park)
            if self.opts.get("rerank", 0):
                best = self.rerank(obs, ph, best, int(self.opts["rerank"]), legacy)
            self.tasks = list(best.first)
            # where a waiting cook goes next in the plan: it can stand there already
            self.next_task = [None, None]
            for i, t in best.plan:
                if self.next_task[i] is None and t.kind != "wait" and t is not best.first[i]:
                    self.next_task[i] = t
            self.last_plan_step = obs.step
        if self.opts.get("supply_need", 0):
            self.supply_need(obs, ph)
        elif self.opts.get("supplier", 0):
            self.supplier_override(obs, ph)
        if getattr(self.kitchen, "same_zone", None) is not None:
            self.same_room_stock(obs, ph)
        if self.opts.get("reload", 0):
            self.reload_override(obs, ph)
        if self.opts.get("lane", 0):
            self.clear_lane(obs, ph)
        self.apply_force(obs, changed_hands)
        return self.execute(obs, ph)

    def clear_lane(self, obs, ph):
        """Option ``lane`` (11-05, general heuristic; distance_2 D/E): in a kitchen of two or more rooms, a cook that
        holds a plate while no pot of its room cooks or holds a soup, and an ingredient one of those pots can take
        waits on a hand-over counter of its room, puts the plate down on a free counter of its own room (not a
        hand-over), so its hands are free to take the ingredient in -- instead of both standing, one with the plate,
        the other with the next onion, the hand-over full."""
        from baselines.Planner.v2.planner import Task
        from baselines.Planner.v2.sim import PLATE

        if ph.n_rooms < 2:
            return
        n_recipe = count(obs.recipe)
        if int(self.opts["lane"]) >= 2:
            self._dish_lane(obs, ph, Task)
        for i in range(2):
            if obs.inv[i] != PLATE:
                continue
            r = ph.room_of(*obs.pos[i])
            if r < 0:
                continue
            pots = [c for c in ph.pots if r in ph.station_rooms[c]]
            if not pots:
                continue
            busy = any(int(obs.timer[y, x]) > 0 or int(obs.items[y, x]) & COOKED for (x, y) in pots)
            room_left = any(count(int(obs.items[y, x])) < n_recipe for (x, y) in pots)
            if busy or not room_left:
                continue
            hand = [c for c in ph.counters if r in ph.station_rooms[c] and len(ph.station_rooms[c]) >= 2]
            if not any(is_ingredient(int(obs.items[c[1], c[0]])) for c in hand):
                continue
            own = [c for c in ph.counters if ph.station_rooms[c] == {r} and not int(obs.items[c[1], c[0]])]
            if not own:
                continue
            pose = ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i])
            c = min(own, key=lambda c: ph.cost_to[c][pose])
            self.tasks[i] = Task(c, "put_counter", 0, obs.step, PLATE)

    def _dish_lane(self, obs, ph, Task):
        """``lane`` >= 2: the way back for the dish. When cook i's room cooks but has no window (its dishes cross the
        hand-overs to the partner's room) and the soup is cooked, cooking with at most ``lane_soon`` (8) steps to go,
        or already in i's hands as a dish: the partner does not fill the last free hand-over with an ingredient (it
        puts it down on a counter of its own room instead), and if every hand-over is taken and one holds an
        ingredient while i holds the dish, the partner, hands free, takes that ingredient back off."""
        soon = int(self.opts.get("lane_soon", 8))
        for i in range(2):
            j = 1 - i
            r, r2 = ph.room_of(*obs.pos[i]), ph.room_of(*obs.pos[j])
            if r < 0 or r2 < 0 or r == r2:
                continue
            if any(r in ph.station_rooms[c] for c in ph.goals) or not any(r2 in ph.station_rooms[c] for c in ph.goals):
                continue
            pots = [c for c in ph.pots if r in ph.station_rooms[c]]
            dish = bool(obs.inv[i] & COOKED)
            due = dish or any(int(obs.items[y, x]) & COOKED or 0 < int(obs.timer[y, x]) <= soon for (x, y) in pots)
            if not due:
                continue
            hand = [c for c in ph.counters if r in ph.station_rooms[c] and r2 in ph.station_rooms[c]]
            if not hand:
                continue
            free = [c for c in hand if not int(obs.items[c[1], c[0]])]
            held = obs.inv[j]
            pose = ph.pose(obs.pos[j][0], obs.pos[j][1], obs.dir[j])
            t = self.tasks[j]
            if held and is_ingredient(held) and len(free) <= 1 and t is not None and t.kind in ("put_counter", "drop") \
                    and t.cell in hand:
                own = [c for c in ph.counters if ph.station_rooms[c] == {r2} and not int(obs.items[c[1], c[0]])]
                self.tasks[j] = Task(min(own, key=lambda c: ph.cost_to[c][pose]), "put_counter", 0, obs.step, held) \
                    if own else None
            elif dish and not free and not held:
                ings = [c for c in hand if is_ingredient(int(obs.items[c[1], c[0]]))]
                if ings:
                    c = min(ings, key=lambda c: ph.cost_to[c][pose])
                    self.tasks[j] = Task(c, "pick_counter", 0, obs.step, int(obs.items[c[1], c[0]]))

    def same_room_stock(self, obs, ph):
        """Option ``same_room``: in the last ``same_room_window`` steps (default 20, the mask) before the change into a
        kitchen whose plates will be shut in a room of their own, one cook lays in plates on the work room's stock
        counters until ``same_room`` of them wait there: the cook with free hands (or a plate) nearer the plate
        pile; what it holds otherwise is left to the planner."""
        from baselines.Planner.v2.planner import Task
        from baselines.Planner.v2.sim import PLATE

        k = self.kitchen
        cur = obs.layout_index % 2
        if cur == k.split_phase or not ph.plate_piles:
            return
        if self.earliest_change(obs) - obs.step > int(self.opts.get("same_room_window", 20)):
            return
        cells = [c for c in k.stock_cells[cur] if c in ph.spots]
        if not cells:
            return
        have = sum(1 for c in cells if int(obs.items[c[1], c[0]]) == PLATE)
        if have >= int(self.opts["same_room"]):
            return
        free = [c for c in cells if not int(obs.items[c[1], c[0]])]
        cand = []
        for i in range(2):
            held = obs.inv[i]
            if held not in (0, PLATE):
                continue
            pose = ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i])
            d = min(ph.cost_to[c][pose] for c in ph.plate_piles)
            cand.append((0 if held == PLATE else 1, d, i, pose))
        if not cand or not free:
            return
        _, _, i, pose = min(cand)
        if obs.inv[i] == PLATE:
            c = min(free, key=lambda c: ph.cost_to[c][pose])
            self.tasks[i] = Task(c, "put_counter", 0, obs.step, PLATE)
        else:
            c = min(ph.plate_piles, key=lambda c: ph.cost_to[c][pose])
            self.tasks[i] = Task(c, "pick_plate", 0, obs.step, PLATE)

    def supplier_override(self, obs, ph, only=None):
        """Option ``supplier`` = N (11-03, family-set plans): in a kitchen of two or more rooms the cooks pass
        supplies across the wall without standing idle.

        * A cook whose room works no pot and no window (only piles) can do nothing else: it always takes from its
          room's pile and puts it on the free hand-over counter nearest the partner's pots, until N items wait on
          those counters (a plate only while fewer than one waits per two waiting ingredients, when it has both).
        * With option ``supply_idle`` also a cook whose room has more: whenever the planner leaves it idle (no
          task or a wait), it passes over what the partner's room has a pot for but no pile of (ingredients up to
          N waiting, plates up to one), empty-handed or holding it already.
        Overrides the planner's task for that cook only; the partner's plan is the planner's."""
        from baselines.Planner.v2.planner import Task
        from baselines.Planner.v2.sim import ING_BASE, PLATE, PLATE_PILE

        cap = int(self.opts["supplier"])
        idle_too = bool(self.opts.get("supply_idle", 0))
        if ph.n_rooms < 2:
            return
        rooms = [ph.room_of(*obs.pos[i]) for i in range(2)]
        for i in range(2):
            if only is not None and i != only:
                continue
            r, r2 = rooms[i], rooms[1 - i]
            if r < 0 or r2 < 0 or r == r2:
                continue
            pots2 = [c for c in ph.pots if r2 in ph.station_rooms[c]]
            if not pots2:
                continue
            pure = not any(r in ph.station_rooms[c] for c in ph.pots + ph.goals)
            t = self.tasks[i]
            if not pure and not (idle_too and (t is None or t.kind == "wait" or t.cell is None)):
                continue
            kinds2 = {kd for kd, cells in ph.piles.items() if any(r2 in ph.station_rooms[c] for c in cells)}
            ing = [c for kd, cells in ph.piles.items() for c in cells if r in ph.station_rooms[c]
                   and (pure or kd not in kinds2)]
            plates = [c for c in ph.plate_piles if r in ph.station_rooms[c]]
            if plates and not pure and any(r2 in ph.station_rooms[c] for c in ph.plate_piles):
                plates = []
            if not ing and not plates:
                continue
            hand = [c for c in ph.counters if r in ph.station_rooms[c] and r2 in ph.station_rooms[c]]
            if self.earliest_change(obs) - obs.step <= int(self.opts.get("supply_stop", 12)):
                # the change is near: only counters that stay counters in the coming kitchen
                nxt = self.kitchen.phase[1 - obs.layout_index % 2]
                hand = [c for c in hand if nxt.static[c[1], c[0]] == WALL]
            if not hand:
                continue

            def far(c):
                poses = [s for s in ph.spots[c] if ph.room[s // 4] == r2]
                if not poses:
                    return 10**6
                return min(ph.cost_to[p][s] for p in pots2 for s in poses)

            items = [int(obs.items[c[1], c[0]]) for c in hand]
            n_plates = sum(1 for it in items if it == PLATE)
            n_ing = sum(1 for it in items if it and is_ingredient(it))
            held = obs.inv[i]
            pose = ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i])
            if held:
                if not (is_ingredient(held) or held == PLATE):
                    continue  # a dish: the planner's
                free = [c for c, it in zip(hand, items) if not it]
                # in a room with a window, keep one hand-over free for the dishes coming back
                if not pure and len(free) <= 1:
                    free = []
                if free:
                    c = min(free, key=lambda c: (far(c), ph.cost_to[c][pose]))
                    self.tasks[i] = Task(c, "put_counter", 0, obs.step, held)
                elif pure:
                    self.tasks[i] = None
                continue
            plate_cap = cap if pure else 1
            want_plate = bool(plates) and n_plates < plate_cap and (not ing or 2 * n_plates < n_ing)
            want_ing = bool(ing) and n_ing < cap
            if not want_plate and not want_ing:
                if pure:
                    self.tasks[i] = None
                continue
            src = plates if want_plate else ing
            c = min(src, key=lambda c: ph.cost_to[c][pose])
            kind = "pick_plate" if int(ph.static[c[1], c[0]]) == PLATE_PILE else "pick_ing"
            item = PLATE if kind == "pick_plate" else int(4 << (2 * (int(ph.static[c[1], c[0]]) - ING_BASE)))
            self.tasks[i] = Task(c, kind, 0, obs.step, item)

    def _reload_cells(self, ph, pot):
        """Counters whose working pose is at most ``reload_r`` actions from a working pose of ``pot`` (same floor),
        nearest first, as (cost, cell)."""
        cache = self.__dict__.setdefault("_reload_cache", {})
        key = (id(ph), pot)
        if key not in cache:
            r = int(self.opts.get("reload_r", 2))
            work = ph.spots[pot]
            out = []
            for c in ph.counters:
                if c in self.kitchen.handoff:
                    continue  # a hand-over between rooms is the relay's, not a store
                d = min(int(ph.D[w, s]) for w in work for s in ph.spots[c])
                if d <= r:
                    out.append((d, c))
            cache[key] = sorted(out)
        return cache[key]

    def reload_override(self, obs, ph, only=None):
        """Option ``reload`` (11-16, the pot's next batch; median 18-29 steps from a soup taken to the pot full again,
        most of it planned): per pot, while it cooks or holds a cooked soup, the next batch is laid in on the counters
        next to where the pot is worked from (``reload_r`` actions; one more may stay in a hand), and once the pot is
        free again it is loaded from there.

        * prep (the pot cooks / holds a soup): a cook the planner leaves idle (no task, or a wait) fetches what the
          next batch still misses (batch minus what lies on those counters and what the cooks hold); a cook holding
          a needed ingredient whose task is to put it down elsewhere or to wait puts it on the free counter of those
          nearest the pot (holding on to the last one: at most batch - 1 laid in); taking an ingredient back off them
          while the pot cannot take it is dropped from the plan;
        * load (the pot is free and short of its batch): an empty-handed cook sent to a pile or left idle takes an
          ingredient off those counters instead (the nearest one the other cook is not going for);
        * reload >= 2, hand-over: once the pot holds a cooked soup (or is 2 or fewer steps from it), a cook holding
          an ingredient waits at the working pose of the pot that the cook taking the soup does not use (the other
          working cell, when the pot has two) instead of standing in its way.

        Overrides the planner's task for that cook only (``only``: GREEDY's own seat). Default off (0)."""
        from baselines.Planner.v2.planner import Task
        from baselines.Planner.v2.sim import ING_BASE

        lvl = int(self.opts.get("reload", 0))
        if not lvl or not ph.pots:
            return
        if only is None or not hasattr(self, "_reload_goal"):
            self._reload_goal = [None, None]
        else:
            self._reload_goal[only] = None
        want = [(obs.recipe >> (2 + 2 * k)) & 3 for k in range(3)]
        size = sum(want)
        if size <= 0:
            return
        near_change = self.earliest_change(obs) - obs.step <= int(self.opts.get("reload_stop", 8))
        nxt = self.kitchen.phase[1 - obs.layout_index % 2]
        poses = [ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i]) for i in range(2)]
        seats = [only] if only is not None else [0, 1]
        for pot in ph.pots:
            if len({s // 4 for s in ph.spots[pot]}) < int(self.opts.get("reload_cells", 1)):
                continue  # option reload_cells = 2: only pots worked from two or more cells
            px, py = pot
            cont, timer = int(obs.items[py, px]), int(obs.timer[py, px])
            cells = [c for _, c in self._reload_cells(ph, pot)]
            if near_change:
                # what is laid in on a counter the coming kitchen takes away is lost
                cells = [c for c in cells if nxt.static[c[1], c[0]] == ph.static[c[1], c[0]]]
            prep = timer > 0 or bool(cont & COOKED)
            staged = [0, 0, 0]
            free = []
            for c in cells:
                it = int(obs.items[c[1], c[0]])
                if not it:
                    free.append(c)
                elif is_ingredient(it):
                    for k in range(3):
                        staged[k] += (it >> (2 + 2 * k)) & 3
            held = [0, 0, 0]
            for i in range(2):
                v = int(obs.inv[i])
                if v and is_ingredient(v):
                    for k in range(3):
                        held[k] += (v >> (2 + 2 * k)) & 3
            if prep:
                miss = [max(0, want[k] - staged[k] - held[k]) for k in range(3)]
                for i in seats:
                    t = self.tasks[i]
                    v = int(obs.inv[i])
                    idle = t is None or t.kind == "wait" or t.cell is None
                    other = self.tasks[1 - i]
                    if v == 0:
                        if t is not None and t.kind == "pick_counter" and t.cell in cells and is_ingredient(t.item):
                            self.tasks[i] = None  # no churn: it waits there for the pot
                            idle = True
                        if only is not None and not int(obs.inv[1 - i]) and self._reload_fetcher(obs, ph, poses) != i:
                            continue  # GREEDY: of two empty-handed cooks only one (read off the positions) fetches
                        if idle and any(miss) and not near_change:
                            k = next(k for k in range(3) if miss[k])
                            piles = [c for c in ph.piles.get(k, ()) if ph.cost_to[c][poses[i]] < 1000]
                            if piles:
                                c = min(piles, key=lambda c: ph.cost_to[c][poses[i]])
                                sp = ph.best_spot[c][poses[i]]
                                trip = ph.cost_to[c][poses[i]] + 1 + ph.cost_to[pot][sp]
                                # back by the time the soup is done (+ reload_slack), unless the other cook has
                                # the plate in hand or on its way: then the fetch costs nothing
                                ready = obs.step + timer if timer > 0 else obs.step
                                ov = int(obs.inv[1 - i])
                                plated = ov == PLATE or other is not None and other.kind in ("pick_plate", "soup")
                                if plated or obs.step + trip <= ready + int(self.opts.get("reload_slack", 4)):
                                    self.tasks[i] = Task(c, "pick_ing", sp, obs.step + ph.cost_to[c][poses[i]],
                                                         int(4 << (2 * k)))
                                    miss[k] -= 1
                        continue
                    if not is_ingredient(v):
                        continue
                    kinds = [k for k in range(3) if (v >> (2 + 2 * k)) & 3]
                    if not kinds or staged[kinds[0]] + 1 > want[kinds[0]]:
                        continue  # not part of the next batch (or it is laid in already)
                    putting_away = idle or t.kind in ("drop", "put_counter") and t.cell not in cells
                    if not putting_away:
                        continue
                    if sum(staged) >= size - 1 and lvl >= 1:
                        # the last one stays in hand, by the pot (off its working cells)
                        if lvl < 2 or not self._reload_wait(obs, ph, i, pot, poses, Task):
                            self._reload_park(obs, ph, i, pot, poses, Task)
                        continue
                    opts_ = [c for c in free if ph.cost_to[c][poses[i]] < 1000
                             and not (other is not None and other.cell == c)]
                    if opts_:
                        c = min(opts_, key=lambda c: (self._reload_cost(ph, pot, c), ph.cost_to[c][poses[i]]))
                        self.tasks[i] = Task(c, "put_counter", ph.best_spot[c][poses[i]],
                                             obs.step + ph.cost_to[c][poses[i]], v)
                        free.remove(c)
                        staged[kinds[0]] += 1
                if lvl >= 2 and (cont & COOKED or 0 < timer <= 2):
                    for i in seats:
                        v = int(obs.inv[i])
                        t = self.tasks[i]
                        if v and is_ingredient(v) and (t is None or t.kind == "wait" or t.cell is None
                                                       or t.kind == "put_pot" and t.cell == pot):
                            if not self._reload_wait(obs, ph, i, pot, poses, Task):
                                self._reload_park(obs, ph, i, pot, poses, Task)
                continue
            # load
            if count(cont) >= size:
                continue
            have = [(cont >> (2 + 2 * k)) & 3 for k in range(3)]
            if count(cont) + sum(held) >= size:
                continue  # what the cooks hold fills it
            for i in seats:
                if int(obs.inv[i]):
                    continue
                t = self.tasks[i]
                idle = t is None or t.kind == "wait" or t.cell is None
                if not (idle or t.kind == "pick_ing"):
                    continue
                other = self.tasks[1 - i]
                best = None
                for c in cells:
                    it = int(obs.items[c[1], c[0]])
                    if not it or not is_ingredient(it) or ph.cost_to[c][poses[i]] >= 1000:
                        continue
                    if other is not None and other.cell == c and other.kind == "pick_counter":
                        continue
                    if any(have[k] + ((it >> (2 + 2 * k)) & 3) > want[k] for k in range(3)):
                        continue
                    d = ph.cost_to[c][poses[i]]
                    if t is not None and t.kind == "pick_ing" and d > ph.cost_to[t.cell][poses[i]] + 2:
                        continue
                    if best is None or d < best[0]:
                        best = (d, c, it)
                if best is not None:
                    d, c, it = best
                    self.tasks[i] = Task(c, "pick_counter", ph.best_spot[c][poses[i]], obs.step + d, it)

    def _reload_fetcher(self, obs, ph, poses):
        """The cook nearer an ingredient pile (seat 0 on a tie): the one that fetches when both are empty-handed."""
        piles = [c for cells in ph.piles.values() for c in cells]
        d = [min((ph.cost_to[c][poses[i]] for c in piles), default=10**6) for i in range(2)]
        return 0 if d[0] <= d[1] else 1

    def _reload_cost(self, ph, pot, c):
        return min(int(ph.D[w, s]) for w in ph.spots[pot] for s in ph.spots[c])

    def _reload_wait(self, obs, ph, i, pot, poses, Task):
        """Cook i (holding the next batch's first ingredient) waits at a working pose of ``pot`` the other cook is not
        standing on or walking to; with no such pose, next to it (the planner's choice otherwise)."""
        j = 1 - i
        ot = self.tasks[j]
        busy = {poses[j] // 4}
        if ot is not None and ot.cell == pot and ot.pose is not None:
            busy.add(ot.pose // 4)
        spots = [s for s in ph.spots[pot] if s // 4 not in busy and ph.D[poses[i], s] < 1000]
        if spots:
            s = min(spots, key=lambda s: ph.D[poses[i], s])
            self.tasks[i] = Task(pot, "put_pot", s, obs.step + int(ph.D[poses[i], s]), int(obs.inv[i]))
            self._reload_goal[i] = frozenset([s])
            return True
        return False

    def _reload_park(self, obs, ph, i, pot, poses, Task):
        """Cook i, holding the next batch's last ingredient while the pot is busy, waits on a floor cell next to a
        working cell of ``pot`` (not on one, nor on the other cook's cell), the nearest; it heads for the pot (a
        put_pot task whose goal is that cell: no interaction while the pot cannot take it)."""
        work = {s // 4 for s in ph.spots[pot]}
        busy = work | {poses[1 - i] // 4}
        cand = set()
        for ci in work:
            x, y = ph.cells[ci]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                j = ph.cell_index.get((x + dx, y + dy))
                if j is not None and ph.floor[j] and j not in busy:
                    cand.update(4 * j + d for d in range(4))
        cand = [s for s in cand if ph.D[poses[i], s] < 1000]
        if not cand:
            self.tasks[i] = None
            return
        if poses[i] in cand:
            s = poses[i]
        else:
            s = min(cand, key=lambda s: ph.D[poses[i], s])
        self.tasks[i] = Task(pot, "put_pot", s, obs.step + int(ph.D[poses[i], s]), int(obs.inv[i]))
        self._reload_goal[i] = frozenset(4 * (s // 4) + d for d in range(4))

    def _pure_cook(self, obs, ph):
        """The cook (0 / 1) whose room in a divided kitchen works no pot and no window but has a pile, while the
        partner's room works a pot; else None."""
        if ph.n_rooms < 2:
            return None
        rooms = [ph.room_of(*obs.pos[i]) for i in range(2)]
        for i in range(2):
            r, r2 = rooms[i], rooms[1 - i]
            if r < 0 or r2 < 0 or r == r2:
                continue
            if any(r in ph.station_rooms[c] for c in ph.pots + ph.goals):
                continue
            if not any(r2 in ph.station_rooms[c] for c in ph.pots):
                continue
            if any(r in ph.station_rooms[c] for c in ph.plate_piles) or any(
                    r in ph.station_rooms[c] for cells in ph.piles.values() for c in cells):
                return i
        return None

    def supply_need(self, obs, ph, only=None):
        """Option ``supply_need`` = N (11-03, family-set plans; a successor of ``supplier``): in a kitchen of two or
        more rooms, a cook that can reach a pile its partner's room lacks passes what the partner's pots need,
        in the order they need it, over the hand-over counters between the two rooms.

        Need, from the partner's room: a plate per pot that cooks or holds a soup (first), the ingredients its
        unfinished pots still miss, then the next batch of a full pot (N - 1 ahead at most); minus what the
        partner holds and what already waits on the hand-overs. A cook whose room works no pot and no window
        is always on this (it has nothing else to do); with option ``supply_idle`` a cook whose room has more
        only when the planner leaves it idle. Something held that nothing needs now is passed only while two
        or more hand-overs are free, else put down on a counter of its own room. Overrides the planner's task
        for that cook only (``only``: GREEDY's own seat)."""
        from baselines.Planner.v2.planner import Task
        from baselines.Planner.v2.sim import ING_BASE, PLATE, PLATE_PILE

        ahead = max(0, int(self.opts["supply_need"]) - 1)
        idle_too = bool(self.opts.get("supply_idle", 0))
        if ph.n_rooms < 2:
            return
        rooms = [ph.room_of(*obs.pos[i]) for i in range(2)]
        n_recipe = count(obs.recipe)
        near_change = self.earliest_change(obs) - obs.step <= int(self.opts.get("supply_stop", 12))
        nxt = self.kitchen.phase[1 - obs.layout_index % 2]
        for i in range(2):
            if only is not None and i != only:
                continue
            r, r2 = rooms[i], rooms[1 - i]
            if r < 0 or r2 < 0 or r == r2:
                continue
            pots2 = [c for c in ph.pots if r2 in ph.station_rooms[c]]
            if not pots2:
                continue
            pure = not any(r in ph.station_rooms[c] for c in ph.pots + ph.goals)
            t = self.tasks[i]
            if not pure and not (idle_too and (t is None or t.kind == "wait" or t.cell is None)):
                continue
            ing2 = any(r2 in ph.station_rooms[c] for cells in ph.piles.values() for c in cells)
            plate2 = any(r2 in ph.station_rooms[c] for c in ph.plate_piles)
            ing = [c for cells in ph.piles.values() for c in cells if r in ph.station_rooms[c]] if not ing2 else []
            plates = [c for c in ph.plate_piles if r in ph.station_rooms[c]] if not plate2 else []
            if not ing and not plates:
                continue
            hand = [c for c in ph.counters if r in ph.station_rooms[c] and r2 in ph.station_rooms[c]]
            if near_change:
                hand = [c for c in hand if nxt.static[c[1], c[0]] == WALL]
            if not hand:
                continue
            # what the partner's pots need
            need_plate = need_ing = need_next = 0
            for (x, y) in pots2:
                cont, timer = int(obs.items[y, x]), int(obs.timer[y, x])
                if timer > 0 or cont & COOKED:
                    need_plate += 1
                    need_next += n_recipe
                else:
                    k = count(cont)
                    if k >= n_recipe:
                        need_plate += 1
                        need_next += n_recipe
                    else:
                        need_ing += n_recipe - k
            held2 = obs.inv[1 - i]
            if held2 == PLATE:
                need_plate -= 1
            elif held2 and is_ingredient(held2):
                need_ing -= 1
            items = [int(obs.items[c[1], c[0]]) for c in hand]
            for it in items:
                if it == PLATE:
                    need_plate -= 1
                elif it and is_ingredient(it):
                    if need_ing > 0:
                        need_ing -= 1
                    else:
                        need_next -= 1
            need_next = min(need_next, ahead)
            free = [c for c, it in zip(hand, items) if not it]

            def far(c):
                poses = [s for s in ph.spots[c] if ph.room[s // 4] == r2]
                if not poses:
                    return 10**6
                return min(ph.cost_to[p][s] for p in pots2 for s in poses)

            held = obs.inv[i]
            pose = ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i])
            if not held and hasattr(self, "_staging"):
                self._staging[i] = None
            if held and pure and getattr(self, "_staging", [None, None])[i] == held and self.opts.get("supply_stage", 0):
                # carrying something to stage: onto the free counter of the own room nearest the hand-overs
                own = self._stage_cells(obs, ph, r, hand)
                if own:
                    self.tasks[i] = Task(own[0], "put_counter", 0, obs.step, held)
                    continue
            if held:
                if held == PLATE:
                    useful = plates and need_plate > 0
                elif is_ingredient(held):
                    useful = bool(ing) and (need_ing > 0 or need_next > 0)
                else:
                    continue  # a dish: the planner's
                spare = len(free) - (0 if pure else 1)  # in a room with a window one stays free for dishes
                if free and (useful and spare >= 1 or spare >= 2):
                    c = min(free, key=lambda c: (far(c), ph.cost_to[c][pose]))
                    self.tasks[i] = Task(c, "put_counter", 0, obs.step, held)
                elif pure and useful and self.opts.get("supply_stage", 0):
                    # every hand-over taken: wait at the one the partner clears first, item in hand
                    c = min(hand, key=lambda c: (far(c), ph.cost_to[c][pose]))
                    self.tasks[i] = Task(c, "put_counter", 0, obs.step, held)
                elif pure:
                    own = [c for c in ph.counters if ph.station_rooms[c] == {r} and not int(obs.items[c[1], c[0]])]
                    if not useful and own:
                        c = min(own, key=lambda c: ph.cost_to[c][pose])
                        self.tasks[i] = Task(c, "put_counter", 0, obs.step, held)
                    else:
                        self.tasks[i] = None
                continue
            if len(free) - (0 if pure else 1) < 1 and not (pure and self.opts.get("supply_stage", 0)):
                if pure:
                    self.tasks[i] = None
                continue
            plate_now = bool(plates) and need_plate > 0
            src, kind = None, None
            if plate_now and (need_ing <= 0 or not ing):
                src, kind = plates, "pick_plate"
            elif ing and need_ing > 0:
                src, kind = ing, "pick_ing"
            elif plate_now:
                src, kind = plates, "pick_plate"
            elif ing and need_next > 0:
                src, kind = ing, "pick_ing"
            if src is None:
                if pure:
                    self.tasks[i] = None
                    self._stage(obs, ph, i, r, hand, ing, plates, pose, need_plate, Task)
                continue
            # an item on a counter of the cook's own room is taken before the pile
            own_items = [c for c in ph.counters if r in ph.station_rooms[c] and c not in hand
                         and int(obs.items[c[1], c[0]]) and (
                             (kind == "pick_plate" and int(obs.items[c[1], c[0]]) == PLATE) or
                             (kind == "pick_ing" and is_ingredient(int(obs.items[c[1], c[0]]))))]
            c = min(src, key=lambda c: ph.cost_to[c][pose])
            if own_items:
                c2 = min(own_items, key=lambda c: ph.cost_to[c][pose])
                if ph.cost_to[c2][pose] <= ph.cost_to[c][pose]:
                    self.tasks[i] = Task(c2, "pick_counter", 0, obs.step, int(obs.items[c2[1], c2[0]]))
                    continue
            item = PLATE if kind == "pick_plate" else int(4 << (2 * (int(ph.static[c[1], c[0]]) - ING_BASE)))
            self.tasks[i] = Task(c, kind, 0, obs.step, item)

    def _stage_cells(self, obs, ph, r, hand):
        """Free counters worked only from room r, nearest the hand-over counters first (option supply_stage)."""
        hand_poses = [s for c in hand for s in ph.spots[c] if ph.room[s // 4] == r]
        cells = []
        for c in ph.counters:
            if ph.station_rooms[c] != {r} or int(obs.items[c[1], c[0]]):
                continue
            d = min((ph.D[a, b] for a in hand_poses for b in ph.spots[c]), default=10**6)
            cells.append((d, c))
        return [c for _, c in sorted(cells)]

    def _stage(self, obs, ph, i, r, hand, ing, plates, pose, need_plate, Task):
        """Option ``supply_stage`` = M: a supplier with nothing needed lays the next items in on its own room's
        counters nearest the hand-overs (at most M waiting there), so it passes them in a few steps when asked."""
        from baselines.Planner.v2.sim import ING_BASE, PLATE, PLATE_PILE

        m = int(self.opts.get("supply_stage", 0))
        if not m or obs.inv[i]:
            return
        if self.earliest_change(obs) - obs.step <= int(self.opts.get("supply_stop", 12)):
            return
        staged = [int(obs.items[c[1], c[0]]) for c in ph.counters if ph.station_rooms[c] == {r}]
        n_ing = sum(1 for it in staged if it and is_ingredient(it))
        n_pl = sum(1 for it in staged if it == PLATE)
        if n_ing + n_pl >= m or not self._stage_cells(obs, ph, r, hand):
            return
        src = plates if plates and (not ing or 3 * n_pl < n_ing) else ing
        if not src:
            return
        c = min(src, key=lambda c: ph.cost_to[c][pose])
        item = PLATE if int(ph.static[c[1], c[0]]) == PLATE_PILE else int(4 << (2 * (int(ph.static[c[1], c[0]]) - ING_BASE)))
        if not hasattr(self, "_staging"):
            self._staging = [None, None]
        self._staging[i] = item
        self.tasks[i] = Task(c, "pick_plate" if item == PLATE else "pick_ing", 0, obs.step, item)

    def apply_force(self, obs, changed_hands):
        """Tasks imposed from outside (rollout search) hold until that cook's hands change."""
        force = getattr(self, "force", None)
        if not force:
            return
        spots = self.kitchen.of(obs.layout_index).spots
        for i in range(2):
            if force[i] is None:
                continue
            if (changed_hands and obs.inv[i] != self.force_inv[i] or obs.step - self.force_step > 30
                    or force[i].cell not in spots):
                force[i] = None
                continue
            self.tasks[i] = force[i]

    def set_force(self, obs, tasks):
        self.force = list(tasks)
        self.force_inv = list(obs.inv)
        self.force_step = obs.step

    def rerank(self, obs, ph, best, k, legacy):
        """Among the beam's best finished plans with distinct first tasks, take the
        one whose chains (repeated) deliver most over 100 steps in the event model."""
        from baselines.Planner.v2.chainplan import ChainOracle, World, evaluate

        seen, cands = set(), []
        for n in self.planner.last_done:
            key = tuple(t.key() if t is not None else None for t in n.first)
            if key in seen:
                continue
            seen.add(key)
            cands.append(n)
            if len(cands) >= k:
                break
        if len(cands) <= 1:
            return best
        held = [int(obs.inv[0]), int(obs.inv[1])]
        cooks = [(ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i]), held[i]) for i in range(2)]
        pots = {}
        for (x, y) in ph.pots:
            cont, timer = int(obs.items[y, x]), int(obs.timer[y, x])
            pots[(x, y)] = [cont, obs.step + timer if timer > 0 else (obs.step if cont & COOKED else None), obs.step]
        counters = {(x, y): int(obs.items[y, x]) for (x, y) in ph.counters if int(obs.items[y, x])}
        world = World(ph, obs.recipe, ph.goals, [])
        leg = -1 if legacy is None else legacy
        scored = []
        for n in cands:
            plans = []
            for i in range(2):
                ch = ChainOracle.chains_from_tasks(self, [t for j, t in n.plan if j == i], held[i])
                rest = [c for c in ch if (c[2] if c[0] == "ing" else c[1]) is not None]
                plans.append(ch + rest * 3)
            v = evaluate(world, plans, cooks, pots, counters, obs.step, 100, 0.99, leg, skip=True)[0]
            scored.append((v + 0.01 * n.score, n))
        return max(scored, key=lambda x: x[0])[1]

    def execute(self, obs, ph):
        goals = []
        inter = []
        for i in range(2):
            home = self.go_home(obs, ph, i)
            if home is not None:
                goals.append(home)
                inter.append(False)
                continue
            t = self.tasks[i]
            if t is None or t.kind == "wait" or t.cell is None:
                nt = getattr(self, "next_task", [None, None])[i]
                if self.opts.get("preposition", 0) and t is not None and t.kind == "wait" and nt is not None \
                        and nt.cell in ph.spots:
                    goals.append(frozenset(ph.spots[nt.cell]))
                else:
                    goals.append(None)
                inter.append(False)
                continue
            rg = getattr(self, "_reload_goal", None)  # option reload: a given working pose
            goals.append(rg[i] if rg is not None and rg[i] is not None and t.kind == "put_pot"
                         else frozenset(ph.spots[t.cell]))
            inter.append(self.valid_now(obs, i, t))
        poses = [ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i]) for i in range(2)]
        if self.opts.get("gate", 0):
            self._gate(obs, ph, poses, goals, inter)
        if self.opts.get("unlock", 0):
            out = self._unlock(obs, ph, poses, goals, inter)
            if out is not None:
                return out
        if not self.opts.get("lookahead_motion", 0):
            return self.motion.act(ph, poses, goals, inter)
        nexts, waits = [None, None], [1, 1]
        for i in range(2):
            nt = getattr(self, "next_task", [None, None])[i]
            if nt is not None and nt.cell in ph.spots and goals[i] is not None:
                nexts[i] = frozenset(ph.spots[nt.cell])
            t = self.tasks[i]
            if t is not None and t.cell is not None and not inter[i]:
                waits[i] = self.expected_wait(obs, t)
        return self.motion.act(ph, poses, goals, inter, next_goals=nexts, waits=waits)

    def _ready_in(self, obs, i, t):
        """Steps until cook i's task can be done at its station: 0 now; a soup's cooking time left; GATE_LATER when
        it waits on something else first (a pot that still holds a soup must be emptied before it takes the next
        batch; a soup that is not cooking yet)."""
        if self.valid_now(obs, i, t):
            return 0
        x, y = t.cell
        it, timer = int(obs.items[y, x]), int(obs.timer[y, x])
        if t.kind == "soup" and obs.inv[i] == PLATE:
            if timer > 0:
                return timer
        return GATE_LATER

    @staticmethod
    def _dead_end(ph, c):
        x, y = ph.cells[c]
        n = 0
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            j = ph.cell_index.get((x + dx, y + dy))
            n += j is not None and ph.floor[j]
        return n <= 1

    @staticmethod
    def _dead_end_len(ph, c):
        """Cells of the one-wide way from dead-end cell c to the first cell with three or more floor neighbours."""
        def nbrs(ci):
            x, y = ph.cells[ci]
            out = []
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                j = ph.cell_index.get((x + dx, y + dy))
                if j is not None and ph.floor[j]:
                    out.append(j)
            return out

        prev, cur, n = None, c, 1
        while True:
            nb = [j for j in nbrs(cur) if j != prev]
            if len(nb) != 1 or len(nbrs(nb[0])) > 2:
                return n
            prev, cur, n = cur, nb[0], n + 1

    def _gate(self, obs, ph, poses, goals, inter):
        """Option ``gate`` (11-06, Blackout 1: two cooks shuffling in the one-wide way to the pot): when both cooks
        make for the same dead-end cell (one floor neighbour: they cannot pass there) and one of them cannot do its
        task there before the other has done its own (an onion for a pot whose soup is still in it, while the
        partner brings the plate for that soup), the later one waits
        outside: its goal becomes the nearest free cell, on its way, off the earlier one's way in and out (the walk
        to its station and on to its next one -- for a soup, to the nearest window). In a dead end it so stands
        aside instead of stepping in and out in front of the partner. Goals change in place; nothing else."""
        tasks = self.tasks
        if any(g is None for g in goals) or any(t is None or t.kind == "wait" or t.cell is None for t in tasks):
            return
        cells = [{s // 4 for s in goals[i]} for i in range(2)]
        shared = cells[0] & cells[1]
        # only where the two cannot pass: a shared cell at the end of a one-wide way (one floor neighbour)
        if not any(self._dead_end(ph, c) for c in shared):
            return
        r = [self._ready_in(obs, i, tasks[i]) for i in range(2)]
        alike = r[0] == r[1]
        if alike:
            # gate = 2 (11-06, found on a map test kitchen F: the second cook walked up the one-wide way behind the first to the same
            # far pile and came back empty): with both ready alike, the one farther from the shared cell waits
            # (cook 1 on a tie), off the nearer one's way in and on -- for a pile, near the pot it then works
            if int(self.opts.get("gate", 0)) < 2:
                return
            # only up a long one-wide way (>= gate_len cells from the dead end to the first fork): following
            # up a short one costs a step or two
            if max(self._dead_end_len(ph, c) for c in shared if self._dead_end(ph, c)) < int(
                    self.opts.get("gate_len", 4)):
                return
            D = ph.Dl
            d = [min(D[poses[i]][g] for g in goals[i]) for i in range(2)]
            q = 0 if d[0] > d[1] else 1
        else:
            q = 0 if r[0] > r[1] else 1  # the one that waits
        p = 1 - q
        # the earlier one's way: to its station, then on to its next station
        bad = set()
        fP = self.motion.field(ph, goals[p])
        hz = 4 * self.motion.horizon if alike else self.motion.horizon  # gate 2 (alike): the whole long way
        trajP = self.motion._greedy_path(ph, poses[p], fP, hz)
        bad.update(s // 4 for s in trajP)
        nxt = None
        nt = getattr(self, "next_task", [None, None])[p]
        if nt is not None and nt.cell in ph.spots:
            nxt = frozenset(ph.spots[nt.cell])
        elif tasks[p].kind == "soup" and ph.goals:
            nxt = frozenset(s for g in ph.goals for s in ph.spots[g])
        elif alike and tasks[p].kind in ("pick_ing", "pick_plate") and ph.pots:
            nxt = frozenset(s for c in ph.pots for s in ph.spots[c])
        if nxt is not None:
            end = trajP[-1]
            trajN = self.motion._greedy_path(ph, end, self.motion.field(ph, nxt), hz)
            bad.update(s // 4 for s in trajN)
        D = ph.Dl
        best = None
        for g in goals[q]:
            for s in range(ph.S):
                if not ph.floor[s // 4] or s // 4 in bad:
                    continue
                a, b = D[poses[q]][s], D[s][g]
                if a >= INF or b >= INF:
                    continue
                key = (a + b, b)
                if best is None or key < best[0]:
                    best = (key, s)
        if best is None:
            return
        # any facing at the waiting cell
        c = best[1] // 4
        goals[q] = frozenset(4 * c + d for d in range(4))
        inter[q] = False

    def _unlock(self, obs, ph, poses, goals, inter):
        """Option ``unlock`` (11-05, general heuristic): two cooks that shuffle back and forth (the same cells and
        hands every other step for 7 steps, e.g. face to face in a one-wide corridor, each waiting for the other to
        give way) are parted: for ``unlock`` steps one of them -- the one without a plate or dish, else cook 1; the
        other one the next time it happens -- yields: it has no goal, and the motion layer walks it off the
        other's way (the ``unblock`` rule) while the other goes on."""
        hist = getattr(self, "_hist", None)
        if hist is None or (hist and hist[-1][0] > obs.step) or (hist and hist[-1][0] < obs.step - 1):
            hist = self._hist = []
            self._yield = None
            self._yields = 0
        hist.append((obs.step, tuple(tuple(p) for p in obs.pos), tuple(obs.inv)))
        del hist[:-8]
        y = self._yield
        if y is None or obs.step >= y[1]:
            self._yield = None
            if len(hist) >= 7:
                h = [x[1:] for x in hist[-7:]]
                if h[6] == h[4] == h[2] == h[0] and h[5] == h[3] == h[1] and h[6] != h[5]:
                    serving = [bool(obs.inv[i] & (PLATE | COOKED)) for i in range(2)]
                    q = 1 if serving[0] == serving[1] else (0 if serving[1] else 1)
                    if self._yields % 2:
                        q = 1 - q
                    self._yields += 1
                    self._yield = (q, obs.step + int(self.opts["unlock"]))
                    del hist[:]
        if self._yield is None:
            return None
        q = self._yield[0]
        g, it = list(goals), list(inter)
        g[q], it[q] = None, False
        keep = self.motion.unblock
        self.motion.unblock = 1
        try:
            return self.motion.act(ph, poses, g, it)
        finally:
            self.motion.unblock = keep

    def expected_wait(self, obs, t):
        """Steps until a task that cannot be done yet will be possible by
        itself (a soup cooking); None if that takes the other cook."""
        x, y = t.cell
        timer = int(obs.timer[y, x])
        if t.kind == "soup":
            return timer if timer > 0 else None
        return None


REGISTRY = {"oracle": Oracle}


def build(name, sim, **params):
    if name == "decentral" and name not in REGISTRY:
        from baselines.Planner.v2.greedy import Decentral

        REGISTRY["decentral"] = Decentral
    if name == "rollout" and name not in REGISTRY:
        from baselines.Planner.v2.rollout import RolloutOracle

        REGISTRY["rollout"] = RolloutOracle
    if name == "chains" and name not in REGISTRY:
        from baselines.Planner.v2.chainplan import ChainOracle

        REGISTRY["chains"] = ChainOracle
    return REGISTRY[name](sim, **params)


class SearchOracle(Oracle):
    """Joint plan kept and improved every step by perturb-and-complete search."""

    def __init__(self, sim, horizon=100, iters=24, temp=0.1, rho=0.02, gamma=0.99, seed=0, wait_always=False,
                 **kw):
        super().__init__(sim, gamma=gamma, **kw)
        from baselines.Planner.v2.search import Search

        self.search = Search(self.planner, horizon=horizon, iters=iters, temp=temp, rho=rho, seed=seed,
                             wait_always=wait_always)

    def reset(self, obs):
        super().reset(obs)
        self.incumbent = None

    def act(self, obs):
        if obs.layout_index != self.last_index:
            self.last_change = obs.step
            self.last_index = obs.layout_index
            self.incumbent = None
        ph = self.kitchen.of(obs.layout_index)
        legacy = (obs.previous_recipe | PLATE | COOKED) if obs.legacy > 0 else None
        allowed, extra, stock = self.strategy(obs, ph)
        self.planner.set_context(obs.recipe, ph, extra_plates=extra, legacy_dish=legacy, stock_cells=stock,
                                 next_recipe=self.next_recipe, compat_risk=self.compat_risk)
        root = self.root(obs, ph)
        queues, first, value = self.search.plan(root, obs.recipe, ph, obs.step, self.incumbent, allowed=allowed)
        self.tasks = list(first)
        acts = self.execute(obs, ph)
        # what is done this step leaves the queue
        inc = [list(queues[0]), list(queues[1])]
        for i in range(2):
            t = self.tasks[i]
            if t is None or not inc[i]:
                continue
            if (t.kind == "wait" and t.at <= obs.step) or acts[i] == A_INTERACT:
                inc[i].pop(0)
        self.incumbent = inc
        return acts


REGISTRY["search"] = SearchOracle

from baselines.Planner.v2.loops import LoopController  # noqa: E402

REGISTRY["loops"] = LoopController
