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

from baselines.oracle.kitchen import Kitchen
from baselines.oracle.motion import Motion
from baselines.oracle.planner import Node, Planner, Task
from baselines.oracle.sim import (
    A_INTERACT,
    A_STAY,
    COOKED,
    PLATE,
    POT,
    WALL,
    count,
    is_ingredient,
)


class Oracle:
    """Joint task planning (beam search over tasks) + coordinated motion."""

    def __init__(self, sim, width=24, horizon=40, gamma=0.985, replan_every=1, **kw):
        self.kitchen = Kitchen(sim)
        self.planner = Planner(self.kitchen, width=width, horizon=horizon, gamma=gamma, **kw)
        mname = kw.get("motion", "pst")
        if mname == "pst":
            self.motion = Motion(self.kitchen)
        else:
            from baselines.oracle.motion2 import PLANNERS

            self.motion = PLANNERS[mname](self.kitchen)
        self.replan_every = replan_every
        self.H = sim.H
        self.p = sim.p
        self.sim_max_steps = sim.max_steps
        self.opts = kw
        if kw.get("door_relay", 0) and self.kitchen.zone is not None:
            self.kitchen.add_door_handoffs()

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
                if self.home[0] == self.home[1] and k.phase[k.split_phase].n_rooms >= 2:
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
            best = self.planner.plan(self.root(obs, ph), obs.recipe, ph, obs.step, keep=keep, legacy_dish=legacy,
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
        self.apply_force(obs, changed_hands)
        return self.execute(obs, ph)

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
        from baselines.oracle.chainplan import ChainOracle, World, evaluate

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
            goals.append(frozenset(ph.spots[t.cell]))
            inter.append(self.valid_now(obs, i, t))
        poses = [ph.pose(obs.pos[i][0], obs.pos[i][1], obs.dir[i]) for i in range(2)]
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
        from baselines.oracle.greedy import Decentral

        REGISTRY["decentral"] = Decentral
    if name == "rollout" and name not in REGISTRY:
        from baselines.oracle.rollout import RolloutOracle

        REGISTRY["rollout"] = RolloutOracle
    if name == "chains" and name not in REGISTRY:
        from baselines.oracle.chainplan import ChainOracle

        REGISTRY["chains"] = ChainOracle
    return REGISTRY[name](sim, **params)


class SearchOracle(Oracle):
    """Joint plan kept and improved every step by perturb-and-complete search."""

    def __init__(self, sim, horizon=100, iters=24, temp=0.1, rho=0.02, gamma=0.99, seed=0, wait_always=False,
                 **kw):
        super().__init__(sim, gamma=gamma, **kw)
        from baselines.oracle.search import Search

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

from baselines.oracle.loops import LoopController  # noqa: E402

REGISTRY["loops"] = LoopController
