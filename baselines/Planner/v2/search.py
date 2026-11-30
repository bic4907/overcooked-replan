"""Anytime joint-plan search on the abstract model (``planner.Planner``).

A plan is a queue of task keys per cook. Playing a plan out on the abstract
model from the current state gives its value: discounted progress over a long
horizon. The controller keeps the best plan it has (the *incumbent*) from one
step to the next, and every step tries to beat it: it replays it from the new
state, then perturbs it -- one cook takes a different task at some point of
its queue -- and completes the rest with a randomised greedy policy. Whatever
scores best becomes the incumbent, and its first task per cook is executed.

Because whole plans are compared on their total value, a choice that pays
only later (handing an ingredient over a counter so the other cook can cook
with it, stocking the next batch by the pot) survives if it pays within the
horizon, which a beam pruned on partial progress does not see.
"""

from __future__ import annotations

import math
import random

ALT = ("<alt>", None)  # take something else here, then the policy
MARKS = ("<alt>", "<swap>")
PRODUCTIVE = ("pick_ing", "pick_plate", "pick_counter", "put_pot", "soup", "deliver")  # "<swap>": take something else here, then keep to the queue


def key_of(task):
    return (task.cell, task.kind)


class Search:
    def __init__(self, planner, horizon=100, iters=24, temp=0.1, rho=0.02, seed=0, wait_always=False):
        self.p = planner
        self.wait_always = wait_always
        self.horizon = horizon
        self.iters = iters
        self.temp = temp
        self.rho = rho
        self.rng = random.Random(seed)

    def rollout(self, root, recipe, ph, now, queues, alt=None, allowed=None, greedy=False):
        """Play queues (lists of task keys per cook) out, then the policy.

        ``alt`` = (cook, key to avoid): at the point marked ALT in that cook's
        queue, take a random task other than that key.
        Returns (value, played queues, first task per cook)."""
        p = self.p
        node = root.child()
        node.score = 0.0
        q = [list(queues[0]), list(queues[1])]
        follow = [True, True]
        played = [[], []]
        first = [None, None]
        end = now + self.horizon
        disc = p._disc
        rng = self.rng
        while True:
            c0, c1 = node.cooks[0][2], node.cooks[1][2]
            i = 0 if c0 <= c1 else 1
            if node.cooks[i][2] >= end:
                break
            cands = p.candidates(node, i, recipe, ph, allowed)
            if not self.wait_always:
                if not any(t.kind in PRODUCTIVE for t in cands):
                    cands.append(p.wait_task(node, i))
            else:
                cands.append(p.wait_task(node, i))
            choice = None
            if follow[i] and q[i]:
                head = q[i][0]
                if head[0] in MARKS:
                    avoid = head[1]
                    others = [t for t in cands if key_of(t) != avoid]
                    if others:
                        choice = rng.choice(others)
                    q[i].pop(0)
                    if head[0] == "<alt>":
                        follow[i] = False
                else:
                    for t in cands:
                        if key_of(t) == head:
                            choice = t
                            break
                    if choice is not None:
                        q[i].pop(0)
                    else:
                        follow[i] = False
            pot0 = p.potential(node, recipe)
            if choice is None:
                choice = self._policy(node, i, cands, recipe, now, pot0, greedy)
            p.apply(node, i, choice, recipe, now, pot0)
            played[i].append(key_of(choice))
            if first[i] is None:
                first[i] = choice
        value = node.score
        return value, played, first, node

    def _policy(self, node, i, cands, recipe, now, pot0, greedy):
        p = self.p
        t0 = node.cooks[i][2]
        best = None
        scores = []
        for t in cands:
            ch = node.child()
            ch.score = 0.0
            p.apply(ch, i, t, recipe, now, pot0)
            dur = t.at + 1 - t0
            # progress per step, with idling and zero-progress shuffles just below nothing
            g = ch.score / dur - (self.rho if t.kind == "wait" else 0.0) - 0.01
            scores.append(g)
        if greedy or self.temp <= 0:
            k = max(range(len(cands)), key=lambda j: scores[j])
            return cands[k]
        m = max(scores)
        ws = [math.exp((s - m) / self.temp) for s in scores]
        r = self.rng.random() * sum(ws)
        for t, w in zip(cands, ws):
            r -= w
            if r <= 0:
                return t
        return cands[-1]

    def plan(self, root, recipe, ph, now, incumbent=None, allowed=None):
        """Improve on ``incumbent`` (queues of keys); return (queues, first tasks, value)."""
        best = None
        if incumbent is not None:
            best = self.rollout(root, recipe, ph, now, incumbent, allowed=allowed, greedy=True)
        g = self.rollout(root, recipe, ph, now, ([], []), allowed=allowed, greedy=True)
        if best is None or g[0] > best[0]:
            best = g
        rng = self.rng
        for _ in range(self.iters):
            queues = best[1]
            i = rng.randrange(2)
            if not queues[i]:
                i = 1 - i
            if not queues[i]:
                break
            # perturb early decisions more often: they are the ones executed
            n = len(queues[i])
            k = min(int(rng.expovariate(1.0 / 3.0)), n - 1)
            new_q = [list(queues[0]), list(queues[1])]
            old = new_q[i]
            op = rng.random()
            if op < 0.3:  # something else here, then the policy
                new_q[i] = old[:k] + [("<alt>", old[k])]
            elif op < 0.6:  # something else here, the rest as it was
                new_q[i] = old[:k] + [("<swap>", old[k])] + old[k + 1:]
            elif op < 0.8:  # leave this one out
                new_q[i] = old[:k] + old[k + 1:]
            else:  # put something in before it
                new_q[i] = old[:k] + [("<swap>", None)] + old[k:]
            r = self.rollout(root, recipe, ph, now, new_q, allowed=allowed)
            if r[0] > best[0]:
                best = r
        return best[1], best[2], best[0]
