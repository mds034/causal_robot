"""The human for ArmGrid: sees the hidden `care` and physically corrects the arm, as in Bajcsy et al. 2017.

Unlike the LivingRoom human (at most one shove), this human keeps correcting the robot while it does the
wrong thing, up to `max_shoves` times per episode, the way Bajcsy's participants kept pushing an impedance
controlled robot that returned to its original trajectory. Total pushed cells (effort) and steps spent being
pushed (interaction time) are the analogues of their effort and interaction-time measures.

When the human cares about the task feature:

- It intervenes when the cup is somewhere the feature is nonzero (over or next to the laptop, raised above
  the table, tilted) and the robot's next intended action is not optimal under the true objective. After it
  first notices, it waits a reaction delay drawn from Normal(0.5, 0.5), clipped to 0..1 robot steps.
- It nudges the arm one cell (`push_cells`) along an action that is optimal under the true objective (the
  noisy-optimal human both Bajcsy's observation model and the memory agent assume), preferring the one that
  brings the feature to 0 in the fewest cells (ties broken at random). Bajcsy's participants corrected with
  a sequence of small pushes rather than by carrying the arm to the right route; on a grid a long sideways
  push would also finish the detour for the robot, leaving it nothing to learn.

When it does not care it never intervenes: the robot's default behaviour is already what it wants.
"""
from __future__ import annotations

import random
from typing import Optional

from armgrid import ArmAction, ArmGrid, ArmOracle


class ArmHuman:
    DELAY_MEAN, DELAY_STD, DELAY_LAST = 0.5, 0.5, 1

    def __init__(self, env: ArmGrid, rng: Optional[random.Random] = None, max_shoves: int = 10,
                 push_cells: int = 1):
        self.env = env
        self.rng = rng or random.Random()
        self.oracle = ArmOracle(env)
        self.max_shoves = max_shoves
        self.push_cells = push_cells
        self.reset()

    @classmethod
    def settings(cls, max_shoves: int = 10, push_cells: int = 1) -> dict:
        return {'intervenes': 'when care, phi(state) > 0 and the intended action is not optimal under the true objective',
                'delay': f'clip(round(Normal({cls.DELAY_MEAN}, {cls.DELAY_STD})), 0, {cls.DELAY_LAST}) robot steps',
                'direction': 'an optimal action under the true objective that zeroes phi soonest (random tie-break)',
                'distance': f'{push_cells} cell(s), fewer if phi reaches 0 sooner', 'max_shoves': max_shoves}

    def reset(self) -> None:
        # call after env.reset(), once per episode
        self.shoves = 0
        self.waited: Optional[int] = None  # robot steps waited since the human noticed the current problem
        self.delay = 0

    def wrong(self, intended: Optional[ArmAction]) -> bool:
        env = self.env
        return env.feature(env.pos) > 0 and intended not in self.oracle.optimal_actions()

    def intervene(self, intended: Optional[ArmAction]) -> Optional[tuple[ArmAction, int]]:
        # called before each robot action with the action the robot is about to take
        env = self.env
        if not env.care or env.done or self.shoves >= self.max_shoves or not self.wrong(intended):
            self.waited = None
            return None
        if self.waited is None:
            self.waited = 0
            self.delay = min(self.DELAY_LAST, max(0, round(self.rng.gauss(self.DELAY_MEAN, self.DELAY_STD))))
        if self.waited < self.delay:
            self.waited += 1
            return None
        self.waited = None
        push = self.push()
        if push:
            self.shoves += 1
        return push

    def push(self) -> Optional[tuple[ArmAction, int]]:
        env, options = self.env, []
        for a in self.oracle.optimal_actions():
            s, k = env.pos, 0
            while k < min(self.push_cells, env.max_shove):
                nxt = env.move(s, a)
                if nxt is None:
                    break
                s, k = nxt, k + 1
                if env.feature(s) == 0 or a not in self.oracle.optimal_actions(s):
                    break
            if k:
                options.append((0 if env.feature(s) == 0 else 1, k, a))
        if not options:
            return None
        best = min(o[:2] for o in options)
        _, k, a = self.rng.choice([o for o in options if o[:2] == best])
        return a, k
