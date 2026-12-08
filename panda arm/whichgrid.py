"""WhichGrid: one scene with all three of Bajcsy's task features, and a hidden variable saying which one the
human cares about.

The hidden variable follows Bajcsy, Losey, O'Malley & Dragan (HRI 2018), "Learning from Physical Human
Corrections, One Feature at a Time": the robot knows the candidate features but not which one a correction is
about. Treating that as a discrete type the robot can learn from past interactions follows Nikolaidis et al.
(HRI 2015), who cluster demonstrations into human types and infer a new user's type online.

The robot carries the cup from (0, 3, 2, tilted) to (17, 3, 0, upright) past three obstacles in a row:

- a shelf (x 2-4, y 0-5) that an upright cup cannot pass under: the straight route stays tilted;
- a box on the table (x 6-8, y 1-6, z 0-1): the straight route stays high to pass over it;
- a laptop (x 12-14, y 2-4) lying on the straight route, far enough from the box that the cup can still
  be steered around it once the human notices (phi > 0 from x = 9, radius 3.5).

Each obstacle's gap is on a different side (shelf: y 6, box: y 0, laptop: well clear at y 0 or 6), so
avoiding one does not avoid the others. Each episode the hidden `pref` is one of 'cup', 'table', 'laptop'
(uniform); entering s pays -(1 + weight[pref] * phi_pref(s)). Under any one preference the robot should detour
around that obstacle; averaged over the three it should take the straight route, so a learner that optimises
expected return starts wrong whatever the human wants, as in the paper. The weights are tuned so that this
holds with a margin: under the averaged objective every sideways move off the straight route costs at least
1.2 more; under each single preference its detour saves at least 2.8; and at the first two cells where the
human's feature is nonzero the straight route's next move is still wrong, so a human with a one-step
reaction delay can still correct it.
"""
from __future__ import annotations

import random
from typing import Optional

from armgrid import ArmGrid, Box, State, TaskSpec

PREFS = ('cup', 'table', 'laptop')  # Bajcsy's Tasks 1-3: tilt, height, laptop closeness
FEATURE_NAMES = ('cup tilt', 'height above table', 'laptop closeness')
WEIGHTS = {'cup': 1.75, 'table': 0.55, 'laptop': 1.8}

SHELF = Box((2, 4), (0, 5))  # blocks an upright cup
BOX = Box((6, 8), (1, 6), (0, 1))  # blocks the cup
LAPTOP = Box((12, 14), (2, 4))  # does not block
LAPTOP_RADIUS = 3.5  # 3 in the single laptop task; wider here so the human notices in time

SPEC = TaskSpec(name='which', shape=(18, 7, 3), tilt=True, weight=float('nan'), feature_name='which feature',
                description='All three features; the human cares about one of them (which is hidden)',
                start_z=2, start_tilt=1)


class WhichGrid(ArmGrid):
    hidden_values = PREFS

    def __init__(self, task: str = 'which', weights: Optional[dict] = None, max_steps: int = 100,
                 max_shove: int = 4):
        self.weights = dict(WEIGHTS if weights is None else weights)
        self.pref = PREFS[0]
        super().__init__(task, p_care=1.0, max_steps=max_steps, max_shove=max_shove)

    @staticmethod
    def spec_for(task: str) -> TaskSpec:
        return SPEC

    # --- the hidden variable ----------------------------------------------------------------------------------
    @property
    def hidden(self) -> str:
        return self.pref

    @staticmethod
    def hidden_label(value) -> str:
        return value

    @property
    def feature_names(self) -> tuple[str, ...]:
        return FEATURE_NAMES

    @property
    def true_feature(self) -> int:
        return PREFS.index(self.pref)

    # --- geometry -----------------------------------------------------------------------------------------
    def blocked(self, s: State) -> bool:
        return BOX.contains(s) or (s[3] == 0 and SHELF.contains(s))

    def feature_vector(self, s: State) -> tuple[float, float, float]:
        (x0, x1), (y0, y1) = LAPTOP.x, LAPTOP.y
        dx = max(x0 - s[0], 0, s[0] - x1)
        d = (dx * dx + (s[1] - (y0 + y1) / 2) ** 2) ** 0.5
        return float(s[3]), float(s[2]), max(0.0, 1.0 - d / LAPTOP_RADIUS)

    def feature(self, s: State, pref: Optional[str] = None) -> float:
        """phi of the feature the human cares about (or of `pref`)."""
        return self.feature_vector(s)[PREFS.index(self.pref if pref is None else pref)]

    # --- episode --------------------------------------------------------------------------------------------
    def reset(self, pref: Optional[str] = None) -> State:
        self.pref = random.choice(PREFS) if pref is None else pref
        self.care = True  # the human always cares about something; ArmHuman reads this
        self.pos = self.start
        self.steps = 0
        self.accrued = 0.0
        self._cost = self.cost_to_go(self.step_cost)
        return self.pos

    def step(self, action):
        pos, r, done, info = super().step(action)
        return pos, r, done, {'pref': self.pref}

    def step_cost(self, s: State, pref: Optional[str] = None) -> float:
        pref = self.pref if pref is None else pref
        return 1.0 + self.weights[pref] * self.feature(s, pref)

    def expected_cost(self, s: State) -> float:
        # what an agent optimising expected return over `pref` pays for entering s
        return sum(self.step_cost(s, p) for p in PREFS) / len(PREFS)

    def render(self, path=None) -> str:
        path = {(s[0], s[1]) for s in (path or set())}
        X, Y, _ = self.size
        rows = []
        for y in reversed(range(Y)):
            row = []
            for x in range(X):
                s = (x, y, 0, 0)
                ch = ('R' if (x, y) == self.pos[:2] else 'S' if (x, y) == self.start[:2]
                      else 'G' if (x, y) == self.goal[:2] else '*' if (x, y) in path
                      else 'h' if SHELF.contains(s) else 'b' if BOX.contains(s)
                      else 'l' if LAPTOP.contains(s) else '.')
                row.append(ch)
            rows.append(' '.join(row))
        return '\n'.join(rows)


def describe(env: WhichGrid) -> None:
    def summary(path):
        feats = [sum(env.feature_vector(s)[i] for s in path[1:]) for i in range(3)]
        return f'steps {len(path) - 1:2d}  tilt {feats[0]:4.1f}  height {feats[1]:4.1f}  laptop {feats[2]:4.1f}'

    for pref in PREFS:
        env.reset(pref)
        path = env.plan(env.start, env.step_cost)
        print(f'pref={pref:6s}  optimal: {summary(path)}  return {env.optimal_return():6.1f}')
        print(env.render(set(path)), '\n')
    avg = env.plan(env.start, env.expected_cost)
    print(f'expected-return route: {summary(avg)}')
    print(env.render(set(avg)))


if __name__ == '__main__':
    describe(WhichGrid())
