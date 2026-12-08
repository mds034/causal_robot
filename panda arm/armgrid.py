"""ArmGrid: the Panda arm carrying a cup, discretized to a grid of end-effector waypoints.

The three tasks recreate the scenes of Bajcsy et al. (CoRL 2017), "Learning Robot Objectives from Physical
Human Interaction". In each, the robot carries a cup from a start pose to a goal pose across a table, and the
reward has one task feature phi(s) besides the step count:

- `laptop`: phi = closeness to a laptop lying between start and goal: max(0, 1 - d / 3), with d the
  horizontal distance (in cells) to the laptop's centre line.
- `table`:  phi = height of the cup above the table (in cells). The cup starts high (taken from a cabinet,
  as in the paper's motivating example) and a box on the table is in the way, so the shortest route stays
  high over the box and only comes down at the end.
- `cup`:    phi = cup tilt (0 upright, 1 tilted). The cup starts tilted and a low shelf overhangs the
  straight route; the cup only passes beneath it tilted, so the shortest route stays tilted until the end.

The start poses put the robot's default behaviour wrong from the first step, as in the paper, where the
original trajectory carried the cup tilted, high, or over the laptop throughout.

As in LivingRoom, a hidden variable changes which route is optimal. `care` (true with probability `p_care`)
says the human cares about the task feature:

- not care: every step pays -1, so the short route (over the laptop, over the box, tilted under the shelf) is
  optimal.
- care: stepping into s pays -(1 + weight * phi(s)), so the longer route that keeps phi at 0 is optimal.

The weights make the short route optimal on average (p_care * weight * phi is too small to pay for the
detour), so a learner that optimises expected return follows it, which is what Bajcsy's robot did before
being corrected. Agents never observe `care`.

States are (x, y, z, tilt) integer tuples: x runs from start to goal, y across the table, z up from the
table, tilt is 0 or 1 (always 0 outside the cup task). `panda_sim.py` maps them to Panda end-effector poses.
"""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable, NamedTuple, Optional

State = tuple[int, int, int, int]  # (x, y, z, tilt)


class ArmAction(IntEnum):
    FORWARD = 0  # +x, towards the goal
    BACK = 1
    LEFT = 2  # +y
    RIGHT = 3
    UP = 4  # +z
    DOWN = 5
    TILT = 6  # tilt the cup (cup task only)
    UPRIGHT = 7


DELTAS = {
    ArmAction.FORWARD: (1, 0, 0, 0), ArmAction.BACK: (-1, 0, 0, 0),
    ArmAction.LEFT: (0, 1, 0, 0), ArmAction.RIGHT: (0, -1, 0, 0),
    ArmAction.UP: (0, 0, 1, 0), ArmAction.DOWN: (0, 0, -1, 0),
    ArmAction.TILT: (0, 0, 0, 1), ArmAction.UPRIGHT: (0, 0, 0, -1),
}


class ArmObs(NamedTuple):
    """What an agent observes: its state and the goal. Never `care`."""

    pos: State
    goal: State


@dataclass(frozen=True)
class Box:
    """An axis-aligned block of cells, inclusive bounds."""

    x: tuple[int, int]
    y: tuple[int, int]
    z: tuple[int, int] = (0, 10**6)

    def contains(self, s: State) -> bool:
        return self.x[0] <= s[0] <= self.x[1] and self.y[0] <= s[1] <= self.y[1] and self.z[0] <= s[2] <= self.z[1]


@dataclass(frozen=True)
class TaskSpec:
    name: str
    shape: tuple[int, int, int]  # cells in x, y, z
    tilt: bool  # whether the cup can tilt
    weight: float  # cost per unit of phi when the human cares
    feature_name: str
    description: str
    obstacle: Optional[Box] = None  # laptop footprint, box on the table, or shelf
    blocks_upright_only: bool = False  # the obstacle blocks only an upright cup (the shelf)
    blocks: bool = False  # the obstacle blocks the cup entirely (the box)
    start_z: int = 0
    start_tilt: int = 0
    extra: dict = field(default_factory=dict)


# start (0, 3, start_z, start_tilt) and goal (11, 3, 0, 0): the middle of the table's near and far edge
TASKS: dict[str, TaskSpec] = {
    'laptop': TaskSpec(
        name='laptop', shape=(12, 7, 3), tilt=False, weight=3.0, feature_name='laptop closeness',
        description='Task 3 (laptop avoidance): keep the cup away from the laptop',
        obstacle=Box((4, 7), (2, 4)), extra={'radius': 3.0}),
    'table': TaskSpec(
        name='table', shape=(12, 7, 3), tilt=False, weight=0.5, feature_name='height above table',
        description='Task 2 (distance to table): keep the cup close to the table',
        obstacle=Box((4, 7), (1, 5), (0, 1)), blocks=True, start_z=2),
    'cup': TaskSpec(
        name='cup', shape=(12, 7, 2), tilt=True, weight=2.0, feature_name='cup tilt',
        description='Task 1 (cup orientation): keep the cup upright',
        obstacle=Box((4, 7), (1, 5)), blocks_upright_only=True, start_tilt=1),
}


class ArmGrid:
    actions: tuple[ArmAction, ...]

    def __init__(self, task: str = 'laptop', p_care: float = 0.2, max_steps: int = 100, max_shove: int = 4):
        self.spec = self.spec_for(task)
        self.task = task
        self.p_care = p_care
        self.max_steps = max_steps
        self.max_shove = max_shove
        self.size = self.spec.shape
        mid = self.size[1] // 2
        self.start: State = (0, mid, self.spec.start_z, self.spec.start_tilt)
        self.goal: State = (self.size[0] - 1, mid, 0, 0)
        self.actions = tuple(a for a in ArmAction if self.spec.tilt or a not in (ArmAction.TILT, ArmAction.UPRIGHT))
        self.states = [s for s in self._all_states() if not self.blocked(s)]
        self._preds = self._predecessors()
        self.care: bool = False
        self.reset()

    @staticmethod
    def spec_for(task: str) -> TaskSpec:
        return TASKS[task]

    # --- the hidden variable ----------------------------------------------------------------------------------
    # Generic names so the experiment code handles ArmGrid (`care`) and WhichGrid (`pref`) alike.
    hidden_values: tuple = (False, True)

    @property
    def hidden(self):
        return self.care

    @staticmethod
    def hidden_label(value) -> str:
        return 'care' if value else 'not_care'

    @property
    def feature_names(self) -> tuple[str, ...]:
        return (self.spec.feature_name,)

    def feature_vector(self, s: State) -> tuple[float, ...]:
        # every task feature the robot knows about (Bajcsy's Phi without the length term)
        return (self.feature(s),)

    @property
    def true_feature(self) -> int:
        # index into feature_vector of the feature the human's objective weights
        return 0

    # --- geometry -----------------------------------------------------------------------------------------
    def _all_states(self):
        X, Y, Z = self.size
        for x in range(X):
            for y in range(Y):
                for z in range(Z):
                    for t in ((0, 1) if self.spec.tilt else (0,)):
                        yield (x, y, z, t)

    def in_bounds(self, s: State) -> bool:
        X, Y, Z = self.size
        return 0 <= s[0] < X and 0 <= s[1] < Y and 0 <= s[2] < Z and 0 <= s[3] <= (1 if self.spec.tilt else 0)

    def blocked(self, s: State) -> bool:
        ob = self.spec.obstacle
        if ob is None:
            return False
        if self.spec.blocks:
            return ob.contains(s)
        if self.spec.blocks_upright_only:
            return s[3] == 0 and ob.contains(s)
        return False

    def move(self, s: State, a: ArmAction) -> Optional[State]:
        # the state one action from `s`, or None if it leaves the workspace or hits an obstacle
        d = DELTAS[ArmAction(a)]
        nxt = (s[0] + d[0], s[1] + d[1], s[2] + d[2], s[3] + d[3])
        if a not in self.actions or not self.in_bounds(nxt) or self.blocked(nxt):
            return None
        return nxt

    def feature(self, s: State) -> float:
        """The task feature phi(s), defined for any grid point (also blocked or off-grid, for deformed
        trajectories)."""
        spec = self.spec
        if spec.name == 'laptop':
            (x0, x1), (y0, y1) = spec.obstacle.x, spec.obstacle.y
            cy = (y0 + y1) / 2
            dx = max(x0 - s[0], 0, s[0] - x1)
            d = (dx * dx + (s[1] - cy) ** 2) ** 0.5
            return max(0.0, 1.0 - d / spec.extra['radius'])
        if spec.name == 'table':
            return float(s[2])
        if spec.name == 'cup':
            return float(s[3])
        raise ValueError(spec.name)

    # --- episode --------------------------------------------------------------------------------------------
    def reset(self, care: Optional[bool] = None) -> State:
        self.care = random.random() < self.p_care if care is None else care
        self.pos = self.start
        self.steps = 0
        self.accrued = 0.0
        self._cost = self.cost_to_go(self.step_cost)
        return self.pos

    def step(self, action: ArmAction) -> tuple[State, float, bool, dict]:
        nxt = self.move(self.pos, action)
        if nxt is not None:
            self.pos = nxt
        self.steps += 1
        r = self.step_reward(self.pos)
        self.accrued += r
        return self.pos, r, self.done, {'care': self.care}

    def observe(self) -> ArmObs:
        return ArmObs(self.pos, self.goal)

    @property
    def done(self) -> bool:
        return self.pos == self.goal or self.steps >= self.max_steps

    def step_reward(self, s: State) -> float:
        return -self.step_cost(s)

    def step_cost(self, s: State, care: Optional[bool] = None) -> float:
        care = self.care if care is None else care
        return 1.0 + (self.spec.weight * self.feature(s) if care else 0.0)

    def shove_problem(self, s: State, a: ArmAction, distance: int) -> Optional[str]:
        if distance < 1:
            return 'too_short'
        if distance > self.max_shove:
            return 'too_long'
        for _ in range(distance):
            s = self.move(s, a)
            if s is None:
                return 'blocked'
        return None

    def shove(self, a: ArmAction, distance: int) -> tuple[State, float, bool]:
        # a human correction: forces `distance` repeats of action `a`. Each forced move is an ordinary step.
        problem = self.shove_problem(self.pos, a, distance)
        if problem:
            raise ValueError(f'shove {ArmAction(a).name} x{distance} from {self.pos} rejected: {problem}')
        total = 0.0
        for _ in range(distance):
            if self.done:
                break
            _, r, _, _ = self.step(a)
            total += r
        return self.pos, total, self.done

    # --- planning (used by the oracle, the human, the evaluation and the Bajcsy agent; never by RL agents) ---
    def _predecessors(self) -> dict[State, list[State]]:
        preds: dict[State, list[State]] = {s: [] for s in self.states}
        for s in self.states:
            for a in self.actions:
                nxt = self.move(s, a)
                if nxt is not None:
                    preds[nxt].append(s)
        return preds

    def cost_to_go(self, cost: Callable[[State], float]) -> dict[State, float]:
        """Dijkstra from the goal: least total cost from each state, where entering s costs cost(s) > 0."""
        dist, heap = {self.goal: 0.0}, [(0.0, self.goal)]
        while heap:
            d, s = heapq.heappop(heap)
            if d > dist[s]:
                continue
            new = d + cost(s)
            for prev in self._preds[s]:
                if new < dist.get(prev, float('inf')) - 1e-12:
                    dist[prev] = new
                    heapq.heappush(heap, (new, prev))
        return dist

    def best_actions(self, s: State, cost_to_go: dict[State, float], cost: Callable[[State], float],
                     tol: float = 1e-9) -> list[ArmAction]:
        qs = {}
        for a in self.actions:
            nxt = self.move(s, a)
            if nxt is not None and nxt in cost_to_go:
                qs[a] = cost(nxt) + cost_to_go[nxt]
        if not qs:
            return []
        best = min(qs.values())
        return [a for a in self.actions if a in qs and qs[a] <= best + tol]

    def plan(self, s: State, cost: Callable[[State], float],
             cost_to_go: Optional[dict[State, float]] = None) -> list[State]:
        """A least-cost path from s to the goal (first best action at each state)."""
        ctg = cost_to_go if cost_to_go is not None else self.cost_to_go(cost)
        path = [s]
        while path[-1] != self.goal and len(path) <= self.max_steps:
            best = self.best_actions(path[-1], ctg, cost)
            if not best:
                break
            path.append(self.move(path[-1], best[0]))
        return path

    def optimal_return(self, s: Optional[State] = None) -> float:
        # best achievable return from `s` (default: the start) under the current hidden `care`
        return -self._cost[self.start if s is None else s]

    def render(self, path: Optional[set[State]] = None) -> str:
        # top view (x across, y down) of the lowest layer: R robot, S start, G goal, # blocked, o obstacle, * path
        path = {(s[0], s[1]) for s in (path or set())}
        X, Y, _ = self.size
        rows = []
        for y in reversed(range(Y)):
            row = []
            for x in range(X):
                s = (x, y, 0, 0)
                if (x, y) == self.pos[:2]:
                    ch = 'R'
                elif s == self.start:
                    ch = 'S'
                elif s == self.goal:
                    ch = 'G'
                elif (x, y) in path:
                    ch = '*'
                elif self.spec.obstacle and self.spec.obstacle.contains(s):
                    ch = '#' if self.blocked(s) else 'o'
                else:
                    ch = '.'
                row.append(ch)
            rows.append(' '.join(row))
        return '\n'.join(rows)


class ArmOracle:
    """Informed policy that reads the hidden `care`. Only the human and the evaluation use it."""

    def __init__(self, env: ArmGrid, rng: Optional[random.Random] = None):
        self.env = env
        self.rng = rng

    def optimal_actions(self, s: Optional[State] = None) -> list[ArmAction]:
        env = self.env
        return env.best_actions(env.pos if s is None else s, env._cost, env.step_cost)

    def act(self, s: Optional[State] = None) -> ArmAction:
        options = self.optimal_actions(s)
        return self.rng.choice(options) if self.rng else options[0]


if __name__ == '__main__':
    for task in TASKS:
        env = ArmGrid(task)
        for care in (False, True):
            env.reset(care)
            path = env.plan(env.start, env.step_cost)
            feat = sum(env.feature(s) for s in path[1:])
            print(f'{task:6s} care={care!s:5s} optimal return {env.optimal_return():6.1f}  steps {len(path) - 1:2d}  '
                  f'{env.spec.feature_name} {feat:.1f}')
        print(env.render(set(env.plan(env.start, lambda s: env.step_cost(s, care=False)))), '\n')
